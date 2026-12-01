"""Build the retrieval evaluation set: Claude drafts questions, pooled judging fixes the labels.

1. Draft
   - single: one question from one sampled passage (statute / guideline / Q&A, four styles)
   - multi:  one question that needs two linked passages: a guideline or Q&A passage and the
             statute paragraph it cites (法第27条第1項 → appi:27:1)
   - none:   in-domain questions the corpus does not answer
2. Pool: DecisionRAG top-10 ∪ BM25 top-10 ∪ the drafting passages
3. Judge: Claude grades every pooled passage for the question (answers / related / unrelated)
4. Label from the judgments, not from the draft intent:
   0 passages that answer → none, 1 → single, 2+ → multi

Pooling (as in TREC) means passages neither system retrieved are never judged; recall is
measured against the pool, which favours the pooled systems. Keep that in mind when
comparing against a system that was not in the pool.
"""

from __future__ import annotations

import asyncio
import json
import random
import re
from collections import Counter
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, Field

from decision_rag.evals.claude import ClaudeCallError, ClaudeJSON
from decision_rag.index.bm25 import BM25Index
from decision_rag.models import Provision
from decision_rag.navigation.navigator import DecisionNavigator

SEED = 20261201
STYLES = {
    "plain": "法令・ガイドラインの用語を使った、素直な質問にしてください。",
    "paraphrase": "法令用語（第三者提供、要配慮個人情報、個人データ等）を使わず、"
    "現場の担当者が日常の言葉で尋ねるような質問にしてください。",
    "specific": "期限・人数・金額・要件・例外など、この文書に書かれている具体的な事項を問う質問にしてください。",
    "scenario": "具体的な業務の場面（例：ECサイト、病院、人事部）を1〜2文で示し、"
    "その場面でどうすべきかを問う質問にしてください。",
}

DRAFT_SYSTEM = """\
あなたは日本の個人情報保護制度に関する検索システムの評価データを作成しています。
与えられた文書の抜粋だけを根拠に答えられる、自然な日本語の質問を1つ作ってください。

- 質問は利用者が実際に入力しそうな1〜2文にしてください。
- 条番号・文書名・節番号は質問に含めないでください（検索のヒントになるため）。
- 抜粋の文言をそのまま写さないでください。
- 抜粋に固有の具体的な事例・条件・数値・例外に焦点を当ててください。同じ制度について法令本文・ガイドライン・Q&Aのどれを読んでも答えられるような一般的な質問（「〜には本人の同意が必要ですか」等）は避けてください。
- 抜粋が目次・見出し・定型句だけで、具体的な質問が作れない場合は usable を false にしてください。
"""

MULTI_SYSTEM = """\
あなたは日本の個人情報保護制度に関する検索システムの評価データを作成しています。
2つの文書の抜粋が与えられます。完全に答えるには「両方の抜粋の情報が必要」になる、自然な日本語の質問を1つ作ってください。
典型的には、法令が定める義務・要件（抜粋A）と、ガイドラインやQ&Aが示す解釈・具体例・実務上の扱い（抜粋B）を両方問う質問です。

- 質問は利用者が実際に入力しそうな1〜2文にしてください。
- 条番号・文書名は質問に含めないでください。
- 2つの抜粋が実質的に同じことしか述べておらず、両方が必要な質問を作れない場合は usable を false にしてください。
"""

NONE_SYSTEM = """\
あなたは検索システムの評価データを作成しています。検索対象は次の文書です。
- 個人情報保護法・同施行令・同施行規則
- 番号法（マイナンバー法）・同施行令
- 次世代医療基盤法・同施行令・同施行規則
- 特定電子メール法・同施行規則
- 不正アクセス禁止法
- 個人情報保護委員会のガイドライン（通則編、外国にある第三者への提供編、確認・記録義務編、仮名加工情報・匿名加工情報編）とそのQ&A

これらの文書には答えが書かれていないが、プライバシー・情報管理・IT法務の担当者が尋ねそうな質問を、指示された観点で5つ作ってください。
検索システムが「似ているが答えではない」文書を返しやすい、紛らわしい質問を優先してください。
"""

NONE_ANGLES = [
    "EUのGDPRや米国州法など、外国の法令そのものの内容（制裁金の額、届出期限など）",
    "労働法・税法・会社法・民法など、個人情報以外の法分野の具体的なルール",
    "電気通信事業法、金融分野、医療分野の業法など、検索対象に含まれない日本の業法の具体的な義務",
    "特定の自治体の条例や、特定の企業・業界団体の自主ルールの具体的な内容",
    "法令に数値の定めがない事項について、具体的な数値（保存日数、パスワードの桁数、研修の頻度など）を問うもの",
    "統計・実績・ニュース（漏えい件数の推移、過去の行政処分の事例名など）",
    "製品・サービス・資格の選び方や費用（認証取得の費用、ツールの比較など）",
]

JUDGE_SYSTEM = """\
あなたは検索システムの評価者です。質問と、検索された文書の抜粋（P01, P02, …）が与えられます。
各抜粋について、その抜粋が質問に対して果たす役割を判定してください。

- answers: 質問への答え、または答えに必要な情報の一部を、その抜粋自体が明示的に述べている。
- related: 同じ話題を扱っているが、質問に答えるのに必要な情報は述べていない。
- unrelated: 質問と関係しない。

判定は抜粋に書かれていることだけで行い、あなたの法律知識で補わないでください。
複数の抜粋が answers になることも、1つもならないこともあります。
"""


class QuestionDraft(BaseModel):
    usable: bool
    question: str


class NoneDrafts(BaseModel):
    questions: list[str] = Field(min_length=1)


class PassageGrade(BaseModel):
    passage_id: str
    grade: Literal["answers", "related", "unrelated"]


class Judgement(BaseModel):
    grades: list[PassageGrade]


@dataclass
class Draft:
    id: str
    drafted_as: str  # single / multi / none
    style: str
    question: str
    source_ids: list[str]


# --------------------------------------------------------------------------- sampling


def sample_single_sources(
    corpus: list[Provision], n: int, rng: random.Random, exclude: frozenset[str] = frozenset()
) -> list[Provision]:
    """Stratified by document type (40% statute, 30% guideline, 30% Q&A), substantive only."""
    pools = {
        t: [p for p in corpus if p.doc_type == t and len(p.text) >= 100 and p.id not in exclude]
        for t in ("statute", "guideline", "qa")
    }
    shares = {"statute": 0.4, "guideline": 0.3, "qa": 0.3}  # cycle below keeps these shares
    # Shuffle each pool once and take a prefix, so a small pilot run is a prefix of the full
    # run and its cached drafts and judgments are reused.
    for doc_type in shares:
        rng.shuffle(pools[doc_type])
    picked: list[Provision] = []
    taken = {t: 0 for t in shares}
    for i in range(n):
        doc_type = (
            "statute",
            "guideline",
            "statute",
            "qa",
            "guideline",
            "qa",
            "statute",
            "guideline",
            "qa",
            "statute",
        )[i % 10]
        picked.append(pools[doc_type][taken[doc_type]])
        taken[doc_type] += 1
    return picked


_LAW_REF = re.compile(r"(?<![\w施行])(法|規則)第\s*(\d+)\s*条(?:\s*第\s*(\d+)\s*項)?")


def linked_pairs(corpus: list[Provision]) -> list[tuple[Provision, Provision]]:
    """(statute paragraph, guideline/Q&A passage that cites it), APPI only."""
    by_id = {p.id: p for p in corpus}
    pairs: list[tuple[Provision, Provision]] = []
    for p in corpus:
        if p.doc_type == "statute" or len(p.text) < 150:
            continue
        for kind, article, para in _LAW_REF.findall(p.text):
            law = "appi" if kind == "法" else "appi_rules"
            target = by_id.get(f"{law}:{article}:{para or 1}")
            if target and len(target.text) >= 80:
                pairs.append((target, p))
                break  # one citation per passage keeps pairs diverse
    return pairs


# --------------------------------------------------------------------------- drafting


def _passage_block(p: Provision, name: str = "抜粋") -> str:
    return f"<{name}>\n{p.text}\n</{name}>"


async def draft_all(
    claude: ClaudeJSON,
    corpus: list[Provision],
    *,
    n_single: int,
    n_multi: int,
    n_none_batches: int,
    seed: int = SEED,
    exclude: frozenset[str] = frozenset(),
    avoid_questions: tuple[str, ...] = (),
    id_prefix: str = "",
) -> list[Draft]:
    """`exclude` and `avoid_questions` keep a held-out set disjoint from an earlier one."""
    rng = random.Random(seed)
    singles = sample_single_sources(corpus, n_single, rng, exclude)
    pairs = [(a, b) for a, b in linked_pairs(corpus) if a.id not in exclude and b.id not in exclude]
    rng.shuffle(pairs)
    pairs = pairs[:n_multi]
    style_names = list(STYLES)

    async def single(i: int, p: Provision) -> Draft | None:
        style = style_names[i % len(style_names)]
        out = await claude.ask(
            purpose=f"draft_single:{p.id}",
            system=DRAFT_SYSTEM,
            effort="low",
            schema=QuestionDraft,
            prompt=f"{_passage_block(p)}\n\n質問のスタイル: {STYLES[style]}",
        )
        return (
            Draft(f"{id_prefix}s{i:03d}", "single", style, out.question.strip(), [p.id])
            if out.usable
            else None
        )

    async def multi(i: int, statute: Provision, other: Provision) -> Draft | None:
        out = await claude.ask(
            purpose=f"draft_multi:{statute.id}+{other.id}",
            system=MULTI_SYSTEM,
            effort="low",
            schema=QuestionDraft,
            prompt=f"{_passage_block(statute, '抜粋A')}\n\n{_passage_block(other, '抜粋B')}",
        )
        return (
            Draft(
                f"{id_prefix}m{i:03d}",
                "multi",
                "linked",
                out.question.strip(),
                [statute.id, other.id],
            )
            if out.usable
            else None
        )

    async def none(i: int, angle: str) -> list[Draft]:
        out = await claude.ask(
            purpose=f"draft_none:{i}",
            system=NONE_SYSTEM,
            effort="low",
            schema=NoneDrafts,
            prompt=f"観点: {angle}"
            + (
                "\n\n次の既存の質問とは異なる質問にしてください:\n" + "\n".join(avoid_questions)
                if avoid_questions
                else ""
            ),
        )
        return [
            Draft(f"{id_prefix}n{i:02d}{j}", "none", "out_of_corpus", q.strip(), [])
            for j, q in enumerate(out.questions[:5])
        ]

    results = await asyncio.gather(
        *(single(i, p) for i, p in enumerate(singles)),
        *(multi(i, a, b) for i, (a, b) in enumerate(pairs)),
        *(none(i, NONE_ANGLES[i % len(NONE_ANGLES)]) for i in range(n_none_batches)),
        return_exceptions=True,
    )
    drafts: list[Draft] = []
    for r in results:
        if isinstance(r, ClaudeCallError):
            continue
        if isinstance(r, BaseException):
            raise r
        if isinstance(r, list):
            drafts.extend(r)
        elif r is not None:
            drafts.append(r)
    return drafts


# --------------------------------------------------------------------------- judging


async def judge_pool(claude: ClaudeJSON, question: str, pool: list[Provision]) -> dict[str, str]:
    names = {f"P{i:02d}": p for i, p in enumerate(pool, start=1)}
    blocks = "\n\n".join(f'<{n} label="{p.label}">\n{p.text}\n</{n}>' for n, p in names.items())
    out = await claude.ask(
        purpose=f"judge:{question[:40]}",
        system=JUDGE_SYSTEM,
        effort="medium",
        schema=Judgement,
        prompt=f"<質問>\n{question}\n</質問>\n\n{blocks}",
    )
    grades = {g.passage_id: g.grade for g in out.grades}
    missing = set(names) - set(grades)
    if missing:
        raise ClaudeCallError(f"judge skipped passages {sorted(missing)}")
    return {names[n].id: grade for n, grade in grades.items() if n in names}


async def build(
    claude: ClaudeJSON,
    navigators: list[DecisionNavigator],
    bm25: BM25Index,
    corpus: list[Provision],
    *,
    n_single: int,
    n_multi: int,
    n_none_batches: int,
    targets: dict[str, int],
    **draft_options,
) -> tuple[list[dict], dict]:
    """Pool = top-10 of every navigator given (e.g. old and new tree) ∪ BM25 top-10."""
    by_id = {p.id: p for p in corpus}
    drafts = await draft_all(
        claude,
        corpus,
        n_single=n_single,
        n_multi=n_multi,
        n_none_batches=n_none_batches,
        **draft_options,
    )

    async def label(d: Draft) -> dict | None:
        navs = await asyncio.gather(*(n.navigate(d.question) for n in navigators))
        pool_ids = list(
            dict.fromkeys(
                [p.provision_id for nav in navs for p in nav.passages[:10]]
                + [h.provision.id for h in bm25.search(d.question, 10)]
                + d.source_ids
            )
        )
        try:
            grades = await judge_pool(claude, d.question, [by_id[i] for i in pool_ids])
        except ClaudeCallError:
            return None
        gold = [i for i in pool_ids if grades.get(i) == "answers"]
        category = "none" if not gold else "single" if len(gold) == 1 else "multi"
        return {
            "id": d.id,
            "category": category,
            "question": d.question,
            "gold": gold,
            "related": [i for i in pool_ids if grades.get(i) == "related"],
            "drafted_as": d.drafted_as,
            "style": d.style,
            "source_ids": d.source_ids,
            "gold_doc_types": sorted({by_id[i].doc_type for i in gold}),
            "pool_size": len(pool_ids),
        }

    labelled = [r for r in await asyncio.gather(*(label(d) for d in drafts)) if r]
    stats = {
        "drafts": len(drafts),
        "labelled": len(labelled),
        "drafted_vs_final": Counter(f"{r['drafted_as']}->{r['category']}" for r in labelled),
    }
    # Balanced selection, deterministic: first N of each category in draft order.
    selected: list[dict] = []
    for category, n in targets.items():
        selected += [r for r in labelled if r["category"] == category][:n]
    stats["selected"] = Counter(r["category"] for r in selected)
    return selected, stats


def review_markdown(cases: list[dict], corpus: dict[str, Provision], per_category: int = 7) -> str:
    """A stratified sample for the human sign-off: question, gold passages in full."""
    rng = random.Random(SEED)
    lines = [
        "# Retrieval set: sample for review",
        "",
        "各カテゴリから無作為に抽出しています。正解ラベル（answers 判定）が妥当か確認してください。",
        "",
    ]
    for category in ("single", "multi", "none"):
        pool = [c for c in cases if c["category"] == category]
        for c in rng.sample(pool, min(per_category, len(pool))):
            lines += [
                f"## {c['id']} [{category}] ({c['drafted_as']}/{c['style']})",
                "",
                f"**質問**: {c['question']}",
                "",
            ]
            if not c["gold"]:
                lines += ["正解なし（プールの全文書が related / unrelated と判定）", ""]
            for g in c["gold"]:
                lines += [f"- 正解: `{g}` {corpus[g].label}", "", "```", corpus[g].text, "```", ""]
    return "\n".join(lines)


def write_jsonl(rows: list[dict], path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
    )


# --------------------------------------------------------------------------- pool extension


async def extend_judgements(
    claude: ClaudeJSON,
    cases: list[dict],
    corpus: dict[str, Provision],
    candidates: list[list[str]],
    previously_judged: list[set[str]],
) -> tuple[list[dict], dict]:
    """Judge passages a newly added system retrieves that were never in the pool.

    Without this, a passage only the new system finds would count as wrong even when it
    answers the question, and pooled recall would favour the systems that built the pool.
    Labels are recomputed from all judgments, so a case's category can change
    (for example single -> multi when the new system finds a second answering passage).
    """

    async def one(case: dict, cands: list[str], judged: set[str]) -> dict:
        new = [pid for pid in dict.fromkeys(cands) if pid not in judged]
        updated = dict(case)
        if new:
            grades = await judge_pool(claude, case["question"], [corpus[p] for p in new])
            updated["gold"] = case["gold"] + [p for p in new if grades.get(p) == "answers"]
            updated["related"] = case["related"] + [p for p in new if grades.get(p) == "related"]
        gold = updated["gold"]
        updated["category"] = "none" if not gold else "single" if len(gold) == 1 else "multi"
        updated["gold_doc_types"] = sorted({corpus[g].doc_type for g in gold})
        updated["judged"] = sorted(judged | set(new))
        updated["pool_size"] = len(updated["judged"])
        return updated

    updated = await asyncio.gather(
        *(one(c, cand, j) for c, cand, j in zip(cases, candidates, previously_judged, strict=True))
    )
    stats = {
        "newly_judged": sum(
            len(u["judged"]) - len(j) for u, j in zip(updated, previously_judged, strict=True)
        ),
        "category_changes": Counter(
            f"{c['category']}->{u['category']}"
            for c, u in zip(cases, updated, strict=True)
            if c["category"] != u["category"]
        ),
        "gold_added": sum(
            len(u["gold"]) - len(c["gold"]) for c, u in zip(cases, updated, strict=True)
        ),
    }
    return list(updated), stats
