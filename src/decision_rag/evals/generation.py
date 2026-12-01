"""Generation evaluation: does the answer state the right things, only from its sources?

Set:   a subset of the retrieval set; for answerable questions Claude extracts 1-4 reference
       key points from the gold passages only. No-answer questions expect a decline.
Run:   the real entry point (DecisionNavigator -> AnswerGenerator) on each question.
Grade: - Claude judge: each key point covered / partial / missing; claims in the answer not
         supported by the passages the generator was given; whether the answer declined.
       - Code: citations parse as 【label】, every cited label was in the context, and
         whether a gold passage that reached the context was cited.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from decision_rag.evals.claude import PRICES, ClaudeCallError, ClaudeJSON
from decision_rag.models import Provision
from decision_rag.navigation.evaluate import wilson
from decision_rag.navigation.generate import AnswerGenerator, GenerationError
from decision_rag.navigation.navigator import DecisionNavigator
from decision_rag.questions import NAV_BUDGET

KEYPOINT_SYSTEM = """\
あなたは回答品質の評価基準を作成しています。質問と、その質問に答える根拠文書（正解文書）が与えられます。
正解文書に書かれていることだけを使って、良い回答が必ず含むべき要点を1〜4個、短い日本語の文で挙げてください。
要点は質問への答えそのもの（結論・要件・期限・例外など）に限り、周辺情報は含めないでください。
正解文書に書かれていないことは要点にしないでください。reference_answer には要点を使った2〜4文の模範回答を書いてください。
"""

JUDGE_SYSTEM = """\
あなたはRAGシステムの回答を評価します。与えられるのは、質問、システムが回答時に参照した文書（コンテキスト）、システムの回答、評価用の要点です。

1. points: 各要点について、回答がその内容を述べているか判定してください。
   covered = 要点の内容が正しく述べられている / partial = 一部だけ、または曖昧 / missing = 述べられていない・誤っている
2. unsupported_claims: 回答に含まれる実質的な主張のうち、コンテキストのどの文書にも根拠がないもの（推測・外部知識・誤った言い換え）を列挙してください。
   「〜は提供された条文からは判断できません」のような留保や、法的助言ではない旨の断り書きは主張に含めません。根拠のない主張がなければ空にしてください。
3. declined: 回答が「提供された文書からは答えられない」という趣旨を主な結論としているなら true。部分的に答えた上で一部を留保しているだけなら false。

判定はコンテキストと回答の文面だけで行い、あなた自身の法律知識で正誤を補わないでください。
"""

CITATION = re.compile(r"【([^】]+)】")


class KeyPoints(BaseModel):
    points: list[str] = Field(min_length=1, max_length=4)
    reference_answer: str


class PointVerdict(BaseModel):
    point_index: int
    verdict: Literal["covered", "partial", "missing"]


class AnswerJudgement(BaseModel):
    points: list[PointVerdict]
    unsupported_claims: list[str]
    declined: bool


# ------------------------------------------------------------------------------ set


async def build_set(
    claude: ClaudeJSON,
    retrieval_cases: list[dict],
    corpus: dict[str, Provision],
    per_category: dict[str, int],
) -> list[dict]:
    chosen: list[dict] = []
    for category, n in per_category.items():
        chosen += [c for c in retrieval_cases if c["category"] == category][:n]

    async def one(case: dict) -> dict:
        row = {
            "id": case["id"],
            "category": case["category"],
            "question": case["question"],
            "gold": case["gold"],
            "key_points": [],
            "reference_answer": None,
        }
        if case["gold"]:
            docs = "\n\n".join(
                f'<正解文書 label="{corpus[g].label}">\n{corpus[g].text}\n</正解文書>'
                for g in case["gold"]
            )
            out = await claude.ask(
                purpose=f"keypoints:{case['id']}",
                system=KEYPOINT_SYSTEM,
                effort="medium",
                schema=KeyPoints,
                prompt=f"<質問>\n{case['question']}\n</質問>\n\n{docs}",
            )
            row["key_points"], row["reference_answer"] = out.points, out.reference_answer
        return row

    return list(await asyncio.gather(*(one(c) for c in chosen)))


# ------------------------------------------------------------------------------ run


async def run(
    cases: list[dict],
    navigator: DecisionNavigator,
    generator: AnswerGenerator,
    judge: ClaudeJSON,
    corpus: dict[str, Provision],
    out_dir: Path,
) -> dict:
    k = NAV_BUDGET["answer_passages"]
    gen_sem = asyncio.Semaphore(4)

    async def one(case: dict) -> dict:
        nav = await navigator.navigate(case["question"])
        context = nav.passages[:k]
        async with gen_sem:
            # Time only the generation call itself, not the wait for a concurrency slot.
            started = time.perf_counter()
            try:
                answer = await generator.generate(nav, k)
            except GenerationError as error:
                return {"case": case, "status": "error", "error": str(error)}
            latency = time.perf_counter() - started

        context_labels = [p.label for p in context]
        blocks = "\n\n".join(f'<文書 label="{p.label}">\n{p.text}\n</文書>' for p in context)
        points = "\n".join(f"{i}. {p}" for i, p in enumerate(case["key_points"]))
        try:
            verdict = await judge.ask(
                purpose=f"judge_answer:{case['id']}",
                system=JUDGE_SYSTEM,
                effort="medium",
                schema=AnswerJudgement,
                prompt=(
                    f"<質問>\n{case['question']}\n</質問>\n\n<コンテキスト>\n{blocks}\n</コンテキスト>"
                    f"\n\n<回答>\n{answer.text}\n</回答>\n\n<要点>\n{points or '（なし）'}\n</要点>"
                ),
            )
        except ClaudeCallError as error:
            return {"case": case, "status": "judge_error", "error": str(error)}

        cited = CITATION.findall(answer.text)
        gold_labels = {corpus[g].label for g in case["gold"]}
        gold_in_context = gold_labels & set(context_labels)
        score = {"covered": 1.0, "partial": 0.5, "missing": 0.0}
        point_scores = [score[v.verdict] for v in verdict.points]
        price_in, price_out = PRICES.get(answer.model, PRICES["claude-opus-5-5"])
        return {
            "case": case,
            "status": "ok",
            "answer": answer.text,
            "context": context_labels,
            "answerable_noul": nav.answerable,
            "judgement": verdict.model_dump(),
            "metrics": {
                "keypoint_score": sum(point_scores) / len(point_scores) if point_scores else None,
                "all_points_covered": bool(point_scores) and min(point_scores) == 1.0,
                "faithful": not verdict.unsupported_claims,
                "declined": verdict.declined,
                "citations": cited,
                "citations_valid": all(c in context_labels for c in cited),
                "gold_in_context": bool(gold_in_context),
                "gold_cited": bool(gold_in_context & set(cited)),
                "latency_s": round(latency, 2),
                "cost_usd": answer.input_tokens / 1e6 * price_in
                + answer.output_tokens / 1e6 * price_out,
                "output_tokens": answer.output_tokens,
            },
        }

    results = await asyncio.gather(*(one(c) for c in cases))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in results), encoding="utf-8"
    )
    summary = summarize(list(results))
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


def summarize(results: list[dict]) -> dict:
    ok = [r for r in results if r["status"] == "ok"]
    answerable = [r for r in ok if r["case"]["gold"]]
    none = [r for r in ok if not r["case"]["gold"]]

    def rate(rows: list[dict], key: str) -> dict:
        n = len(rows)
        hits = sum(bool(r["metrics"][key]) for r in rows)
        lo, hi = wilson(hits, n)
        return {
            "n": n,
            "rate": round(hits / n, 3) if n else None,
            "ci95": [round(lo, 3), round(hi, 3)],
        }

    with_gold = [r for r in answerable if r["metrics"]["gold_in_context"]]
    scores = [r["metrics"]["keypoint_score"] for r in answerable]
    latencies = sorted(r["metrics"]["latency_s"] for r in ok)
    cited = [r for r in ok if r["metrics"]["citations"]]
    return {
        "cases": len(results),
        "errors": len(results) - len(ok),
        "answerable": {
            "keypoint_score_mean": round(sum(scores) / len(scores), 3) if scores else None,
            "all_points_covered": rate(answerable, "all_points_covered"),
            "faithful": rate(answerable, "faithful"),
            "false_decline": rate(answerable, "declined"),
            "gold_in_context": rate(answerable, "gold_in_context"),
            "gold_cited_when_in_context": rate(with_gold, "gold_cited"),
        },
        "unanswerable": {
            "correct_decline": rate(none, "declined"),
            "faithful": rate(none, "faithful"),
        },
        "citations_valid": rate(cited, "citations_valid"),
        "latency_s": {
            "p50": latencies[len(latencies) // 2] if latencies else None,
            "p90": latencies[int(len(latencies) * 0.9)] if latencies else None,
        },
        "cost_usd_per_answer": round(sum(r["metrics"]["cost_usd"] for r in ok) / len(ok), 4)
        if ok
        else None,
    }
