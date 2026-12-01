"""Ingestion of PPC documents and the eval tooling's deterministic parts (no API calls)."""

from __future__ import annotations

import random

import pytest

from decision_rag.evals.generation import CITATION, summarize
from decision_rag.evals.retrieval_set import linked_pairs, sample_single_sources
from decision_rag.ingest.ppc import _is_heading_line, chunk, normalize
from decision_rag.navigation.evaluate import wilson
from tests.conftest import provision


def test_normalize_unifies_dashes_and_width() -> None:
    assert normalize("Ｑ２－８ ４－１―５") == "Q2-8 4-1-5"


def test_chunk_never_splits_a_sentence() -> None:
    text = "あ" * 300 + "。" + "い" * 300 + "。" + "う" * 10 + "。"
    parts = chunk(text, size=400)
    assert all(p.endswith("。") for p in parts)
    assert "".join(parts) == text


def test_heading_line_matches_toc_title_but_not_body_text() -> None:
    title = "第三者提供の制限の原則(法第 27 条第1 項関係)"
    assert _is_heading_line(" 第三者提供の制限の原則(法第 27 条第1 項関係)", title)
    assert _is_heading_line("3-6-1 第三者提供の制限の原則(法第27条第1項関係)", title)
    assert not _is_heading_line("第三者提供の制限の原則については、前述のとおりである。", title)


def _ppc(pid: str, doc_type: str, text: str):
    p = provision(pid, "", text)
    return p.model_copy(update={"doc_type": doc_type})


def test_linked_pairs_follow_citations_to_statute_paragraphs() -> None:
    statute = provision("appi:27:1", "（第三者提供の制限）", "あらかじめ本人の同意を得ないで" * 10)
    guide = _ppc("gl01:s061:1", "guideline", "法第27 条第1 項の解釈として、" + "説明" * 80)
    other = _ppc("qa:Q1-1:1", "qa", "法第99条に関する説明" + "説明" * 80)  # no such statute
    assert linked_pairs([statute, guide, other]) == [(statute, guide)]


def test_single_sampling_is_prefix_stable() -> None:
    corpus = [_ppc(f"s:{i}:1", "statute", "x" * 120) for i in range(30)]
    corpus += [_ppc(f"g:{i}:1", "guideline", "x" * 120) for i in range(30)]
    corpus += [_ppc(f"q:{i}:1", "qa", "x" * 120) for i in range(30)]
    small = sample_single_sources(corpus, 5, random.Random(1))
    large = sample_single_sources(corpus, 20, random.Random(1))
    assert [p.id for p in small] == [p.id for p in large[:5]]  # pilots reuse cached work
    assert {p.doc_type for p in large} == {"statute", "guideline", "qa"}


def test_citation_pattern() -> None:
    text = "原則同意が必要です【個人情報保護法 第二十七条第一項】。例外は【ガイドラインQ&A Q4-4】。"
    assert CITATION.findall(text) == ["個人情報保護法 第二十七条第一項", "ガイドラインQ&A Q4-4"]


def test_wilson_interval() -> None:
    lo, hi = wilson(45, 50)
    assert 0.78 < lo < 0.9 < hi < 0.97
    assert wilson(0, 0) == (0.0, 0.0)


def _result(gold: list[str], *, declined: bool, faithful: bool, score: float | None):
    return {
        "case": {"gold": gold},
        "status": "ok",
        "metrics": {
            "keypoint_score": score,
            "all_points_covered": score == 1.0,
            "faithful": faithful,
            "declined": declined,
            "citations": ["x"],
            "citations_valid": True,
            "gold_in_context": bool(gold),
            "gold_cited": bool(gold),
            "latency_s": 2.0,
            "cost_usd": 0.02,
            "output_tokens": 100,
        },
    }


def test_summarize_separates_answerable_and_unanswerable() -> None:
    summary = summarize(
        [
            _result(["a"], declined=False, faithful=True, score=1.0),
            _result(["b"], declined=True, faithful=True, score=0.0),
            _result([], declined=True, faithful=True, score=None),
            {"case": {"gold": []}, "status": "error", "error": "boom"},
        ]
    )
    assert summary["errors"] == 1
    assert summary["answerable"]["keypoint_score_mean"] == pytest.approx(0.5)
    assert summary["answerable"]["false_decline"]["rate"] == pytest.approx(0.5)
    assert summary["unanswerable"]["correct_decline"]["rate"] == 1.0


def test_qa_parsing_tags_descriptions_and_update_notes() -> None:
    from decision_rag.ingest.ppc import PpcSource, parse_qa_lines

    lines = [
        "(個人情報)",
        "Q1-1 防犯カメラの映像は個人情報に該当しますか。",
        "A1-1 特定の個人を識別できる場合は該当します。",
        "(令和5年5月追加)",  # an update note, not a topic tag
        "Q1-2 録音した通話内容は個人情報ですか。",
        "A1-2 識別できなければ該当しません。Q1-1 も参照してください。",
        "(要配慮個人情報)",
        "Q1-3 病歴は要配慮個人情報ですか。",
        "A1-3 該当します。",
    ]
    source = PpcSource("qa", "x.pdf", "ガイドラインQ&A", "qa")
    passages, groups, articles = parse_qa_lines(source, lines)

    assert [p.id for p in passages] == ["qa:Q1-1:1", "qa:Q1-2:1", "qa:Q1-3:1"]
    # Q1-1 and Q1-2 share the (個人情報) topic despite the update note between them
    assert [a.paragraph_ids for a in articles] == [["qa:Q1-1:1", "qa:Q1-2:1"], ["qa:Q1-3:1"]]
    assert "令和" not in articles[0].label
    # a reference to an earlier question inside an answer is not a new question
    assert "Q1-1 も参照" in passages[1].text
    # the chapter description lists every question, not only topic names
    [group] = groups
    for q in ("防犯カメラの映像", "録音した通話内容", "病歴は要配慮"):
        assert q in group.description


def test_qa_parsing_mon_style_and_three_level_numbers() -> None:
    from decision_rag.ingest.ppc import PpcSource, parse_qa_lines

    mon = [
        "(問II-1)公表されている情報も個人情報に当たるか。",
        "(答)",
        "要件に該当すれば個人情報に当たります。",
        "(問II-2)住宅ローンの残高は個人情報か。",
        "(答)",
        "照合できれば該当します(問II-1参照)。",
    ]
    passages, groups, _ = parse_qa_lines(PpcSource("finqa", "x.pdf", "金融Q&A", "qa"), mon)
    assert [p.id for p in passages] == ["finqa:QII-1:1", "finqa:QII-2:1"]
    assert passages[0].text.startswith("問II-1 公表されている")
    assert "\n答 要件に該当すれば" in passages[0].text
    assert [g.id for g in groups] == ["finqa_g02"]

    three = ["Q1-1-1 病院の運営に民間規律は適用されるか。", "A1-1-1 適用されます。"]
    two_level = PpcSource("qa", "x.pdf", "Q&A", "qa")
    # without three_level, Q1-1-1 reads as Q1-1 (as branch questions in the general Q&A do)
    assert [p.id for p in parse_qa_lines(two_level, three)[0]] == ["qa:Q1-1:1"]
    three_level = PpcSource("pubqa", "x.pdf", "Q&A", "qa", three_level=True)
    [passage] = parse_qa_lines(three_level, three)[0]
    assert passage.id == "pubqa:Q1-1-1:1"


def test_long_context_shards_keep_documents_whole() -> None:
    from decision_rag.index.llm import estimated_tokens, shard_corpus

    corpus = [
        provision(f"{doc}:{i}:1", "", "あ" * 1000)
        for doc in ("a", "b", "c", "d")
        for i in range(10)
    ]
    one_doc = estimated_tokens(corpus[:10])
    assert len(shard_corpus(corpus, budget=10 * one_doc)) == 1
    shards = shard_corpus(corpus, budget=int(2.5 * one_doc))
    assert len(shards) == 2
    assert [sorted({p.law_key for p in s}) for s in shards] == [["a", "b"], ["c", "d"]]
    with pytest.raises(ValueError):
        shard_corpus(corpus, budget=one_doc // 2)


def test_rrf_rewards_agreement_between_rankings() -> None:
    from decision_rag.index.dense import rrf

    fused = rrf([["a", "b", "c"], ["b", "d", "a"]], k=3)
    assert fused[0] == "b"  # ranked 2nd and 1st beats 1st and 3rd
    assert set(fused) == {"a", "b", "d"}


def test_dense_index_ranks_by_cosine() -> None:
    import numpy as np

    from decision_rag.index.dense import DenseIndex

    corpus = [provision(f"appi:{i}:1", "", "x") for i in range(3)]
    vectors = np.array([[1, 0], [0, 1], [0.6, 0.8]], dtype=np.float32)
    index = DenseIndex(corpus, vectors)
    assert [p.id for p, _ in index.search(np.array([0, 1], np.float32), 2)] == [
        "appi:1:1",
        "appi:2:1",
    ]


async def test_extend_judgements_relabels_from_new_judgments() -> None:
    from decision_rag.evals.retrieval_set import Judgement, PassageGrade, extend_judgements

    corpus = {p.id: p for p in (provision(f"appi:{i}:1", "", f"text {i}") for i in range(4))}

    class FakeClaude:
        def __init__(self):
            self.prompts = []

        async def ask(self, *, prompt, **_):
            self.prompts.append(prompt)
            # the judge sees new passages as P01, P02 ...; the first one answers
            return Judgement(
                grades=[
                    PassageGrade(passage_id="P01", grade="answers"),
                    PassageGrade(passage_id="P02", grade="unrelated"),
                ]
            )

    case = {
        "id": "s1",
        "category": "single",
        "question": "q",
        "gold": ["appi:0:1"],
        "related": [],
        "source_ids": ["appi:0:1"],
    }
    claude = FakeClaude()
    [updated], stats = await extend_judgements(
        claude,
        [case],
        corpus,
        candidates=[["appi:0:1", "appi:2:1", "appi:3:1"]],
        previously_judged=[{"appi:0:1", "appi:1:1"}],
    )
    assert len(claude.prompts) == 1 and "text 0" not in claude.prompts[0]  # only unjudged
    assert updated["gold"] == ["appi:0:1", "appi:2:1"]
    assert updated["category"] == "multi"
    assert updated["judged"] == ["appi:0:1", "appi:1:1", "appi:2:1", "appi:3:1"]
    assert stats["category_changes"] == {"single->multi": 1}


def test_benchmark_summary() -> None:
    from decision_rag.evals.benchmark import Samples

    s = Samples(seconds=[1.0, 2.0, 3.0, 4.0], usd=[0.001] * 4, calls=[9, 9, 10, 10])
    summary = s.summary()
    assert summary["p50_s"] == 2.5 and summary["p90_s"] == 4.0
    assert summary["usd_per_1000_queries"] == 1.0
    assert summary["api_calls_per_query"] == 9.5
