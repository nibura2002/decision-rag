from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from decision_rag.index.bm25 import BM25Index, tokenize
from decision_rag.ingest.egov import LawSource
from decision_rag.ingest.parse import parse_law, to_kanji
from decision_rag.jev.client import JevClient, JevError, request_key
from decision_rag.models import Outcome
from decision_rag.pipeline import DecisionRAG
from decision_rag.questions import (
    PASSAGE_QUESTIONS,
    REL_THIRD_PARTY,
    TOPIC_BREACH,
    TOPIC_THIRD_PARTY,
)
from tests.conftest import FakeJudge

# --------------------------------------------------------------------------- ingest


@pytest.mark.parametrize(
    ("n", "kanji"), [(1, "一"), (10, "十"), (27, "二十七"), (100, "百"), (115, "百十五")]
)
def test_to_kanji(n: int, kanji: str) -> None:
    assert to_kanji(n) == kanji


def _node(tag: str, *children, **attr):
    return {"tag": tag, "attr": attr, "children": list(children)}


def test_parse_law_paragraphs_items_and_skips_suppl() -> None:
    article = _node(
        "Article",
        _node("ArticleCaption", "（第三者提供の制限）"),
        _node("ArticleTitle", "第二十七条"),
        _node(
            "Paragraph",
            _node(
                "ParagraphSentence",
                _node("Sentence", "次に掲げる場合を除くほか、提供してはならない。"),
            ),
            _node(
                "Item",
                _node("ItemTitle", "一"),
                _node("ItemSentence", _node("Sentence", "法令に基づく場合")),
                Num="1",
            ),
            Num="1",
        ),
        _node("Paragraph", _node("ParagraphSentence", _node("Sentence", "削除")), Num="2"),
        Num="27",
    )
    suppl = _node(
        "SupplProvision",
        _node("Article", _node("Paragraph", _node("ParagraphSentence", "附則"), Num="1"), Num="1"),
    )
    data = {
        "revision_info": {
            "law_title": "個人情報の保護に関する法律",
            "law_revision_id": "r1",
            "amendment_enforcement_date": "2026-11-02",
        },
        "law_full_text": _node("Law", _node("LawBody", _node("MainProvision", article), suppl)),
    }
    [p] = parse_law(LawSource("appi", "415AC0000000057", "個人情報保護法"), data)
    assert p.id == "appi:27:1"
    assert p.label == "個人情報保護法 第二十七条第一項"
    assert p.items[0].text == "法令に基づく場合"
    assert "一　法令に基づく場合" in p.text


# --------------------------------------------------------------------------- retrieval


def test_tokenize_bigrams_normalises_width() -> None:
    assert tokenize("第三者") == ["第三", "三者"]
    assert tokenize("ＡＢ") == ["ab"]


def test_bm25_ranks_matching_provision_first(index: BM25Index) -> None:
    hits = index.search("提携先に個人データを第三者提供したいが同意がない", 3)
    assert hits[0].provision.id == "appi:27:1"


# --------------------------------------------------------------------------- pipeline


async def test_pipeline_third_party_no_consent(index: BM25Index) -> None:
    judge = FakeJudge(
        nouls={
            "covers_sharing_personal_data_with_another_party": 0.95,
            "tp_hands_over_personal_data": 0.95,
        },
        choices={"topic": TOPIC_THIRD_PARTY, "tp_recipient_relationship": REL_THIRD_PARTY},
    )
    result = await DecisionRAG(index=index, judge=judge, top_k=3).decide(
        "会員の購入履歴を提携先の広告会社に提供したい。同意は取っていない。"
    )
    assert result.outcome is Outcome.NOT_PERMITTED
    assert result.topic == TOPIC_THIRD_PARTY
    assert any(c.provision_id == "appi:27:1" and c.source == "rule" for c in result.citations)
    # one facts request (all topics, speculative) + one gating request per retrieved passage
    purposes = [p for p, _ in judge.calls]
    assert purposes.count("facts") == 1
    assert len([p for p in purposes if p.startswith("gate:")]) == len(result.retrieved)
    # the statutory exceptions were asked as questions built from the law text
    assert "tp_exception_1" in result.judgments["nouls"]


async def test_pipeline_gating_drops_off_topic_passages(index: BM25Index) -> None:
    judge = FakeJudge(
        nouls={
            "covers_sharing_personal_data_with_another_party": 0.95,
            "tp_hands_over_personal_data": 0.95,
            "tp_consent": 0.95,
        },
        choices={"topic": TOPIC_THIRD_PARTY, "tp_recipient_relationship": REL_THIRD_PARTY},
        gate={"about_same_activity": 0.1, "decides_scenario": 0.9},
    )
    result = await DecisionRAG(index=index, judge=judge, top_k=5).decide(
        "同意を得て提携先に提供する"
    )
    assert all(r.route == "dropped" for r in result.retrieved)
    assert all(c.source == "rule" for c in result.citations)


async def test_pipeline_breach_single_number_needs_no_choice(index: BM25Index) -> None:
    judge = FakeJudge(
        nouls={
            "covers_reporting_a_personal_data_leak": 0.95,
            "br_leak_confirmed": 0.95,
            "br_headcount_stated": 0.95,
        },
        choices={"topic": TOPIC_BREACH},
    )
    result = await DecisionRAG(index=index, judge=judge, top_k=2).decide(
        "誤送信で会員2,300人のメールアドレスが漏えいした。"
    )
    assert result.outcome is Outcome.REQUIRED
    assert "br_headcount_value" not in judge.calls[0][1]  # state is scenario only
    assert any(r.rule == "7-1-4" for r in result.reasons)


async def test_pipeline_out_of_scope(index: BM25Index) -> None:
    judge = FakeJudge(nouls={})  # every covers_* Noul defaults to 0.05
    result = await DecisionRAG(index=index, judge=judge, top_k=2).decide(
        "法人税の申告期限を過ぎた。"
    )
    assert result.outcome is Outcome.UNSUPPORTED
    assert result.topic is None


# --------------------------------------------------------------------------- jev client


async def test_replay_mode_miss_is_an_error_not_an_answer(tmp_path: Path) -> None:
    client = JevClient(api_key=None, model="jev-1.14.0", cache_dir=tmp_path, mode="replay")
    with pytest.raises(JevError):
        await client.ask({"scenario": "x"}, PASSAGE_QUESTIONS, purpose="test")


async def test_replay_mode_reads_recorded_answer(tmp_path: Path) -> None:
    state = {"scenario": "x"}
    key = request_key("jev-1.14.0", state, PASSAGE_QUESTIONS)
    (tmp_path / f"{key}.json").write_text(
        json.dumps(
            {
                "model": "jev-1.14.0",
                "answers": {
                    "about_same_activity": {"type": "noul", "noul": 0.8},
                    "decides_scenario": {"type": "noul", "noul": 0.2},
                },
            }
        )
    )
    client = JevClient(api_key=None, model="jev-1.14.0", cache_dir=tmp_path, mode="replay")
    answers = await client.ask(state, PASSAGE_QUESTIONS, purpose="test")
    assert answers.nouls == {"about_same_activity": 0.8, "decides_scenario": 0.2}


def test_live_mode_without_key_fails_fast(tmp_path: Path) -> None:
    with pytest.raises(JevError, match="TYPESAFE_API_KEY"):
        JevClient(api_key=None, model="jev-1.14.0", cache_dir=tmp_path, mode="live")


# --------------------------------------------------------------------------- api


def test_api_decision_and_jev_failure(index: BM25Index, monkeypatch: pytest.MonkeyPatch) -> None:
    from decision_rag import api
    from decision_rag.config import get_settings

    monkeypatch.setenv("JEV_MODE", "replay")  # the lifespan must not need an API key
    get_settings.cache_clear()

    class FailingJudge(FakeJudge):
        async def ask(self, *args, **kwargs):
            raise JevError("boom")

    with TestClient(api.app) as http:  # lifespan needs data/corpus.jsonl from `ingest`
        api.app.state.compliance = DecisionRAG(
            index=index,
            judge=FakeJudge(
                nouls={
                    "covers_sharing_personal_data_with_another_party": 0.95,
                    "tp_hands_over_personal_data": 0.05,
                },
                choices={"topic": TOPIC_THIRD_PARTY},
            ),
            top_k=2,
        )
        ok = http.post("/v1/decisions", json={"scenario": "来店者数の統計表を取引先に共有したい。"})
        assert ok.status_code == 200
        assert ok.json()["outcome"] == "not_applicable"

        api.app.state.compliance = DecisionRAG(index=index, judge=FailingJudge(), top_k=2)
        failed = http.post(
            "/v1/decisions", json={"scenario": "来店者数の統計表を取引先に共有したい。"}
        )
        assert failed.status_code == 502


async def test_pipeline_unsupported_when_companion_noul_disagrees_with_choice(
    index: BM25Index,
) -> None:
    # The Choice picks third-party sharing, but only the breach companion Noul says yes.
    judge = FakeJudge(
        nouls={"covers_reporting_a_personal_data_leak": 0.95},
        choices={"topic": TOPIC_THIRD_PARTY},
    )
    result = await DecisionRAG(index=index, judge=judge, top_k=2).decide("誤送信が発生した。")
    assert result.outcome is Outcome.UNSUPPORTED
    assert result.retrieved == []


async def test_gate_drops_provision_on_a_different_kind_of_information(index: BM25Index) -> None:
    judge = FakeJudge(
        nouls={
            "covers_sharing_personal_data_with_another_party": 0.95,
            "tp_consent": 0.95,
            "tp_hands_over_personal_data": 0.95,
        },
        choices={"topic": TOPIC_THIRD_PARTY, "tp_recipient_relationship": REL_THIRD_PARTY},
        gate={
            "about_same_activity": 0.9,
            "decides_scenario": 0.9,
            "covers_this_kind_of_information": 0.1,
        },
    )
    result = await DecisionRAG(index=index, judge=judge, top_k=3).decide(
        "同意を得て提携先に提供する"
    )
    assert all(r.route == "dropped" for r in result.retrieved)
