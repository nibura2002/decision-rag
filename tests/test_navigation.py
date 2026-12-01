"""DecisionRAG navigation: tree building, Algorithm 1 pruning, rerank, metrics."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from decision_rag.ingest.egov import LAWS
from decision_rag.jev.client import ChoiceResult, JevAnswers, Question
from decision_rag.models import Provision
from decision_rag.navigation.evaluate import abstained, mean_scores, score_ranking
from decision_rag.navigation.navigator import DecisionNavigator, _passage_key, _provision_id
from decision_rag.navigation.tree import DocumentTree, build_tree
from tests.conftest import provision


def _node(tag: str, *children, **attr):
    return {"tag": tag, "attr": attr, "children": list(children)}


def _article(num: str, caption: str, *paragraph_texts: str):
    paragraphs = [
        _node("Paragraph", _node("ParagraphSentence", _node("Sentence", t)), Num=str(i))
        for i, t in enumerate(paragraph_texts, start=1)
    ]
    return _node(
        "Article",
        _node("ArticleCaption", caption),
        _node("ArticleTitle", f"第{num}条"),
        *paragraphs,
        Num=num,
    )


@pytest.fixture
def tree_and_corpus(tmp_path: Path) -> tuple[DocumentTree, dict[str, Provision]]:
    """Two chapters in the Act; the Order and Rules exist but are flat (no chapters)."""
    act = _node(
        "Law",
        _node(
            "LawBody",
            _node(
                "MainProvision",
                _node(
                    "Chapter",
                    _node("ChapterTitle", "第一章　総則"),
                    _article("2", "（定義）", "「個人データ」とは…"),
                ),
                _node(
                    "Chapter",
                    _node("ChapterTitle", "第四章　義務"),
                    _article(
                        "27",
                        "（第三者提供の制限）",
                        "同意を得ないで提供してはならない。",
                        "オプトアウト",
                    ),
                    _article("23", "（安全管理措置）", "安全管理のために必要な措置"),
                ),
            ),
        ),
    )
    flat = _node("Law", _node("LawBody", _node("MainProvision", _article("1", "（定義）", "用語"))))
    meta = {"revision_info": {"law_title": "t", "law_revision_id": "r"}}
    corpus: list[Provision] = []
    for source, body in zip(LAWS, [act] + [flat] * (len(LAWS) - 1), strict=True):
        (tmp_path / f"{source.law_id}.json").write_text(json.dumps({**meta, "law_full_text": body}))
    corpus = [
        provision("appi:2:1", "（定義）", "「個人データ」とは…"),
        provision("appi:27:1", "（第三者提供の制限）", "同意を得ないで提供してはならない。"),
        provision("appi:27:2", "（第三者提供の制限）", "オプトアウト"),
        provision("appi:23:1", "（安全管理措置）", "安全管理のために必要な措置"),
        provision("appi_order:1:1", "（定義）", "用語"),
        provision("appi_rules:1:1", "（定義）", "用語"),
    ]
    return build_tree(corpus, tmp_path), {p.id: p for p in corpus}


def test_tree_uses_statute_structure(tree_and_corpus) -> None:
    tree, _ = tree_and_corpus
    titles = [g.title for g in tree.groups]
    assert titles[:2] == ["個人情報保護法 > 第一章　総則", "個人情報保護法 > 第四章　義務"]
    assert "個人情報保護法施行令（全体）" in titles  # a law without chapters is one group
    chapter4 = tree.groups[1]
    assert chapter4.article_ids == ["appi_27", "appi_23"]
    assert "（第三者提供の制限）" in chapter4.description  # captions summarise the group
    assert tree.articles["appi_27"].paragraph_ids == ["appi:27:1", "appi:27:2"]


class ScriptedJudge:
    """Scores candidates by id from a table; records every request's candidate set."""

    def __init__(self, scores: dict[str, float], best: str | None = None, answerable=0.9):
        self.scores, self.best, self.answerable = scores, best, answerable
        self.requests: list[tuple[str, list[str]]] = []

    async def ask(self, state: Any, questions: Mapping[str, Question], *, purpose: str):
        self.requests.append((purpose, list(questions)))
        out = JevAnswers(key=f"k{len(self.requests)}", model="fake")
        for qid, q in questions.items():
            if q.type == "choice":
                options = list(q.criteria)
                pick = self.best if self.best in options else options[0]
                out.choices[qid] = ChoiceResult(pick, {o: float(o == pick) for o in options}, 1.0)
            elif qid == "answerable":
                out.nouls[qid] = self.answerable
            else:
                out.nouls[qid] = self.scores.get(qid, 0.05)
        return out


async def test_navigation_prunes_each_level_and_reranks(tree_and_corpus) -> None:
    tree, corpus = tree_and_corpus
    chapter4 = tree.groups[1].id
    judge = ScriptedJudge(
        {
            chapter4: 0.9,
            "appi_27": 0.9,
            "appi_23": 0.2,
            _passage_key("appi:27:1"): 0.6,
            _passage_key("appi:27:2"): 0.8,
        },
        best="個人情報保護法 第27条第1項",
    )
    budget = {
        "groups_kept": 1,
        "articles_kept": 1,
        "passages_ranked": 5,
        "choice_rerank": 5,
        "answer_passages": 5,
        "candidates_per_request": 50,
    }
    result = await DecisionNavigator(tree=tree, corpus=corpus, judge=judge, budget=budget).navigate(
        "名簿を他社に渡してよいか"
    )

    purposes = [p for p, _ in judge.requests]
    assert purposes == ["nav:groups:0", "nav:articles:0", "nav:passages:0", "nav:rerank"]
    # only the kept group's articles, and only the kept article's paragraphs, were scored
    assert set(judge.requests[1][1]) == {"appi_27", "appi_23"}
    assert set(judge.requests[2][1]) == {_passage_key("appi:27:1"), _passage_key("appi:27:2")}
    # binary order was 27-2 then 27-1; the Choice moved 27-1 to the top
    assert [p.provision_id for p in result.passages] == ["appi:27:1", "appi:27:2"]
    assert result.answerable_verdict == "yes"
    assert len(result.jev_requests) == 4


async def test_large_pools_are_split_into_parallel_requests(tree_and_corpus) -> None:
    tree, corpus = tree_and_corpus
    judge = ScriptedJudge({})
    budget = {
        "groups_kept": 5,
        "articles_kept": 5,
        "passages_ranked": 5,
        "choice_rerank": 5,
        "answer_passages": 5,
        "candidates_per_request": 2,
    }
    await DecisionNavigator(tree=tree, corpus=corpus, judge=judge, budget=budget).navigate("q")
    group_requests = [ids for p, ids in judge.requests if p.startswith("nav:groups")]
    assert len(group_requests) == 2  # 4 groups, 2 per request
    assert all(len(ids) <= 2 for ids in group_requests)


def test_passage_key_round_trip() -> None:
    for pid in ["appi:27:1", "appi_rules:45_2:4"]:
        assert _provision_id(_passage_key(pid)) == pid


def test_metrics() -> None:
    s = score_ranking(["a", "b", "c"], ["b"])
    assert (s.hit_at_1, s.recall_at_5, s.reciprocal_rank) == (0.0, 1.0, 0.5)
    multi = score_ranking(["x", "a", "y", "b"], ["a", "b", "c"])
    assert multi.recall_at_5 == pytest.approx(2 / 3)
    assert multi.all_gold_at_10 == 0.0
    assert score_ranking(["a", "b"], ["a", "b"]).ndcg_at_10 == pytest.approx(1.0)
    assert mean_scores([s, multi])["reciprocal_rank"] == pytest.approx(0.5)
    assert abstained(0.1) and not abstained(0.5) and not abstained(None)


def test_api_answer_without_generation_key(tree_and_corpus, monkeypatch) -> None:
    from fastapi.testclient import TestClient

    from decision_rag import api
    from decision_rag.config import get_settings
    from decision_rag.navigation.generate import AnswerGenerator

    monkeypatch.setenv("JEV_MODE", "replay")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    get_settings.cache_clear()
    tree, corpus = tree_and_corpus
    with TestClient(api.app) as http:  # lifespan needs data/ from `ingest`
        api.app.state.navigator = DecisionNavigator(
            tree=tree, corpus=corpus, judge=ScriptedJudge({tree.groups[1].id: 0.9})
        )
        api.app.state.generator = AnswerGenerator(api_key=None, model="claude-opus-5-5")
        response = http.post("/v1/answers", json={"question": "名簿を他社に渡してよいか"})
    assert response.status_code == 200
    body = response.json()
    assert body["answer"] is None
    assert "ANTHROPIC_API_KEY" in body["generation_error"]  # said plainly, not faked
    assert body["retrieval"]["passages"]
    get_settings.cache_clear()
