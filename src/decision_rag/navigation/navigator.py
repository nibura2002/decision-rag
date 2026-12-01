"""DecisionRAG: retriever-free retrieval by navigating the document tree with Jev.

Algorithm 1 of "Retriever-Free Retrieval: Navigating Documents with Decision Models"
(Wan et al., arXiv 2610.35868), on the statute tree:

    C <- all groups
    for each level (group, article):
        p <- BinaryJudge(question, C)      one shared context, one Noul per candidate
        C <- children of top-k(C, p)       pruning is irreversible
    p <- BinaryJudge(question, C)          passages
    R <- top-r(C, p)
    reorder R[:m] by ChoiceJudge(question, R[:m]); companion Noul says whether any answers

No embedding or lexical index is used at query time.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from pydantic import BaseModel, Field
from typesafe_sdk import Noul

from decision_rag.jev.client import Judge
from decision_rag.models import Provision
from decision_rag.navigation.tree import DocumentTree
from decision_rag.questions import (
    NAV_BUDGET,
    NO,
    YES,
    article_question,
    group_question,
    passage_question,
    rerank_questions,
)


class ScoredNode(BaseModel):
    id: str
    label: str
    score: float


class RankedPassage(BaseModel):
    provision_id: str
    label: str
    caption: str
    text: str
    binary: float  # P(yes) from the passage-level Noul
    choice: float | None = None  # share of the final Choice, for the reranked shortlist


class NavigationResult(BaseModel):
    question: str
    passages: list[RankedPassage]
    answerable: float | None  # companion Noul over the shortlist
    trace: dict[str, list[ScoredNode]] = Field(default_factory=dict)  # per level, all scored
    jev_requests: list[str] = Field(default_factory=list)
    jev_input_tokens: int = 0  # billed input tokens across all requests (output is free)
    model: str | None = None

    @property
    def answerable_verdict(self) -> str:
        if self.answerable is None:
            return "unknown"
        if self.answerable >= YES:
            return "yes"
        if self.answerable <= NO:
            return "no"
        return "unsure"


@dataclass
class DecisionNavigator:
    tree: DocumentTree
    corpus: dict[str, Provision]
    judge: Judge
    budget: dict[str, int] = field(default_factory=lambda: dict(NAV_BUDGET))

    async def navigate(self, question: str) -> NavigationResult:
        question = question.strip()
        requests: list[str] = []
        tokens: list[int] = []
        trace: dict[str, list[ScoredNode]] = {}
        model: str | None = None

        # Level 1: groups
        groups = {g.id: (g.title, g.description) for g in self.tree.groups}
        group_scores, model = await self._score_level(
            question, groups, group_question, "groups", requests, tokens
        )
        trace["groups"] = group_scores
        kept_groups = {s.id for s in group_scores[: self.budget["groups_kept"]]}

        # Level 2: articles under the kept groups
        articles = {
            a: (self.tree.articles[a].label, self.tree.articles[a].description)
            for g in self.tree.groups
            if g.id in kept_groups
            for a in g.article_ids
        }
        article_scores, _ = await self._score_level(
            question, articles, article_question, "articles", requests, tokens
        )
        trace["articles"] = article_scores
        kept_articles = [s.id for s in article_scores[: self.budget["articles_kept"]]]

        # Level 3: passages (paragraphs) of the kept articles, scored in one shared context
        passages = {
            _passage_key(pid): (self.corpus[pid].label, self.corpus[pid].text)
            for a in kept_articles
            for pid in self.tree.articles[a].paragraph_ids
        }
        passage_scores, _ = await self._score_level(
            question, passages, passage_question, "passages", requests, tokens
        )
        trace["passages"] = passage_scores
        ranked = [
            self._ranked(_provision_id(s.id), s.score)
            for s in passage_scores[: self.budget["passages_ranked"]]
        ]

        # Final: Choice rerank of the shortlist + companion Noul
        answerable = None
        shortlist = ranked[: self.budget["choice_rerank"]]
        if shortlist:
            state = {"question": question, "passages": {p.label: p.text for p in shortlist}}
            answers = await self.judge.ask(
                state, rerank_questions([p.label for p in shortlist]), purpose="nav:rerank"
            )
            requests.append(answers.key)
            tokens.append(answers.input_tokens)
            choice = answers.choices["best_passage"]
            for p in shortlist:
                p.choice = choice.probabilities.get(p.label, 0.0)
            shortlist.sort(key=lambda p: (-(p.choice or 0.0), -p.binary))
            ranked = shortlist + ranked[len(shortlist) :]
            answerable = answers.nouls["answerable"]

        return NavigationResult(
            question=question,
            passages=ranked,
            answerable=answerable,
            trace=trace,
            jev_requests=requests,
            jev_input_tokens=sum(tokens),
            model=model,
        )

    async def _score_level(
        self,
        question: str,
        candidates: dict[str, tuple[str, str]],
        make_question: Callable[[str], Noul],
        level: str,
        requests: list[str],
        tokens: list[int],
    ) -> tuple[list[ScoredNode], str | None]:
        """One Noul per candidate over a shared context; large pools split in parallel."""
        if not candidates:
            return [], None
        ids = list(candidates)
        size = self.budget["candidates_per_request"]
        batches = [ids[i : i + size] for i in range(0, len(ids), size)]
        results = await asyncio.gather(
            *(
                self.judge.ask(
                    {"question": question, "candidates": {c: candidates[c][1] for c in batch}},
                    {c: make_question(c) for c in batch},
                    purpose=f"nav:{level}:{n}",
                )
                for n, batch in enumerate(batches)
            )
        )
        scored: list[ScoredNode] = []
        for answers in results:
            requests.append(answers.key)
            tokens.append(answers.input_tokens)
            scored.extend(
                ScoredNode(id=c, label=candidates[c][0], score=p) for c, p in answers.nouls.items()
            )
        # Ties broken by document order so runs are deterministic.
        order = {c: i for i, c in enumerate(ids)}
        scored.sort(key=lambda s: (-s.score, order[s.id]))
        return scored, results[0].model

    def _ranked(self, provision_id: str, score: float) -> RankedPassage:
        p = self.corpus[provision_id]
        return RankedPassage(
            provision_id=p.id, label=p.label, caption=p.caption, text=p.text, binary=score
        )


def _passage_key(provision_id: str) -> str:
    """`appi:27:1` -> `appi__27__1`: candidate ids appear in question text as state paths."""
    return provision_id.replace(":", "__")


def _provision_id(passage_key: str) -> str:
    return passage_key.replace("__", ":")


def top_ids(result: NavigationResult, k: int) -> Sequence[str]:
    return [p.provision_id for p in result.passages[:k]]
