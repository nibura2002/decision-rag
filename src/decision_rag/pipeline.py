"""Decision RAG pipeline.

    scenario
      ├─ phase 1, request A (state = scenario): routing + every fact question for every
      │     topic (speculative fan-out: questions that share a state go in one request)
      ├─ retrieve: BM25 top-k over the statute corpus, query = scenario + routed topic terms
      └─ phase 2, requests B..N (state = scenario + one provision): passage gating, concurrent
    → code: route topic → truth table → outcome, reasons, conditions, unresolved
    → citations: provisions the rules relied on + retrieved provisions Jev judged decisive

Retrieval feeds the decision in two ways: the statutory exceptions of APPI 27(1) are turned
into questions straight from the ingested law text, and the gated passages become the
citations shown to the user. The decision itself is never delegated to the model.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass

from decision_rag.decisions import breach, third_party
from decision_rag.decisions.base import Decision, Judgments
from decision_rag.index.bm25 import BM25Index
from decision_rag.jev.client import JevAnswers, Judge
from decision_rag.models import (
    Citation,
    DecisionResult,
    Outcome,
    Provision,
    RetrievedPassage,
)
from decision_rag.questions import (
    BREACH_QUESTIONS,
    GATE,
    PASSAGE_QUESTIONS,
    ROUTING_QUESTIONS,
    THIRD_PARTY_QUESTIONS,
    TOPIC_BREACH,
    TOPIC_THIRD_PARTY,
    exception_questions,
    headcount_question,
)

log = logging.getLogger(__name__)

TOPIC_HINTS = {
    TOPIC_THIRD_PARTY: third_party.RETRIEVAL_HINT,
    TOPIC_BREACH: breach.RETRIEVAL_HINT,
}


def route_passage(gate: dict[str, float]) -> str:
    if gate["about_same_activity"] < GATE["about_min"]:
        return "dropped"
    if gate["covers_this_kind_of_information"] < GATE["same_info_min"]:
        return "dropped"
    if gate["decides_scenario"] >= GATE["decides_min"]:
        return "supporting"
    return "context"


@dataclass
class DecisionRAG:
    index: BM25Index
    judge: Judge
    top_k: int = 8
    model: str | None = None

    @property
    def corpus(self) -> dict[str, Provision]:
        return self.index.by_id

    # ------------------------------------------------------------------ retrieval
    def retrieve(self, scenario: str, topic: str) -> list[tuple[Provision, float]]:
        """BM25 over the scenario plus the routed topic's legal vocabulary."""
        query = f"{scenario} {TOPIC_HINTS[topic]}"
        return [(hit.provision, hit.score) for hit in self.index.search(query, self.top_k)]

    async def gate(self, scenario: str, provision: Provision) -> JevAnswers:
        state = {"scenario": scenario, "provision": provision.for_state()}
        return await self.judge.ask(state, PASSAGE_QUESTIONS, purpose=f"gate:{provision.id}")

    # ------------------------------------------------------------------ facts
    def fact_questions(self, scenario: str) -> tuple[dict, list[breach.NumberCandidate]]:
        candidates = breach.find_number_candidates(scenario)
        questions = {
            **ROUTING_QUESTIONS,
            **THIRD_PARTY_QUESTIONS,
            **exception_questions(self.corpus[third_party.P27_1].items),
            **BREACH_QUESTIONS,
        }
        if len(candidates) >= 2:
            questions.update(headcount_question([c.surface for c in candidates]))
        return questions, candidates

    # ------------------------------------------------------------------ decide
    async def decide(self, scenario: str) -> DecisionResult:
        scenario = scenario.strip()
        questions, candidates = self.fact_questions(scenario)

        # Phase 1: one request answers routing and every fact question (shared state).
        facts = await self.judge.ask({"scenario": scenario}, questions, purpose="facts")
        judgments = Judgments(nouls=facts.nouls, choices=facts.choices)
        topic = self._topic(judgments)

        # Phase 2: the routed topic shapes the retrieval query, so gating waits for it.
        hits = self.retrieve(scenario, topic) if topic else []
        gates = await asyncio.gather(*(self.gate(scenario, p) for p, _ in hits))

        retrieved = [
            RetrievedPassage(
                provision_id=p.id,
                label=p.label,
                bm25=score,
                gate=g.nouls,
                route=route_passage(g.nouls),
            )
            for (p, score), g in zip(hits, gates, strict=True)
        ]

        if topic is None:
            decision = Decision(
                Outcome.UNSUPPORTED,
                "このPoCが扱う判断（第三者提供の可否・漏えい等報告の要否）に当たらない相談です。",
            )
        elif topic == TOPIC_THIRD_PARTY:
            decision = third_party.decide(judgments, self.corpus[third_party.P27_1].items)
        else:
            # A single stated figure needs no Choice: Jev only confirms it is the headcount.
            if len(candidates) == 1 and "br_headcount_value" not in judgments.choices:
                judgments = _single_candidate(judgments, candidates[0].surface)
            decision = breach.decide(judgments, candidates)

        return DecisionResult(
            scenario=scenario,
            topic=topic,
            outcome=decision.outcome,
            summary=decision.summary,
            reasons=decision.reasons,
            conditions=decision.conditions,
            unresolved=decision.unresolved,
            citations=self._citations(decision, retrieved),
            judgments=_judgment_dump(judgments),
            retrieved=retrieved,
            jev_requests=[facts.key, *(g.key for g in gates)],
            model=facts.model,
        )

    def _topic(self, j: Judgments) -> str | None:
        """The picked topic, only if its companion Noul confirms the situation fits it."""
        topic = j.choice("topic")
        if topic is None or not j.yes(f"covers_{topic}"):
            return None
        return topic

    def _citations(self, decision: Decision, retrieved: list[RetrievedPassage]) -> list[Citation]:
        out: dict[str, Citation] = {}
        for pid in decision.provision_ids:
            p = self.corpus.get(pid)
            if p:
                out[pid] = Citation(
                    provision_id=pid, label=p.label, caption=p.caption, text=p.text, source="rule"
                )
        for r in retrieved:
            if r.route == "supporting" and r.provision_id not in out:
                p = self.corpus[r.provision_id]
                out[r.provision_id] = Citation(
                    provision_id=p.id,
                    label=p.label,
                    caption=p.caption,
                    text=p.text,
                    source="retrieved",
                    relevance=r.gate.get("decides_scenario"),
                )
        return list(out.values())


def _single_candidate(j: Judgments, surface: str) -> Judgments:
    from decision_rag.jev.client import ChoiceResult

    choices = dict(j.choices)
    choices["br_headcount_value"] = ChoiceResult(surface, {surface: 1.0}, 1.0)
    return Judgments(nouls=j.nouls, choices=choices)


def _judgment_dump(j: Judgments) -> dict:
    return {
        "nouls": {k: round(v, 3) for k, v in j.nouls.items()},
        "choices": {
            k: {
                "choice": c.choice,
                "probabilities": {o: round(p, 3) for o, p in c.probabilities.items()},
            }
            for k, c in j.choices.items()
        },
    }
