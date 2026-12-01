"""Helpers the truth tables share: reading Noul/Choice answers into three-valued facts."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from decision_rag.jev.client import ChoiceResult
from decision_rag.models import Outcome, Reason
from decision_rag.questions import CHOICE_MIN, NO, YES


class Tri(Enum):
    YES = "yes"
    NO = "no"
    UNSURE = "unsure"


@dataclass
class Judgments:
    """Jev's answers for one scenario. Truth tables read only through these methods."""

    nouls: dict[str, float]
    choices: dict[str, ChoiceResult] = field(default_factory=dict)

    def tri(self, qid: str) -> Tri:
        p = self.nouls[qid]
        if p >= YES:
            return Tri.YES
        if p <= NO:
            return Tri.NO
        return Tri.UNSURE

    def yes(self, qid: str) -> bool:
        return self.tri(qid) is Tri.YES

    def no(self, qid: str) -> bool:
        return self.tri(qid) is Tri.NO

    def unsure(self, qid: str) -> bool:
        return self.tri(qid) is Tri.UNSURE

    def choice(self, qid: str) -> str | None:
        """The top option, or None when the distribution is too flat to act on."""
        result = self.choices[qid]
        return result.choice if result.top_probability >= CHOICE_MIN else None


@dataclass
class Decision:
    outcome: Outcome
    summary: str
    reasons: list[Reason] = field(default_factory=list)
    conditions: list[Reason] = field(default_factory=list)
    unresolved: list[str] = field(default_factory=list)

    @property
    def provision_ids(self) -> list[str]:
        seen: dict[str, None] = {}
        for reason in [*self.reasons, *self.conditions]:
            for pid in reason.provision_ids:
                seen.setdefault(pid, None)
        return list(seen)
