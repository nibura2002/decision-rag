"""Domain types shared across ingestion, retrieval, decisions and the API."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class ProvisionItem(BaseModel):
    """A numbered item (号) inside a paragraph, e.g. 第二十七条第一項第一号."""

    num: str
    title: str  # 一, 二, ...
    text: str


class Provision(BaseModel):
    """One retrievable chunk: a single paragraph (項) of an article, with its items."""

    id: str  # e.g. "appi:27:1"
    law_key: str  # registry key, e.g. "appi"
    law_id: str  # e-Gov law id
    law_title: str
    law_abbrev: str
    revision_id: str
    enforcement_date: str | None
    article_num: str  # e-Gov Num attr, e.g. "27" or "26_2"
    article_title: str  # 第二十七条
    caption: str  # （第三者提供の制限）
    paragraph_num: int
    label: str  # 個人情報保護法 第二十七条第一項
    text: str  # paragraph sentences + items, as plain text
    items: list[ProvisionItem] = Field(default_factory=list)
    # statute (e-Gov 項), guideline (PPC guideline section chunk), qa (one PPC Q&A pair)
    doc_type: str = "statute"

    def for_state(self) -> dict[str, str]:
        """The fields a reader needs to judge this provision; nothing else."""
        return {"citation": self.label, "caption": self.caption, "text": self.text}


class Outcome(StrEnum):
    PERMITTED = "permitted"
    PERMITTED_WITH_CONDITIONS = "permitted_with_conditions"
    NOT_PERMITTED = "not_permitted"
    REQUIRED = "required"
    NOT_REQUIRED = "not_required"
    NOT_APPLICABLE = "not_applicable"
    NEEDS_REVIEW = "needs_review"
    UNSUPPORTED = "unsupported"


class Reason(BaseModel):
    """One step of the truth table that fired, with the provisions it rests on."""

    rule: str  # stable id of the rule, for audits and tests
    message: str  # Japanese explanation for the user
    provision_ids: list[str] = Field(default_factory=list)


class Citation(BaseModel):
    provision_id: str
    label: str
    caption: str
    text: str
    source: str  # "rule" (truth table relied on it) or "retrieved" (gated by Jev)
    relevance: float | None = None


class RetrievedPassage(BaseModel):
    provision_id: str
    label: str
    bm25: float
    gate: dict[str, float] = Field(default_factory=dict)
    route: str = "unscored"  # supporting / context / dropped


class DecisionResult(BaseModel):
    scenario: str
    topic: str | None
    outcome: Outcome
    summary: str
    reasons: list[Reason]
    conditions: list[Reason] = Field(default_factory=list)
    unresolved: list[str] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    judgments: dict[str, Any] = Field(default_factory=dict)
    retrieved: list[RetrievedPassage] = Field(default_factory=list)
    jev_requests: list[str] = Field(default_factory=list)  # cache keys of every request sent
    model: str | None = None
