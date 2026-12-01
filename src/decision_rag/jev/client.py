"""Thin wrapper around the TypeSafe SDK.

Responsibilities, and nothing else:
- send one System One request (state + questions) and return plain typed answers;
- keep the exact payload of every request on disk, keyed by its hash, so any answer can be
  audited and rerun, and tests and demos can replay without an API key;
- surface failures as `JevError`, never as an answer (a failed call is not a "no").
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from typesafe_sdk import AsyncTypeSafeClient, Choice, Noul, TypeSafeError

log = logging.getLogger(__name__)

Question = Noul | Choice


class JevError(RuntimeError):
    """The judgment could not be obtained. Callers must not treat this as an answer."""


@dataclass(frozen=True)
class ChoiceResult:
    choice: str
    probabilities: dict[str, float]
    confidence: float

    @property
    def top_probability(self) -> float:
        return self.probabilities.get(self.choice, 0.0)


@dataclass
class JevAnswers:
    key: str  # hash of the request payload; also the cache file name
    model: str
    nouls: dict[str, float] = field(default_factory=dict)
    choices: dict[str, ChoiceResult] = field(default_factory=dict)
    input_tokens: int = 0


class Judge(Protocol):
    """Anything that answers System One questions. The pipeline depends on this, not the SDK."""

    async def ask(
        self, state: Any, questions: Mapping[str, Question], *, purpose: str
    ) -> JevAnswers: ...


def dump_questions(questions: Mapping[str, Question]) -> dict[str, Any]:
    return {k: q.model_dump(mode="json", exclude_none=True) for k, q in questions.items()}


def request_key(model: str, state: Any, questions: Mapping[str, Question]) -> str:
    payload = {"model": model, "state": state, "questions": dump_questions(questions)}
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:24]


def _answers_from_record(key: str, record: dict[str, Any]) -> JevAnswers:
    out = JevAnswers(key=key, model=record["model"], input_tokens=record.get("input_tokens", 0))
    for qid, answer in record["answers"].items():
        if answer["type"] == "noul":
            out.nouls[qid] = float(answer["noul"])
        elif answer["type"] == "choice":
            out.choices[qid] = ChoiceResult(
                choice=answer["choice"],
                probabilities={k: float(v) for k, v in answer["probabilities"].items()},
                confidence=float(answer["confidence"]),
            )
    return out


class JevClient:
    def __init__(
        self,
        *,
        api_key: str | None,
        model: str,
        cache_dir: Path,
        mode: str = "live",
        timeout_s: float = 60.0,
        max_concurrency: int = 4,
    ):
        self.model = model
        self.mode = mode
        self.cache_dir = cache_dir
        # False forces a live call even when a recorded answer exists (latency benchmarks);
        # the first recorded answer is kept, so later replays stay reproducible.
        self.read_cache = True
        self._semaphore = asyncio.Semaphore(max_concurrency)
        self._client: AsyncTypeSafeClient | None = None
        if mode == "live":
            if not api_key:
                raise JevError(
                    "TYPESAFE_API_KEY is not set. Set it in .env, or use JEV_MODE=replay "
                    "to answer only from recorded requests."
                )
            self._client = AsyncTypeSafeClient(api_key=api_key, model=model, timeout=timeout_s)

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()

    def _cache_path(self, key: str) -> Path:
        return self.cache_dir / f"{key}.json"

    async def ask(
        self, state: Any, questions: Mapping[str, Question], *, purpose: str
    ) -> JevAnswers:
        key = request_key(self.model, state, questions)
        path = self._cache_path(key)
        if path.exists() and (self.read_cache or self._client is None):
            record = json.loads(path.read_text(encoding="utf-8"))
            log.debug("jev cache hit %s (%s)", key, purpose)
            return _answers_from_record(key, record)
        if self._client is None:
            raise JevError(f"no recorded answer for request {key} ({purpose}) in replay mode")

        payload = {"model": self.model, "state": state, "questions": dump_questions(questions)}
        log.debug("jev request %s (%s): %s", key, purpose, json.dumps(payload, ensure_ascii=False))
        async with self._semaphore:
            try:
                response = await self._client.system_one(
                    state=state, questions=dict(questions), model=self.model
                )
            except TypeSafeError as error:
                raise JevError(f"TypeSafe request {key} ({purpose}) failed: {error}") from error

        answers: dict[str, Any] = {}
        for qid in questions:
            answer = response.answers.get(qid)
            if answer is None:
                raise JevError(f"TypeSafe response {key} is missing answer {qid!r}")
            answers[qid] = answer.model_dump(mode="json")
        record = {
            "purpose": purpose,
            "request": payload,
            "model": response.model,
            "answers": answers,
            "input_tokens": (response.usage.input_tokens or 0) if response.usage else 0,
        }
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
        log.info("jev %s (%s) model=%s", key, purpose, response.model)
        return _answers_from_record(key, record)
