"""Claude calls used by the eval tooling (drafting, judging), with a disk cache and a cost meter.

Every call is cached by the hash of its full request, so re-running a dataset build or a
grading pass costs nothing for work already done, and any judgment can be audited later.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import TypeVar

import anthropic
from pydantic import BaseModel

log = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

# USD per million tokens (Claude Opus 5.5 first-party list price; thinking bills as output).
PRICES = {
    "claude-opus-5-5": (4.0, 20.0),
    "claude-sonnet-5-5": (2.0, 10.0),
    "claude-haiku-5-5": (0.10, 0.50),
}


class ClaudeCallError(RuntimeError):
    pass


@dataclass
class CostMeter:
    calls: int = 0
    cached: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    usd: float = 0.0
    by_purpose: dict[str, float] = field(default_factory=dict)

    def add(self, model: str, purpose: str, input_tokens: int, output_tokens: int) -> None:
        price_in, price_out = PRICES.get(model, PRICES["claude-opus-5-5"])
        usd = input_tokens / 1e6 * price_in + output_tokens / 1e6 * price_out
        self.calls += 1
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        self.usd += usd
        self.by_purpose[purpose] = self.by_purpose.get(purpose, 0.0) + usd

    def line(self) -> str:
        return (
            f"Claude: {self.calls} calls (+{self.cached} cached), "
            f"{self.input_tokens:,} in / {self.output_tokens:,} out tokens, ${self.usd:.2f}"
        )


class ClaudeJSON:
    def __init__(self, *, api_key: str | None, model: str, cache_dir: Path, concurrency: int = 6):
        if not api_key:
            raise ClaudeCallError("ANTHROPIC_API_KEY is not set")
        self.client = anthropic.AsyncAnthropic(api_key=api_key, max_retries=4)
        self.model = model
        self.cache_dir = cache_dir
        self.meter = CostMeter()
        self._sem = asyncio.Semaphore(concurrency)

    async def aclose(self) -> None:
        await self.client.close()

    async def ask(
        self,
        *,
        purpose: str,
        system: str,
        prompt: str,
        schema: type[T],
        effort: str = "medium",
        max_tokens: int = 16000,
    ) -> T:
        request = {
            "model": self.model,
            "system": system,
            "prompt": prompt,
            "effort": effort,
            "schema": schema.model_json_schema(),
        }
        key = hashlib.sha256(
            json.dumps(request, ensure_ascii=False, sort_keys=True).encode()
        ).hexdigest()[:24]
        path = self.cache_dir / f"{key}.json"
        if path.exists():
            self.meter.cached += 1
            return schema.model_validate(json.loads(path.read_text(encoding="utf-8"))["output"])

        async with self._sem:
            try:
                response = await self.client.beta.messages.parse(
                    model=self.model,
                    max_tokens=max_tokens,
                    betas=["server-side-fallback-2026-07-01"],
                    fallbacks="default",
                    output_config={"effort": effort},
                    output_format=schema,
                    system=system,
                    messages=[{"role": "user", "content": prompt}],
                )
            except anthropic.APIStatusError as error:
                raise ClaudeCallError(
                    f"{purpose}: API error {error.status_code}: {error.message}"
                ) from error
            except anthropic.APIConnectionError as error:
                raise ClaudeCallError(f"{purpose}: connection error: {error}") from error
        self.meter.add(
            response.model,
            purpose.split(":")[0],
            response.usage.input_tokens,
            response.usage.output_tokens,
        )
        if response.stop_reason == "refusal":
            raise ClaudeCallError(f"{purpose}: model declined")
        if response.stop_reason == "max_tokens" or response.parsed_output is None:
            raise ClaudeCallError(f"{purpose}: no parsable output (stop={response.stop_reason})")
        output = response.parsed_output
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "purpose": purpose,
                    "request": request,
                    "model": response.model,
                    "output": output.model_dump(mode="json"),
                },
                ensure_ascii=False,
                indent=1,
            ),
            encoding="utf-8",
        )
        return output
