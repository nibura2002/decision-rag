"""LLM-based retrieval baselines: listwise reranking of vector candidates, and long context.

Both read the question together with the documents at query time, like DecisionRAG, but
with a general-purpose LLM (Claude) instead of a decision model:

- LLM rerank:   vector search top-30 -> Claude orders the passages that answer the question
- Long context: the whole corpus (~720k tokens) sits in a cached system prompt; Claude
                lists the passages that answer the question

Each call is recorded on disk with its latency and token usage (keyed by the request), so
evaluation reruns are free and the reported time and cost are those of the live call.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
from collections.abc import Sequence
from pathlib import Path

import anthropic
from pydantic import BaseModel, Field

from decision_rag.models import Provision

# USD per million tokens, Claude Opus 5.5 (cache writes: 5-minute TTL, 1.25x input).
PRICE_IN, PRICE_OUT, PRICE_CACHE_WRITE, PRICE_CACHE_READ = 4.0, 20.0, 5.0, 0.20
RERANK_CANDIDATES = 30

RERANK_SYSTEM = """\
あなたは検索結果の並べ替えを行います。質問と、検索で得られた文書の抜粋（P01, P02, …）が与えられます。
質問に答えるのに必要な情報を含む抜粋を、役立つ順に最大10件まで passage_ids に並べてください。
どの抜粋も質問に答えていない場合は answerable を false にしてください。抜粋に書かれていることだけで判断してください。
"""

LONG_CONTEXT_SYSTEM = """\
あなたは文書検索を行います。以下の <corpus> に、日本の個人情報保護関連の法令・ガイドライン・Q&A がパッセージ単位で収録されています（各パッセージの id 属性が識別子です）。
質問が与えられたら、質問に答えるのに必要な情報を含むパッセージの id を、役立つ順に最大10件まで passage_ids に並べてください。
id は <corpus> に実在するものをそのまま書いてください。どのパッセージも質問に答えていない場合は answerable を false にしてください。
"""


class Ranked(BaseModel):
    passage_ids: list[str] = Field(max_length=10)
    answerable: bool


class LLMRanking(BaseModel):
    ids: list[str]  # top-10, valid passage ids only
    answerable: bool
    invalid_ids: int  # ids the model wrote that are not in the corpus / candidate list
    seconds: float
    usd: float
    input_tokens: int
    cache_read_tokens: int
    cache_write_tokens: int
    output_tokens: int


def _usd(u) -> float:
    return (
        (u.input_tokens or 0) / 1e6 * PRICE_IN
        + (getattr(u, "cache_creation_input_tokens", 0) or 0) / 1e6 * PRICE_CACHE_WRITE
        + (getattr(u, "cache_read_input_tokens", 0) or 0) / 1e6 * PRICE_CACHE_READ
        + (u.output_tokens or 0) / 1e6 * PRICE_OUT
    )


class _Recorded:
    def __init__(self, *, api_key: str | None, model: str, record_dir: Path, concurrency: int):
        if not api_key:
            raise RuntimeError("ANTHROPIC_API_KEY is not set")
        self.client = anthropic.AsyncAnthropic(api_key=api_key, max_retries=6)
        self.model = model
        self.record_dir = record_dir
        self._sem = asyncio.Semaphore(concurrency)

    async def aclose(self) -> None:
        await self.client.close()

    async def _call(self, key_parts: dict, system, user: str) -> tuple[Ranked, LLMRanking]:
        key = hashlib.sha256(
            json.dumps(key_parts, ensure_ascii=False, sort_keys=True).encode()
        ).hexdigest()[:24]
        path = self.record_dir / f"{key}.json"
        if path.exists():
            record = json.loads(path.read_text(encoding="utf-8"))
            return Ranked.model_validate(record["output"]), LLMRanking.model_validate(
                record["ranking"]
            )
        async with self._sem:
            started = time.perf_counter()
            response = await self.client.beta.messages.parse(
                model=self.model,
                max_tokens=16000,
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
                output_config={"effort": "low"},
                output_format=Ranked,
                system=system,
                messages=[{"role": "user", "content": user}],
            )
            seconds = time.perf_counter() - started
        if response.stop_reason == "refusal" or response.parsed_output is None:
            raise RuntimeError(f"no ranking (stop_reason={response.stop_reason})")
        u = response.usage
        ranking = LLMRanking(
            ids=[],
            answerable=response.parsed_output.answerable,
            invalid_ids=0,
            seconds=round(seconds, 3),
            usd=_usd(u),
            input_tokens=u.input_tokens or 0,
            cache_read_tokens=getattr(u, "cache_read_input_tokens", 0) or 0,
            cache_write_tokens=getattr(u, "cache_creation_input_tokens", 0) or 0,
            output_tokens=u.output_tokens or 0,
        )
        return response.parsed_output, ranking

    def _save(self, key_parts: dict, output: Ranked, ranking: LLMRanking) -> None:
        key = hashlib.sha256(
            json.dumps(key_parts, ensure_ascii=False, sort_keys=True).encode()
        ).hexdigest()[:24]
        path = self.record_dir / f"{key}.json"
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                json.dumps(
                    {
                        "key": key_parts,
                        "output": output.model_dump(),
                        "ranking": ranking.model_dump(),
                    },
                    ensure_ascii=False,
                    indent=1,
                ),
                encoding="utf-8",
            )


class ClaudeReranker(_Recorded):
    """Listwise rerank of vector-search candidates."""

    async def rank(
        self,
        question: str,
        candidates: Sequence[Provision],
        embed_seconds: float = 0.0,
        embed_usd: float = 0.0,
    ) -> LLMRanking:
        names = {f"P{i:02d}": p for i, p in enumerate(candidates, start=1)}
        blocks = "\n\n".join(f'<{n} label="{p.label}">\n{p.text}\n</{n}>' for n, p in names.items())
        key = {
            "system": "rerank",
            "model": self.model,
            "q": question,
            "candidates": [p.id for p in candidates],
        }
        output, ranking = await self._call(
            key, RERANK_SYSTEM, f"<質問>\n{question}\n</質問>\n\n{blocks}"
        )
        if not ranking.ids:  # fresh call: map names to ids, add the retrieval step's cost
            picked = [names[n].id for n in output.passage_ids if n in names]
            rest = [p.id for p in candidates if p.id not in picked]
            ranking.ids = list(dict.fromkeys(picked + rest))[:10]
            ranking.invalid_ids = sum(n not in names for n in output.passage_ids)
            ranking.seconds = round(ranking.seconds + embed_seconds, 3)
            ranking.usd += embed_usd
            self._save(key, output, ranking)
        return ranking


class LongContextRetriever(_Recorded):
    """The whole corpus in a cached system prompt; Claude names the answering passages."""

    def __init__(self, corpus: Sequence[Provision], **kwargs):
        super().__init__(**kwargs)
        self.valid = {p.id for p in corpus}
        corpus_text = "\n".join(f'<p id="{p.id}">{p.label}\n{p.text}</p>' for p in corpus)
        self.system = [
            {
                "type": "text",
                "text": f"{LONG_CONTEXT_SYSTEM}\n<corpus>\n{corpus_text}\n</corpus>",
                "cache_control": {"type": "ephemeral"},
            }
        ]
        self.corpus_hash = hashlib.sha256(corpus_text.encode()).hexdigest()[:16]

    async def rank(self, question: str) -> LLMRanking:
        key = {
            "system": "long_context",
            "model": self.model,
            "q": question,
            "corpus": self.corpus_hash,
        }
        output, ranking = await self._call(key, self.system, f"<質問>\n{question}\n</質問>")
        if not ranking.ids:
            ranking.ids = list(dict.fromkeys(i for i in output.passage_ids if i in self.valid))[:10]
            ranking.invalid_ids = sum(i not in self.valid for i in output.passage_ids)
            self._save(key, output, ranking)
        return ranking
