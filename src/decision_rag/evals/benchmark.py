"""Latency and cost per query for DecisionRAG and the BM25 / vector / hybrid baselines.

Every call is made live (caches bypassed) and questions run one at a time, so the numbers
are single-query latency as a user would see it, not throughput. Costs come from the
billed token counts the APIs return, priced with the list prices below.
"""

from __future__ import annotations

import statistics
import time
from dataclasses import dataclass, field

from decision_rag.index.dense import Baselines, DenseIndex, passage_text, rrf
from decision_rag.models import Provision
from decision_rag.navigation.navigator import DecisionNavigator

# USD per million input tokens (list prices; check the providers' pricing pages).
JEV_PRICE = 0.042  # jev-1.14.0, input only; output is free
EMBED_PRICE = 0.13  # OpenAI text-embedding-3-large


@dataclass
class Samples:
    seconds: list[float] = field(default_factory=list)
    usd: list[float] = field(default_factory=list)
    calls: list[int] = field(default_factory=list)

    def summary(self) -> dict:
        s = sorted(self.seconds)
        return {
            "n": len(s),
            "p50_s": round(statistics.median(s), 3),
            "p90_s": round(s[min(len(s) - 1, int(len(s) * 0.9))], 3),
            "mean_s": round(statistics.fmean(s), 3),
            "usd_per_query": round(statistics.fmean(self.usd), 6),
            "usd_per_1000_queries": round(statistics.fmean(self.usd) * 1000, 3),
            "api_calls_per_query": round(statistics.fmean(self.calls), 1),
        }


async def run(questions: list[str], navigator: DecisionNavigator, baselines: Baselines) -> dict:
    navigator.judge.read_cache = False
    embedder = baselines.embedder
    embedder.read_cache = False
    systems = {name: Samples() for name in ("DecisionRAG", "Hybrid", "Vector", "BM25")}

    for q in questions:
        started = time.perf_counter()
        result = await navigator.navigate(q)
        systems["DecisionRAG"].seconds.append(time.perf_counter() - started)
        systems["DecisionRAG"].usd.append(result.jev_input_tokens / 1e6 * JEV_PRICE)
        systems["DecisionRAG"].calls.append(len(result.jev_requests))

        started = time.perf_counter()
        baselines.bm25.search(q, 10)
        systems["BM25"].seconds.append(time.perf_counter() - started)
        systems["BM25"].usd.append(0.0)
        systems["BM25"].calls.append(0)

        before = embedder.tokens_used
        started = time.perf_counter()
        qv = (await embedder.embed([q]))[0]
        baselines.dense.search(qv, 10)
        systems["Vector"].seconds.append(time.perf_counter() - started)
        tokens = embedder.tokens_used - before
        systems["Vector"].usd.append(tokens / 1e6 * EMBED_PRICE)
        systems["Vector"].calls.append(1)

        started = time.perf_counter()
        qv = (await embedder.embed([q]))[0]
        depth = Baselines.FUSION_DEPTH
        rrf(
            [
                [h.provision.id for h in baselines.bm25.search(q, depth)],
                [p.id for p, _ in baselines.dense.search(qv, depth)],
            ],
            10,
        )
        systems["Hybrid"].seconds.append(time.perf_counter() - started)
        systems["Hybrid"].usd.append(tokens / 1e6 * EMBED_PRICE)
        systems["Hybrid"].calls.append(1)

    return {name: s.summary() for name, s in systems.items()}


async def index_build(corpus: list[Provision], baselines: Baselines) -> dict:
    """One-off cost of preparing each system's index over the whole corpus."""
    from decision_rag.index.bm25 import BM25Index

    started = time.perf_counter()
    BM25Index(corpus)
    bm25_s = time.perf_counter() - started

    embedder = baselines.embedder
    embedder.read_cache = False
    before = embedder.tokens_used
    started = time.perf_counter()
    await DenseIndex.build(corpus, embedder)
    embed_s = time.perf_counter() - started
    tokens = embedder.tokens_used - before
    return {
        "BM25": {"seconds": round(bm25_s, 2), "usd": 0.0},
        "Vector": {
            "seconds": round(embed_s, 1),
            "usd": round(tokens / 1e6 * EMBED_PRICE, 4),
            "tokens": tokens,
        },
        "passages": len(corpus),
        "chars": sum(len(passage_text(p)) for p in corpus),
    }
