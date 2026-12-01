"""Vector search (OpenAI embeddings) and hybrid search (BM25 + vector, Reciprocal Rank Fusion).

Baselines for DecisionRAG. Passage embeddings are computed once and stored under
`data/embeddings/`; query embeddings are cached the same way, so re-running an eval costs
nothing.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from decision_rag.index.bm25 import BM25Index
from decision_rag.models import Provision

EMBED_BATCH = 64  # inputs per request; well under the API's per-request token limit
RRF_K = 60  # the usual RRF constant; not tuned


def passage_text(p: Provision) -> str:
    """What gets embedded: the passage's label and caption give it context, as BM25 sees."""
    return f"{p.label} {p.caption}\n{p.text}"


class EmbeddingError(RuntimeError):
    pass


class OpenAIEmbedder:
    def __init__(self, *, api_key: str | None, model: str, cache_dir: Path):
        if not api_key:
            raise EmbeddingError("OPENAI_API_KEY is not set; vector search is unavailable")
        import openai

        self._client = openai.AsyncOpenAI(api_key=api_key, max_retries=4)
        self.model = model
        self.cache_dir = cache_dir
        self.read_cache = True  # False: always call the API (latency benchmarks)
        self.tokens_used = 0  # billed tokens across live calls

    async def aclose(self) -> None:
        await self._client.close()

    async def embed(self, texts: Sequence[str]) -> np.ndarray:
        """Embeddings for `texts`, L2-normalised, from the cache where possible."""
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        keys = [hashlib.sha256(f"{self.model}\n{t}".encode()).hexdigest()[:24] for t in texts]
        missing = [
            i
            for i, k in enumerate(keys)
            if not self.read_cache or not (self.cache_dir / f"{k}.npy").exists()
        ]
        fresh: dict[int, np.ndarray] = {}
        for start in range(0, len(missing), EMBED_BATCH):
            batch = missing[start : start + EMBED_BATCH]
            response = await self._client.embeddings.create(
                model=self.model, input=[texts[i] for i in batch]
            )
            self.tokens_used += response.usage.total_tokens
            for i, item in zip(batch, response.data, strict=True):
                fresh[i] = np.asarray(item.embedding, np.float32)
                if not (self.cache_dir / f"{keys[i]}.npy").exists():
                    np.save(self.cache_dir / f"{keys[i]}.npy", fresh[i])
        vectors = np.stack(
            [
                fresh[i] if i in fresh else np.load(self.cache_dir / f"{k}.npy")
                for i, k in enumerate(keys)
            ]
        )
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


class DenseIndex:
    def __init__(self, provisions: Sequence[Provision], vectors: np.ndarray):
        self.provisions = list(provisions)
        self.vectors = vectors

    @classmethod
    async def build(cls, provisions: Sequence[Provision], embedder: OpenAIEmbedder) -> DenseIndex:
        return cls(provisions, await embedder.embed([passage_text(p) for p in provisions]))

    def search(self, query_vector: np.ndarray, k: int) -> list[tuple[Provision, float]]:
        scores = self.vectors @ query_vector
        order = np.argsort(-scores, kind="stable")[:k]
        return [(self.provisions[i], float(scores[i])) for i in order]


def rrf(rankings: Sequence[Sequence[str]], k: int, rrf_k: int = RRF_K) -> list[str]:
    """Reciprocal Rank Fusion: score = sum over rankings of 1 / (rrf_k + rank)."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, pid in enumerate(ranking, start=1):
            scores[pid] = scores.get(pid, 0.0) + 1.0 / (rrf_k + rank)
    return [pid for pid, _ in sorted(scores.items(), key=lambda x: (-x[1], x[0]))][:k]


class Baselines:
    """BM25, vector and hybrid rankings for a batch of questions."""

    FUSION_DEPTH = 100  # each list contributes its top 100 to the fusion

    def __init__(self, bm25: BM25Index, dense: DenseIndex, embedder: OpenAIEmbedder):
        self.bm25, self.dense, self.embedder = bm25, dense, embedder

    async def rank(self, questions: Sequence[str], k: int = 10) -> list[dict[str, list[str]]]:
        query_vectors = await self.embedder.embed(list(questions))
        out = []
        for question, qv in zip(questions, query_vectors, strict=True):
            lexical = [h.provision.id for h in self.bm25.search(question, self.FUSION_DEPTH)]
            vector = [p.id for p, _ in self.dense.search(qv, self.FUSION_DEPTH)]
            out.append(
                {
                    "BM25": lexical[:k],
                    "Vector": vector[:k],
                    "Hybrid": rrf([lexical, vector], k),
                }
            )
        return out
