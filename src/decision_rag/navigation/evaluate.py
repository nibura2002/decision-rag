"""Retrieval metrics for DecisionRAG vs. a BM25 baseline on the labelled retrieval set.

Answerable cases (single / multi gold):
  Hit@1        the top passage is a gold passage
  Recall@5     share of gold passages in the top 5 (for single gold: found or not)
  AllGold@10   every gold passage is in the top 10 (meaningful for multi gold)
  MRR@10       1 / rank of the first gold passage
  nDCG@10      binary gains, ideal = all gold first
Unanswerable cases (no gold):
  abstention   DecisionRAG's companion Noul says no passage answers (<= NO)
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass

from decision_rag.questions import NO


@dataclass
class CaseScore:
    hit_at_1: float
    recall_at_5: float
    all_gold_at_10: float
    reciprocal_rank: float
    ndcg_at_10: float


def score_ranking(ranked: Sequence[str], gold: Sequence[str]) -> CaseScore:
    gold_set = set(gold)
    top10 = list(ranked[:10])
    rank = next((i for i, pid in enumerate(top10, start=1) if pid in gold_set), None)
    dcg = sum(1 / math.log2(i + 1) for i, pid in enumerate(top10, start=1) if pid in gold_set)
    idcg = sum(1 / math.log2(i + 1) for i in range(1, min(len(gold_set), 10) + 1))
    return CaseScore(
        hit_at_1=float(bool(top10) and top10[0] in gold_set),
        recall_at_5=len(gold_set & set(ranked[:5])) / len(gold_set),
        all_gold_at_10=float(gold_set <= set(top10)),
        reciprocal_rank=1.0 / rank if rank else 0.0,
        ndcg_at_10=dcg / idcg if idcg else 0.0,
    )


def mean_scores(scores: list[CaseScore]) -> dict[str, float]:
    if not scores:
        return {}
    keys = asdict(scores[0])
    return {k: sum(getattr(s, k) for s in scores) / len(scores) for k in keys}


def wilson(successes: float, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson interval for a proportion, so small-n differences are not over-read."""
    if n == 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def abstained(answerable: float | None) -> bool:
    """DecisionRAG says 'nothing here answers this' when the companion Noul is a clear no."""
    return answerable is not None and answerable <= NO
