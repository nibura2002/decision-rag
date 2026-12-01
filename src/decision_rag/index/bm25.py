"""Lexical retrieval over provisions: Okapi BM25 on character bigrams.

Character bigrams need no Japanese morphological analyser and work well on statute text,
where the decisive terms (第三者, 同意, 漏えい) are short compounds. Swap in a dense or hybrid
retriever behind the same `search` signature if recall becomes the bottleneck.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from decision_rag.models import Provision

_STRIP = re.compile(r"[\s、。，．・「」『』（）()【】\[\]〔〕:：;；!！?？\"'“”‘’\-ー―－]+")


def tokenize(text: str) -> list[str]:
    normalized = unicodedata.normalize("NFKC", text).lower()
    tokens: list[str] = []
    for segment in _STRIP.split(normalized):
        if len(segment) == 1:
            tokens.append(segment)
        tokens.extend(segment[i : i + 2] for i in range(len(segment) - 1))
    return tokens


@dataclass(frozen=True)
class Hit:
    provision: Provision
    score: float


class BM25Index:
    def __init__(self, provisions: Sequence[Provision], *, k1: float = 1.5, b: float = 0.75):
        self.provisions = list(provisions)
        self.by_id = {p.id: p for p in self.provisions}
        self.k1, self.b = k1, b
        self._tf = [Counter(tokenize(self._doc_text(p))) for p in self.provisions]
        self._len = [sum(tf.values()) for tf in self._tf]
        self._avg_len = sum(self._len) / max(len(self._len), 1)
        df: Counter[str] = Counter()
        for tf in self._tf:
            df.update(tf.keys())
        n = len(self.provisions)
        self._idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    @staticmethod
    def _doc_text(p: Provision) -> str:
        return f"{p.caption} {p.text}"

    def search(self, query: str, k: int) -> list[Hit]:
        terms = Counter(tokenize(query))
        scored: list[tuple[float, int]] = []
        for i, tf in enumerate(self._tf):
            score = 0.0
            norm = self.k1 * (1 - self.b + self.b * self._len[i] / self._avg_len)
            for term, qtf in terms.items():
                f = tf.get(term)
                if f:
                    score += qtf * self._idf[term] * f * (self.k1 + 1) / (f + norm)
            if score > 0:
                scored.append((score, i))
        # Ties broken by corpus order so results are deterministic.
        scored.sort(key=lambda pair: (-pair[0], pair[1]))
        return [Hit(self.provisions[i], round(s, 4)) for s, i in scored[:k]]
