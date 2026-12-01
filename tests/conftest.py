from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pytest

from decision_rag.index.bm25 import BM25Index
from decision_rag.jev.client import ChoiceResult, JevAnswers, Question
from decision_rag.models import Provision, ProvisionItem


def provision(
    pid: str, caption: str, text: str, items: list[ProvisionItem] | None = None
) -> Provision:
    law_key, article, para = pid.split(":")
    return Provision(
        id=pid,
        law_key=law_key,
        law_id="X",
        law_title="個人情報の保護に関する法律",
        law_abbrev="個人情報保護法",
        revision_id="r",
        enforcement_date=None,
        article_num=article,
        article_title=f"第{article}条",
        caption=caption,
        paragraph_num=int(para),
        label=f"個人情報保護法 第{article}条第{para}項",
        text=text,
        items=items or [],
    )


EXCEPTIONS = [
    ProvisionItem(num="1", title="一", text="法令に基づく場合"),
    ProvisionItem(
        num="2",
        title="二",
        text="人の生命、身体又は財産の保護のために必要がある場合であって、本人の同意を得ることが困難であるとき。",
    ),
]


@pytest.fixture
def corpus() -> list[Provision]:
    return [
        provision(
            "appi:27:1",
            "（第三者提供の制限）",
            "個人情報取扱事業者は、あらかじめ本人の同意を得ないで、個人データを第三者に提供してはならない。",
            EXCEPTIONS,
        ),
        provision("appi:27:2", "（第三者提供の制限）", "オプトアウト 届出 要配慮個人情報"),
        provision("appi:27:5", "（第三者提供の制限）", "委託 事業の承継 共同して利用"),
        provision("appi:28:1", "（外国にある第三者への提供の制限）", "外国にある第三者 同意"),
        provision("appi:28:2", "（外国にある第三者への提供の制限）", "情報の提供"),
        provision("appi:25:1", "（委託先の監督）", "委託先 監督"),
        provision(
            "appi:26:1", "（漏えい等の報告等）", "漏えい、滅失、毀損 個人情報保護委員会に報告"
        ),
        provision("appi:26:2", "（漏えい等の報告等）", "本人に対し通知"),
        provision(
            "appi_rules:7:1",
            "（個人の権利利益を害するおそれが大きいもの）",
            "要配慮 財産的被害 不正の目的 千人",
        ),
        provision("appi_rules:8:1", "（報告）", "速やかに"),
        provision("appi_rules:8:2", "（報告）", "三十日以内"),
        provision("appi_rules:16:1", "（体制の基準）", "基準"),
        provision("appi:61:1", "（行政機関等）", "行政機関の長は、保有個人情報を提供"),
    ]


@pytest.fixture
def index(corpus: list[Provision]) -> BM25Index:
    return BM25Index(corpus)


class FakeJudge:
    """Answers every question from a table; unknown nouls default to `default`."""

    def __init__(
        self,
        nouls: dict[str, float] | None = None,
        choices: dict[str, str] | None = None,
        default: float = 0.05,
        gate: dict[str, float] | None = None,
    ):
        self.nouls = nouls or {}
        self.choices = choices or {}
        self.default = default
        self.gate = gate or {
            "about_same_activity": 0.9,
            "decides_scenario": 0.8,
            "covers_this_kind_of_information": 0.9,
        }
        self.calls: list[tuple[str, Any]] = []

    async def ask(
        self, state: Any, questions: Mapping[str, Question], *, purpose: str
    ) -> JevAnswers:
        self.calls.append((purpose, state))
        out = JevAnswers(key=f"fake-{len(self.calls)}", model="fake-jev")
        for qid, q in questions.items():
            if q.type == "noul":
                source = self.gate if purpose.startswith("gate:") else self.nouls
                out.nouls[qid] = source.get(qid, self.default)
            else:
                options = list(q.criteria)
                pick = self.choices.get(qid, options[0])
                out.choices[qid] = ChoiceResult(
                    pick, {o: (1.0 if o == pick else 0.0) for o in options}, 1.0
                )
        return out
