"""Must a personal data incident be reported?  APPI Art. 26, Rules Art. 7 and 8.

Truth table (first matching row wins; "?" = between NO and YES):

  incident (confirmed or possible) | any trigger 7(1)-(4) | outcome
  ---------------------------------+----------------------+---------------------------------
  no                               | -                    | not_applicable
  ?                                | -                    | needs_review
  yes                              | yes                  | required (report to PPC + notify)
  yes                              | ? (none yes)         | needs_review
  yes                              | all no               | not_required

Triggers (Rules 7(1)):
  1. sensitive data, unless strongly encrypted (the 高度な暗号化 carve-out sits in item 1 and is
     carried into items 2-4 by "以下この条…において同じ")
  2. data whose misuse could cause financial loss
  3. caused by an act with improper purpose (attack, theft)
  4. more than 1,000 individuals — the count is compared in code, never by the model
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from decision_rag.decisions.base import Decision, Judgments, Tri
from decision_rag.models import Outcome, Reason

P26_1 = "appi:26:1"
P26_2 = "appi:26:2"
R7_1 = "appi_rules:7:1"
R8_1 = "appi_rules:8:1"
R8_2 = "appi_rules:8:2"

ANCHORS = [P26_1, P26_2, R7_1, R8_1, R8_2]
RETRIEVAL_HINT = "漏えい 滅失 毀損 報告 個人情報保護委員会 本人への通知 不正アクセス"

HEADCOUNT_LIMIT = 1000  # Rules 7(1)(iv): 千人を超える

_NUMBER = re.compile(r"(?P<num>\d+(?:\.\d+)?)\s*(?P<man>万)?\s*(?P<unit>人分|名分|件分|人|名|件)")


@dataclass(frozen=True)
class NumberCandidate:
    surface: str  # exactly as written, used as the Choice option name
    value: int


def find_number_candidates(text: str) -> list[NumberCandidate]:
    """Every '<number><人|名|件>' in the scenario, normalised to an int."""
    normalized = unicodedata.normalize("NFKC", text).replace(",", "")
    seen: dict[str, NumberCandidate] = {}
    for m in _NUMBER.finditer(normalized):
        value = float(m["num"]) * (10_000 if m["man"] else 1)
        surface = m.group(0).replace(" ", "")
        seen.setdefault(surface, NumberCandidate(surface, int(value)))
    return list(seen.values())


def headcount(j: Judgments, candidates: list[NumberCandidate]) -> int | None:
    if not candidates or not j.yes("br_headcount_stated"):
        return None
    picked = j.choice("br_headcount_value") if "br_headcount_value" in j.choices else None
    by_surface = {c.surface: c.value for c in candidates}
    return by_surface.get(picked) if picked else None


def decide(j: Judgments, candidates: list[NumberCandidate]) -> Decision:
    reasons: list[Reason] = []
    confirmed, possible = j.tri("br_leak_confirmed"), j.tri("br_leak_possible")
    if Tri.YES in (confirmed, possible):
        kind = "漏えい等が発生" if confirmed is Tri.YES else "漏えい等が発生したおそれ"
        reasons.append(
            Reason(rule="incident", message=f"{kind}があります。", provision_ids=[P26_1])
        )
    elif Tri.UNSURE in (confirmed, possible):
        return Decision(
            Outcome.NEEDS_REVIEW,
            "漏えい等（又はそのおそれ）があるかが判然としません。",
            unresolved=["個人データの漏えい・滅失・毀損、又はそのおそれがあるか"],
        )
    else:
        return Decision(
            Outcome.NOT_APPLICABLE,
            "個人データの漏えい等に当たる事態が見当たりません。",
            reasons=[
                Reason(
                    rule="no_incident",
                    message="漏えい等の事態が認められません。",
                    provision_ids=[P26_1],
                )
            ],
        )

    encrypted = j.tri("br_strongly_encrypted")
    count = headcount(j, candidates)

    triggers: list[Reason] = []
    unsure: list[str] = []
    if encrypted is Tri.YES:
        reasons.append(
            Reason(
                rule="encrypted",
                message="高度な暗号化等の措置が講じられているため、"
                "施行規則第7条の各事態から除かれます。",
                provision_ids=[R7_1],
            )
        )
    else:
        if encrypted is Tri.UNSURE:
            unsure.append("高度な暗号化その他の保護措置が講じられていたか")
        checks = [
            (
                "br_sensitive_data",
                "7-1-1",
                "要配慮個人情報が含まれます（施行規則第7条第1号）。",
                "要配慮個人情報が含まれるか",
            ),
            (
                "br_financial_harm_possible",
                "7-1-2",
                "不正利用により財産的被害が生じるおそれがあります（同第2号）。",
                "財産的被害が生じるおそれのあるデータ（カード番号等）か",
            ),
            (
                "br_malicious_cause",
                "7-1-3",
                "不正の目的をもって行われたおそれがある行為によるものです（同第3号）。",
                "不正アクセス等、不正の目的による行為が原因か",
            ),
        ]
        for qid, rule, message, question in checks:
            match j.tri(qid):
                case Tri.YES:
                    triggers.append(Reason(rule=rule, message=message, provision_ids=[R7_1]))
                case Tri.UNSURE:
                    unsure.append(question)
                case Tri.NO:
                    pass
        if count is not None and count > HEADCOUNT_LIMIT:
            triggers.append(
                Reason(
                    rule="7-1-4",
                    message=f"本人の数が{count:,}人で千人を超えます（同第4号）。",
                    provision_ids=[R7_1],
                )
            )
        elif count is None and candidates and not j.no("br_headcount_stated"):
            unsure.append("影響を受けた本人の数（千人超か）")

    if triggers:
        return Decision(
            Outcome.REQUIRED,
            "個人情報保護委員会への報告と本人への通知が必要です。",
            reasons=[*reasons, *triggers],
            conditions=[
                Reason(
                    rule="prompt_report",
                    message="事態を知った後、速やかに（速報）報告すること（施行規則第8条第1項）。",
                    provision_ids=[R8_1],
                ),
                Reason(
                    rule="final_report",
                    message="知った日から30日以内（不正目的による事態は60日以内）に確報を報告すること"
                    "（施行規則第8条第2項）。",
                    provision_ids=[R8_2],
                ),
                Reason(
                    rule="notify_individuals",
                    message="本人へ事態が生じた旨を通知すること（法第26条第2項）。",
                    provision_ids=[P26_2],
                ),
            ],
            unresolved=unsure,
        )
    if unsure:
        return Decision(
            Outcome.NEEDS_REVIEW,
            "報告対象事態（施行規則第7条）に該当するかが判然としません。",
            reasons=reasons,
            unresolved=unsure,
        )
    return Decision(
        Outcome.NOT_REQUIRED,
        "施行規則第7条の報告対象事態に該当しないため、法定の報告義務はありません（任意の報告・再発防止は推奨）。",
        reasons=[
            *reasons,
            Reason(
                rule="no_trigger",
                message="施行規則第7条各号のいずれにも該当しません。",
                provision_ids=[R7_1],
            ),
        ],
    )
