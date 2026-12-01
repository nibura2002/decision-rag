"""May the business give personal data to another party?  APPI Art. 27 and 28.

Truth table (first matching row wins; "?" = Jev's answer fell between NO and YES):

  hands_over | relationship              | abroad | consent | exception | opt-out & !sensitive | outcome
  -----------+---------------------------+--------+---------+-----------+----------------------+-------------------
  no         | -                         | -      | -       | -         | -                    | not_applicable
  ?          | -                         | -      | -       | -         | -                    | needs_review
  yes        | entrustment/succession/   | no     | -       | -         | -                    | permitted (27-5)
             |  joint use (announced)    |        |         |           |                      |  + conditions
  yes        | ?                         | -      | -       | -         | -                    | needs_review
  yes        | any                       | ?      | -       | -         | -                    | needs_review
  yes        | any                       | yes    | yes     | -         | -                    | permitted_w/cond (28)
  yes        | any                       | yes    | -       | yes       | -                    | permitted (28 + 27-1-n)
  yes        | any                       | yes    | no      | no        | -                    | needs_review (28 体制)
  yes        | third party               | no     | yes     | -         | -                    | permitted (27-1)
  yes        | third party               | no     | -       | yes       | -                    | permitted (27-1-n)
  yes        | third party               | no     | no      | no        | yes                  | permitted_w/cond (27-2)
  yes        | third party               | no     | no      | no        | yes but sensitive    | not_permitted (27-2但書)
  yes        | third party               | no     | ?/no    | ?/no      | ?                    | needs_review
  yes        | third party               | no     | no      | no        | no                   | not_permitted (27-1)

Art. 28 is checked before the 27(5) carve-outs because, for a recipient abroad, outsourcing
and joint use do not lift the consent requirement (28(1) last sentence).
"""

from __future__ import annotations

from decision_rag.decisions.base import Decision, Judgments, Tri
from decision_rag.models import Outcome, ProvisionItem, Reason
from decision_rag.questions import (
    REL_ENTRUSTMENT,
    REL_JOINT_USE,
    REL_SUCCESSION,
    REL_THIRD_PARTY,
)

P27_1 = "appi:27:1"
P27_2 = "appi:27:2"
P27_5 = "appi:27:5"
P28_1 = "appi:28:1"
P28_2 = "appi:28:2"
P25_1 = "appi:25:1"  # supervision of contractors
RULES_16_1 = "appi_rules:16:1"  # equivalent-measures standard for recipients abroad

ANCHORS = [P27_1, P27_2, P27_5, P28_1]
RETRIEVAL_HINT = "個人データ 第三者 提供 本人の同意 委託 共同利用 外国"

_CARVE_OUTS = {
    REL_ENTRUSTMENT: (
        "27-5-1",
        "委託に伴う提供のため、提供先は第三者に該当しません（第27条第5項第1号）。",
    ),
    REL_SUCCESSION: (
        "27-5-2",
        "事業の承継に伴う提供のため、提供先は第三者に該当しません（第27条第5項第2号）。",
    ),
    REL_JOINT_USE: (
        "27-5-3",
        "共同利用として事前に通知・公表されているため、提供先は第三者に該当しません（第27条第5項第3号）。",
    ),
}


def _review(summary: str, unresolved: list[str], reasons: list[Reason]) -> Decision:
    return Decision(Outcome.NEEDS_REVIEW, summary, reasons=reasons, unresolved=unresolved)


def decide(j: Judgments, exceptions: list[ProvisionItem]) -> Decision:
    reasons: list[Reason] = []

    match j.tri("tp_hands_over_personal_data"):
        case Tri.NO:
            return Decision(
                Outcome.NOT_APPLICABLE,
                "個人データを外部に提供する場面ではないため、第三者提供規制の対象外と判断しました。",
                reasons=[
                    Reason(
                        rule="no_transfer",
                        message="個人データの外部提供が認められません。",
                        provision_ids=[P27_1],
                    )
                ],
            )
        case Tri.UNSURE:
            return _review(
                "個人データを外部に提供するかどうかが事実関係から判然としません。",
                ["個人データ（特定の個人を識別できる記録）を外部に渡すのか"],
                reasons,
            )
        case Tri.YES:
            reasons.append(
                Reason(
                    rule="transfer",
                    message="個人データを外部に提供する場面です。",
                    provision_ids=[P27_1],
                )
            )

    relationship = j.choice("tp_recipient_relationship")
    if relationship is None:
        return _review(
            "提供先との関係（委託・事業承継・共同利用・独立した第三者）を特定できません。",
            ["提供先は委託先か、承継先か、共同利用者か、独自目的で利用する第三者か"],
            reasons,
        )

    exception_hits = [e for e in exceptions if j.yes(f"tp_exception_{e.num}")]
    exception_unsure = [e for e in exceptions if j.unsure(f"tp_exception_{e.num}")]
    consent = j.tri("tp_consent")

    # --- recipient abroad: Art. 28 applies and the 27(5) carve-outs do not -----------------
    abroad = j.tri("tp_recipient_abroad")
    if abroad is Tri.UNSURE:
        return _review(
            "提供先が外国にあるかどうかが判然としません（第28条の適用判断に必要）。",
            ["提供先は日本国外にあるか"],
            reasons,
        )
    if abroad is Tri.YES:
        reasons.append(
            Reason(
                rule="abroad",
                message="提供先が外国にあるため第28条が適用され、"
                "委託・共同利用等による第三者該当性の例外（第27条第5項）は使えません。",
                provision_ids=[P28_1],
            )
        )
        if exception_hits:
            return _with_exception(reasons, exception_hits, extra=[P28_1])
        if consent is Tri.YES:
            return Decision(
                Outcome.PERMITTED_WITH_CONDITIONS,
                "外国にある第三者への提供について本人同意があるため提供可能です。ただし同意取得時の情報提供が必要です。",
                reasons=[
                    *reasons,
                    Reason(
                        rule="consent_abroad",
                        message="本人の同意が得られています。",
                        provision_ids=[P28_1],
                    ),
                ],
                conditions=[
                    Reason(
                        rule="28_2_info",
                        message="同意取得時に、移転先国の名称・その国の個人情報保護制度・"
                        "提供先が講ずる措置に関する情報を本人に提供していること（第28条第2項）。",
                        provision_ids=[P28_2],
                    )
                ],
            )
        return _review(
            "外国にある第三者への提供で、本人同意も法定の例外も確認できません。提供先国が同等国（EU・英国）か、"
            "提供先が基準適合体制を整備しているかの確認が必要です。",
            [
                "移転先国が個人情報保護委員会規則で定める同等国か",
                "提供先が施行規則第16条の基準に適合する体制を整備しているか",
                *(["本人の同意の有無"] if consent is Tri.UNSURE else []),
            ],
            [
                *reasons,
                Reason(
                    rule="abroad_no_basis",
                    message="同意・例外が確認できません。",
                    provision_ids=[P28_1, RULES_16_1],
                ),
            ],
        )

    # --- domestic: is the recipient a "third party" at all? (27(5)) ------------------------
    if relationship in _CARVE_OUTS:
        joint_use_ok = relationship != REL_JOINT_USE or j.yes("tp_joint_use_announced")
        if relationship == REL_JOINT_USE and j.unsure("tp_joint_use_announced"):
            return _review(
                "共同利用の要件（事前の通知・公表）を満たすかが判然としません。",
                ["共同利用の旨・項目・範囲・目的・責任者を事前に通知又は公表しているか"],
                reasons,
            )
        if joint_use_ok:
            rule, message = _CARVE_OUTS[relationship]
            conditions = []
            if relationship == REL_ENTRUSTMENT:
                conditions.append(
                    Reason(
                        rule="25_supervision",
                        message="委託先に対する必要かつ適切な監督を行うこと（第25条）。",
                        provision_ids=[P25_1],
                    )
                )
            return Decision(
                Outcome.PERMITTED_WITH_CONDITIONS if conditions else Outcome.PERMITTED,
                "提供先は法律上の「第三者」に該当しないため、本人同意なしで提供できます。",
                reasons=[*reasons, Reason(rule=rule, message=message, provision_ids=[P27_5])],
                conditions=conditions,
            )
        reasons.append(
            Reason(
                rule="joint_use_not_announced",
                message="共同利用の事前通知・公表が確認できないため、第三者提供として判断します。",
                provision_ids=[P27_5],
            )
        )
    elif relationship != REL_THIRD_PARTY:  # pragma: no cover - guarded by the option set
        raise ValueError(relationship)

    # --- third-party provision (27(1), 27(2)) ----------------------------------------------
    if consent is Tri.YES:
        return Decision(
            Outcome.PERMITTED,
            "本人の同意を得ているため第三者提供が可能です。",
            reasons=[
                *reasons,
                Reason(
                    rule="consent",
                    message="あらかじめ本人の同意を得ています（第27条第1項）。",
                    provision_ids=[P27_1],
                ),
            ],
        )
    if exception_hits:
        return _with_exception(reasons, exception_hits)

    opt_out = j.tri("tp_opt_out_filed")
    if opt_out is Tri.YES:
        sensitive = j.tri("tp_sensitive_data")
        if sensitive is Tri.YES:
            return Decision(
                Outcome.NOT_PERMITTED,
                "要配慮個人情報はオプトアウトによる第三者提供ができません。本人の同意が必要です。",
                reasons=[
                    *reasons,
                    Reason(
                        rule="opt_out_sensitive",
                        message="オプトアウト届出があっても、"
                        "要配慮個人情報は対象外です（第27条第2項ただし書）。",
                        provision_ids=[P27_2],
                    ),
                ],
            )
        if sensitive is Tri.UNSURE:
            return _review(
                "オプトアウトによる提供ですが、要配慮個人情報を含むかが判然としません。",
                ["提供データに要配慮個人情報（病歴・犯罪歴等）が含まれるか"],
                reasons,
            )
        return Decision(
            Outcome.PERMITTED_WITH_CONDITIONS,
            "オプトアウト手続（届出済み）により本人同意なしで提供できます。",
            reasons=[
                *reasons,
                Reason(
                    rule="opt_out",
                    message="オプトアウトの届出がされています（第27条第2項）。",
                    provision_ids=[P27_2],
                ),
            ],
            conditions=[
                Reason(
                    rule="opt_out_notice",
                    message="第27条第2項各号の事項を本人に通知又は容易に知り得る状態に置き、"
                    "本人の求めに応じて提供を停止すること。",
                    provision_ids=[P27_2],
                )
            ],
        )

    unsettled = []
    if consent is Tri.UNSURE:
        unsettled.append("本人の同意を得ているか")
    unsettled += [
        f"第27条第1項第{e.title}号の例外（{e.text[:30]}…）に該当するか" for e in exception_unsure
    ]
    if opt_out is Tri.UNSURE:
        unsettled.append("オプトアウトの届出をしているか")
    if unsettled:
        return _review(
            "本人同意・法定の例外・オプトアウトのいずれかが判然としません。", unsettled, reasons
        )

    return Decision(
        Outcome.NOT_PERMITTED,
        "本人の同意がなく、法定の例外やオプトアウトにも該当しないため、第三者提供はできません。",
        reasons=[
            *reasons,
            Reason(
                rule="no_basis",
                message="あらかじめ本人の同意を得ないで個人データを第三者に提供することは"
                "禁止されています（第27条第1項）。",
                provision_ids=[P27_1],
            ),
        ],
    )


def _with_exception(
    reasons: list[Reason], hits: list[ProvisionItem], extra: list[str] | None = None
) -> Decision:
    labels = "、".join(f"第{e.title}号" for e in hits)
    return Decision(
        Outcome.PERMITTED,
        f"第27条第1項の法定の例外（{labels}）に該当するため、本人同意なしで提供できます。",
        reasons=[
            *reasons,
            *(
                Reason(
                    rule=f"exception_{e.num}",
                    message=f"第27条第1項第{e.title}号：{e.text}",
                    provision_ids=[P27_1, *(extra or [])],
                )
                for e in hits
            ),
        ],
    )
