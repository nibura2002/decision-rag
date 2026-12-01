"""The truth tables, row by row. No model involved: these are the legal rules in code."""

from __future__ import annotations

import pytest

from decision_rag.decisions import breach, third_party
from decision_rag.decisions.base import Judgments
from decision_rag.jev.client import ChoiceResult
from decision_rag.models import Outcome
from decision_rag.questions import REL_ENTRUSTMENT, REL_JOINT_USE, REL_SUCCESSION, REL_THIRD_PARTY
from tests.conftest import EXCEPTIONS

Y, N, U = 0.95, 0.05, 0.5


def tp(rel: str = REL_THIRD_PARTY, rel_p: float = 1.0, **nouls: float) -> Judgments:
    base = {
        "tp_hands_over_personal_data": Y,
        "tp_joint_use_announced": N,
        "tp_consent": N,
        "tp_opt_out_filed": N,
        "tp_sensitive_data": N,
        "tp_recipient_abroad": N,
        "tp_exception_1": N,
        "tp_exception_2": N,
    }
    base.update(nouls)
    probs = {o: 0.0 for o in (REL_ENTRUSTMENT, REL_SUCCESSION, REL_JOINT_USE, REL_THIRD_PARTY)}
    probs[rel] = rel_p
    return Judgments(
        nouls=base, choices={"tp_recipient_relationship": ChoiceResult(rel, probs, rel_p)}
    )


@pytest.mark.parametrize(
    ("judgments", "outcome", "rule"),
    [
        (tp(tp_hands_over_personal_data=N), Outcome.NOT_APPLICABLE, "no_transfer"),
        (tp(tp_hands_over_personal_data=U), Outcome.NEEDS_REVIEW, None),
        (tp(), Outcome.NOT_PERMITTED, "no_basis"),
        (tp(tp_consent=Y), Outcome.PERMITTED, "consent"),
        (tp(tp_exception_1=Y), Outcome.PERMITTED, "exception_1"),
        (tp(tp_consent=U), Outcome.NEEDS_REVIEW, None),
        (tp(tp_exception_2=U), Outcome.NEEDS_REVIEW, None),
        (tp(tp_opt_out_filed=Y), Outcome.PERMITTED_WITH_CONDITIONS, "opt_out"),
        (tp(tp_opt_out_filed=Y, tp_sensitive_data=Y), Outcome.NOT_PERMITTED, "opt_out_sensitive"),
        (tp(tp_opt_out_filed=Y, tp_sensitive_data=U), Outcome.NEEDS_REVIEW, None),
        (tp(REL_ENTRUSTMENT), Outcome.PERMITTED_WITH_CONDITIONS, "27-5-1"),
        (tp(REL_SUCCESSION), Outcome.PERMITTED, "27-5-2"),
        (tp(REL_JOINT_USE, tp_joint_use_announced=Y), Outcome.PERMITTED, "27-5-3"),
        (tp(REL_JOINT_USE), Outcome.NOT_PERMITTED, "no_basis"),
        (tp(REL_JOINT_USE, tp_joint_use_announced=U), Outcome.NEEDS_REVIEW, None),
        (tp(rel_p=0.4), Outcome.NEEDS_REVIEW, None),
        (tp(REL_ENTRUSTMENT, tp_recipient_abroad=Y), Outcome.NEEDS_REVIEW, "abroad_no_basis"),
        (
            tp(REL_ENTRUSTMENT, tp_recipient_abroad=Y, tp_consent=Y),
            Outcome.PERMITTED_WITH_CONDITIONS,
            "consent_abroad",
        ),
        (tp(tp_recipient_abroad=Y, tp_exception_1=Y), Outcome.PERMITTED, "exception_1"),
        (tp(tp_recipient_abroad=U), Outcome.NEEDS_REVIEW, None),
    ],
)
def test_third_party_truth_table(judgments: Judgments, outcome: Outcome, rule: str | None) -> None:
    decision = third_party.decide(judgments, EXCEPTIONS)
    assert decision.outcome is outcome
    if rule:
        assert rule in [r.rule for r in decision.reasons]
    if outcome is Outcome.NEEDS_REVIEW:
        assert decision.unresolved, "every review must say what a person has to check"


def test_entrustment_requires_supervision_condition() -> None:
    decision = third_party.decide(tp(REL_ENTRUSTMENT), EXCEPTIONS)
    assert [c.rule for c in decision.conditions] == ["25_supervision"]
    assert "appi:25:1" in decision.provision_ids


def br(candidates_choice: str | None = None, **nouls: float) -> Judgments:
    base = {
        "br_leak_confirmed": Y,
        "br_leak_possible": N,
        "br_sensitive_data": N,
        "br_financial_harm_possible": N,
        "br_malicious_cause": N,
        "br_strongly_encrypted": N,
        "br_headcount_stated": N,
    }
    base.update(nouls)
    choices = {}
    if candidates_choice:
        choices["br_headcount_value"] = ChoiceResult(
            candidates_choice, {candidates_choice: 1.0}, 1.0
        )
    return Judgments(nouls=base, choices=choices)


@pytest.mark.parametrize(
    ("judgments", "text", "outcome", "rule"),
    [
        (br(br_leak_confirmed=N), "", Outcome.NOT_APPLICABLE, "no_incident"),
        (br(br_leak_confirmed=N, br_leak_possible=U), "", Outcome.NEEDS_REVIEW, None),
        (br(), "", Outcome.NOT_REQUIRED, "no_trigger"),
        (br(br_sensitive_data=Y), "", Outcome.REQUIRED, "7-1-1"),
        (br(br_financial_harm_possible=Y), "", Outcome.REQUIRED, "7-1-2"),
        (
            br(br_leak_confirmed=N, br_leak_possible=Y, br_malicious_cause=Y),
            "",
            Outcome.REQUIRED,
            "7-1-3",
        ),
        (br("2300人", br_headcount_stated=Y), "会員2,300人のアドレス", Outcome.REQUIRED, "7-1-4"),
        (br("1000人", br_headcount_stated=Y), "1000人", Outcome.NOT_REQUIRED, "no_trigger"),
        (br(br_sensitive_data=Y, br_strongly_encrypted=Y), "", Outcome.NOT_REQUIRED, "encrypted"),
        (br(br_malicious_cause=U), "", Outcome.NEEDS_REVIEW, None),
        (br(br_headcount_stated=U), "2,300人", Outcome.NEEDS_REVIEW, None),
    ],
)
def test_breach_truth_table(
    judgments: Judgments, text: str, outcome: Outcome, rule: str | None
) -> None:
    decision = breach.decide(judgments, breach.find_number_candidates(text))
    assert decision.outcome is outcome
    if rule:
        assert rule in [r.rule for r in decision.reasons]


def test_breach_required_lists_deadlines_and_notification() -> None:
    decision = breach.decide(br(br_sensitive_data=Y), [])
    assert {c.rule for c in decision.conditions} == {
        "prompt_report",
        "final_report",
        "notify_individuals",
    }


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("顧客約800人分の氏名", [("800人分", 800)]),
        ("会員2,300人と取引先3名", [("2300人", 2300), ("3名", 3)]),
        ("１，２００件", [("1200件", 1200)]),
        ("約1.2万人", [("1.2万人", 12000)]),
        ("人数は不明", []),
    ],
)
def test_number_candidates(text: str, expected: list[tuple[str, int]]) -> None:
    assert [(c.surface, c.value) for c in breach.find_number_candidates(text)] == expected
