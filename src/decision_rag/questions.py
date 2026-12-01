"""Every question, option, criterion and threshold sent to Jev lives in this module.

Design rules (from the TypeSafe skill):
- Jev makes *judgments about facts*; the legal decision is a truth table in `decisions/`.
- One judgment per question; a Noul per statement that can be true independently.
- The state is the scenario (and, for passage gating, one provision). Nothing else.
- Question ids are not sent to the model; option names are, so they describe the content.

Wording is English (the documented language for Jev); the state is Japanese source text.
Verify this mix with `decision-rag eval` against the live API before relying on it.
"""

from __future__ import annotations

from typesafe_sdk import Choice, Noul, NoulCriteria

from decision_rag.models import ProvisionItem

# ---------------------------------------------------------------------------- thresholds
# A Noul above YES reads as yes, below NO as no, and the band between is "unsettled",
# which every truth table handles explicitly (usually: send to a human reviewer).
YES = 0.70
NO = 0.30
# A Choice whose top option carries less probability than this is treated as unsettled.
CHOICE_MIN = 0.60

# Passage gating (retrieval -> citations). Starting points; tune with `eval`, not by case.
GATE = {
    "about_min": 0.50,  # the provision is about the same activity as the scenario
    "decides_min": 0.60,  # the provision states a rule that decides the scenario
    "same_info_min": 0.50,  # the provision regulates the kind of information involved
}

# ------------------------------------------------------------------- topic routing
TOPIC_THIRD_PARTY = "sharing_personal_data_with_another_party"
TOPIC_BREACH = "reporting_a_personal_data_leak"

# Choice + one companion Noul per topic. The Choice always picks a topic; code proceeds only
# when the companion Noul for the picked topic is a yes, otherwise the answer is
# "unsupported". Both ask about the situation described, not about what the writer asks:
# many scenarios state the facts of an incident without any question sentence, and a
# literal "is the writer asking ..." reads those as out of scope.
ROUTING_QUESTIONS: dict[str, Noul | Choice] = {
    "topic": Choice(
        instructions="Which situation does `scenario` describe?",
        criteria={
            TOPIC_THIRD_PARTY: "A business giving, selling, sending or disclosing information "
            "to another company, person or organization.",
            TOPIC_BREACH: "Information held by a business that leaked, was lost or damaged, "
            "or may have reached people who should not have it.",
        },
    ),
    f"covers_{TOPIC_THIRD_PARTY}": Noul(
        instructions="Does `scenario` describe a business giving information to another "
        "company, person or organization?",
    ),
    f"covers_{TOPIC_BREACH}": Noul(
        instructions="Does `scenario` describe information held by a business that leaked, "
        "was lost, was damaged, or may have reached people who should not have it?",
    ),
}

# --------------------------------------------------------------------- passage gating
# State: {"scenario": ..., "provision": {"citation", "caption", "text"}}
PASSAGE_QUESTIONS: dict[str, Noul | Choice] = {
    "about_same_activity": Noul(
        instructions="Is `provision` about the same kind of activity that `scenario` describes?",
    ),
    "decides_scenario": Noul(
        instructions="Does `provision` state a rule, condition or exception that determines "
        "what the business in `scenario` may or must do?",
        criteria=NoulCriteria(
            true="Applying `provision` to the facts in `scenario` changes whether the "
            "business is allowed to act, or what it is obliged to do.",
            false="`provision` covers a different actor (for example government bodies), "
            "a different activity, or only defines procedure or record-keeping details.",
        ),
    ),
    "covers_this_kind_of_information": Noul(
        instructions="Does `provision` apply to the kind of information handled in `scenario`?",
        criteria=NoulCriteria(
            true="`provision` regulates personal data or personal information held by a "
            "business (個人データ, 個人情報), which is what `scenario` involves.",
            false="`provision` regulates a different category: information that identifies "
            "no one by itself, such as cookies or browsing history (個人関連情報), "
            "pseudonymized or anonymized information, or information held by government "
            "bodies (保有個人情報).",
        ),
    ),
}

# -------------------------------------------------- third-party provision (APPI 27, 28)
REL_ENTRUSTMENT = "contractor_processing_data_on_the_business_behalf"
REL_SUCCESSION = "successor_in_a_merger_or_business_transfer"
REL_JOINT_USE = "partner_using_the_data_jointly_with_the_business"
REL_THIRD_PARTY = "independent_recipient_using_data_for_its_own_purposes"

THIRD_PARTY_QUESTIONS: dict[str, Noul | Choice] = {
    "tp_hands_over_personal_data": Noul(
        instructions="Will the business in `scenario` give records about identifiable "
        "individuals to a person or organization outside the business?",
        criteria=NoulCriteria(
            true="Records that identify people (names, contact details, purchase or "
            "medical histories, IDs) are sent, handed over or made viewable to another "
            "company, person or organization.",
            false="The data stays inside the business, or only aggregate statistics that "
            "identify no individual are shared.",
        ),
    ),
    "tp_recipient_relationship": Choice(
        instructions="What role does the recipient of the data in `scenario` play?",
        criteria={
            REL_ENTRUSTMENT: "Processes the data only to perform work the business has "
            "outsourced to it, such as delivery, payroll, cloud hosting or a call center.",
            REL_SUCCESSION: "Receives the data because it is taking over the business "
            "through a merger, company split or business transfer.",
            REL_JOINT_USE: "Uses the data together with the business for a shared purpose, "
            "such as a group company running a common loyalty program.",
            REL_THIRD_PARTY: "Uses the data for its own business, such as an advertiser, "
            "data buyer, or partner doing its own marketing.",
        },
    ),
    "tp_joint_use_announced": Noul(
        instructions="Does `scenario` say the individuals were told in advance, or a public "
        "notice said in advance, that their data would be used jointly with the recipient?",
    ),
    "tp_consent": Noul(
        instructions="Did the individuals agree in advance to their data being given to the "
        "recipient in `scenario`?",
        criteria=NoulCriteria(
            true="`scenario` says the individuals consented, opted in, or agreed to this "
            "sharing before it happens.",
            false="`scenario` says consent was not obtained, or the individuals only agreed "
            "to the business's own use of their data, or consent is not mentioned.",
        ),
    ),
    "tp_opt_out_filed": Noul(
        instructions="Does `scenario` say the business filed an opt-out notification "
        "(オプトアウト届出) with the Personal Information Protection Commission for this "
        "sharing?",
    ),
    "tp_sensitive_data": Noul(
        instructions="Does the data given to the recipient in `scenario` include "
        "sensitive information about individuals?",
        criteria=NoulCriteria(
            true="It includes medical history or health check results, criminal record, "
            "race, creed, social status, disability, or having been a crime victim "
            "(要配慮個人情報).",
            false="It contains only ordinary data such as names, contact details, purchase "
            "history or browsing behaviour.",
        ),
    ),
    "tp_recipient_abroad": Noul(
        instructions="Is the recipient of the data in `scenario` located outside Japan?",
    ),
}


def exception_questions(items: list[ProvisionItem]) -> dict[str, Noul]:
    """One Noul per statutory exception in APPI 27(1), built from the law text itself.

    The text comes from the ingested statute, so an amendment to the exceptions changes the
    questions without anyone rewording them.
    """
    return {
        f"tp_exception_{item.num}": Noul(
            instructions={
                "question": "Does the situation in `scenario` fall under `exception`?",
                "exception": item.text,
            },
        )
        for item in items
    }


# -------------------------------------------------- breach report (APPI 26, Rules 7)
BREACH_QUESTIONS: dict[str, Noul | Choice] = {
    "br_leak_confirmed": Noul(
        instructions="Does `scenario` say personal data leaked, was lost, or was damaged?",
    ),
    "br_leak_possible": Noul(
        instructions="Does `scenario` describe signs that personal data may have leaked, "
        "even though a leak is not confirmed?",
        criteria=NoulCriteria(
            true="For example: unauthorized access to a server holding personal data, "
            "a lost laptop or USB stick, an email sent to the wrong recipient list.",
            false="No event suggests that anyone outside the business could have obtained "
            "the personal data.",
        ),
    ),
    "br_sensitive_data": Noul(
        instructions="Does the affected data in `scenario` include sensitive information "
        "about individuals?",
        criteria=NoulCriteria(
            true="It includes medical history or health check results, criminal record, "
            "race, creed, social status, disability, or having been a crime victim "
            "(要配慮個人情報).",
            false="It contains only ordinary data such as names, contact details or "
            "purchase history.",
        ),
    ),
    "br_financial_harm_possible": Noul(
        instructions="Could the affected data in `scenario` be used to take money from the "
        "individuals?",
        criteria=NoulCriteria(
            true="It includes credit card numbers, bank account login credentials, or "
            "passwords for services where purchases or payments can be made.",
            false="It contains only names, contact details, purchase history or other data "
            "that cannot be used to make a payment.",
        ),
    ),
    "br_malicious_cause": Noul(
        instructions="Was the incident in `scenario` caused by someone acting with intent "
        "to obtain or misuse the data?",
        criteria=NoulCriteria(
            true="A cyberattack, malware, ransomware, unauthorized access, or an employee "
            "or contractor taking data out on purpose.",
            false="A mistake, such as a misdirected email, a lost device or a "
            "misconfiguration, with no sign of anyone acting deliberately.",
        ),
    ),
    "br_strongly_encrypted": Noul(
        instructions="Was the affected data in `scenario` protected by strong encryption "
        "whose decryption key was not also exposed?",
    ),
    "br_headcount_stated": Noul(
        instructions="Does `scenario` state how many individuals' data is affected?",
    ),
}


def headcount_question(candidates: list[str]) -> dict[str, Choice]:
    """Pick which number found by code is the count of affected individuals.

    Select-instead-of-generate: code finds every number in the scenario, Jev picks the one
    that is the headcount, and code does the "more than 1,000" comparison.
    """
    return {
        "br_headcount_value": Choice(
            instructions="Which of these figures from `scenario` is the number of individuals "
            "whose personal data is affected?",
            criteria={c: None for c in candidates},
        )
    }


# ======================================================================================
# DecisionRAG navigation (retriever-free retrieval, arXiv 2610.35868)
# ======================================================================================
# Each level is one shared context: the state holds the question and every candidate, and
# there is one Noul per candidate. The wording follows the paper's Appendix B questions.
# Budgets lean towards recall: pruning is irreversible.

NAV_BUDGET = {
    "groups_kept": 8,  # level 1: groups expanded (statute, guideline and Q&A groups compete)
    "articles_kept": 12,  # level 2: articles / sections expanded
    "passages_ranked": 20,  # level 3: passages kept after binary scoring
    "choice_rerank": 10,  # final Choice over the top passages (<= 255 options)
    "answer_passages": 5,  # passages handed to the answer model
    "candidates_per_request": 50,  # larger pools are split into parallel requests
}


def group_question(candidate_id: str) -> Noul:
    return Noul(
        instructions=f"Is the information needed to answer `question` likely in "
        f"`candidates.{candidate_id}`?",
    )


def article_question(candidate_id: str) -> Noul:
    return Noul(
        instructions=f"Is the information needed to answer `question` in "
        f"`candidates.{candidate_id}`?",
    )


def passage_question(candidate_id: str) -> Noul:
    return Noul(
        instructions=f"Does `candidates.{candidate_id}` contain information needed to "
        f"answer `question`?",
    )


def rerank_questions(labels: list[str]) -> dict[str, Noul | Choice]:
    """Final request over the shortlisted passages (state: question + passages by label).

    `answerable` is the companion Noul: the Choice always picks a passage, so code needs a
    separate yes/no to tell when none of them answers the question.
    """
    return {
        "best_passage": Choice(
            instructions="Which passage in `passages` contains the information needed to "
            "answer `question`?",
            criteria={label: None for label in labels},
        ),
        "answerable": Noul(
            instructions="Does any passage in `passages` contain the information needed to "
            "answer `question`?",
        ),
    }
