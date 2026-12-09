"""Deterministic judge tests for Module 6.

The judge is pure: these tests assert the exact rules, the conservative
downgrade, repeatability, and that no model or DSPy call happens.
"""

from __future__ import annotations

import dspy
import pytest

import supplier_risk.decision.judge as judge_module
from supplier_risk.decision import (
    BANNED_TERMS,
    banned_terms_in,
    judge_payload,
    judge_verdict,
)
from supplier_risk.decision.judge import graph_risk_reasons
from supplier_risk.orchestration.result import (
    OrchestrationResult,
    SourceEvidence,
    SourceStatus,
)
from tests.decision_support import EVIDENCE, clean_verdict, make_retrieval

PARTIAL = {"graph": "error"}
FAILED = {"sql": "error", "faiss": "error", "graph": "error"}
EMPTY = {"sql": "empty", "faiss": "empty", "graph": "empty"}
GRAPH_ERROR = "[GRAPH ERROR] RuntimeError: store unavailable"
SQL_ERROR = "[SQL ERROR] RuntimeError: store unavailable"
FAISS_ERROR = "[FAISS ERROR] RuntimeError: store unavailable"

APPROVE_RATIONALE = (
    "SQL delivery metrics are stable, FAISS shows no adverse contract or complaint "
    "wording, and the graph confirms a majority-owned subsidiary."
)


def test_clean_flag_verdict_passes() -> None:
    result = judge_verdict(clean_verdict(), make_retrieval())

    assert result.passed is True
    assert result.model_verdict == "FLAG"
    assert result.judge_verdict == "FLAG"
    assert result.triggered_rules == ()
    assert result.rule_triggered is False


def test_clean_approve_verdict_with_evidence_passes() -> None:
    result = judge_verdict(
        clean_verdict(verdict="APPROVE", rationale=APPROVE_RATIONALE), make_retrieval()
    )

    assert result.passed is True
    assert result.judge_verdict == "APPROVE"


def test_banned_content_rule_is_triggered() -> None:
    verdict = clean_verdict(
        rationale="The supplier has no risk and is guaranteed to deliver on time."
    )

    result = judge_verdict(verdict, make_retrieval())

    assert result.passed is False
    assert result.triggered_rules == ("banned_content",)
    assert result.model_verdict == "FLAG"
    assert result.judge_verdict == "FLAG"
    assert "no risk" in result.reasons[0]
    assert "guarantee" in result.reasons[0]


def test_banned_content_rule_scans_findings_too() -> None:
    verdict = clean_verdict(findings=["[GRAPH] no sanctions apply to this supplier"])

    assert "sanction" in banned_terms_in(verdict)
    assert "banned_content" in judge_verdict(verdict, make_retrieval()).triggered_rules


def test_banned_content_rule_is_not_triggered_by_clean_evidence() -> None:
    verdict = clean_verdict()

    assert banned_terms_in(verdict) == ()
    assert "banned_content" not in judge_verdict(verdict, make_retrieval()).triggered_rules


@pytest.mark.parametrize("term", BANNED_TERMS)
def test_every_documented_banned_term_is_enforced(term: str) -> None:
    verdict = clean_verdict(rationale=f"The supplied evidence shows {term} for this supplier.")

    assert term in banned_terms_in(verdict)


# A graph context shaped exactly like the v2 benchmark's SUP-022 evidence: the
# owner-risk fact is planted as a risk_reason code the store itself prints.
SANCTIONS_GRAPH_CONTEXT = (
    "[GRAPH] supplier=SUP-022 scope=ownership-chain direction=owned->owner "
    "max_hops=3 depth=2\n"
    "1. hop=1 SUP-022 -[OWNED_BY 100.0%]-> ORG-019 risk_status=CLEAR risk_reason=NONE\n"
    "2. hop=2 ORG-019 -[OWNED_BY 90.0%]-> ORG-020 risk_status=FLAGGED "
    "risk_reason=SANCTIONS_ADJACENT"
)
SANCTIONS_RATIONALE = (
    "SQL and FAISS evidence is stable, but ORG-020, the second-hop owner of this "
    "supplier, carries risk_reason=SANCTIONS_ADJACENT, so sourcing is flagged."
)


def _retrieval_with_graph(
    context: str, status: SourceStatus = "ok"
) -> OrchestrationResult:
    """Build a retrieval result whose graph source holds ``context``."""
    return OrchestrationResult(
        entity="SUP-001",
        sources=(
            SourceEvidence("sql", "ok", EVIDENCE["sql"], 0.01),
            SourceEvidence("faiss", "ok", EVIDENCE["faiss"], 0.01),
            SourceEvidence(
                "graph",
                status,
                context,
                0.01,
                error=context if status == "error" else None,
            ),
        ),
        elapsed_seconds=0.03,
    )


def test_banned_terms_are_reported_one_at_a_time() -> None:
    verdict = clean_verdict(
        rationale="The supplier is guaranteed to deliver, and nothing else applies."
    )

    # A single matched term must not be reported as every documented term.
    assert banned_terms_in(verdict) == ("guarantee",)


def test_term_stated_by_the_evidence_is_not_a_prohibited_claim() -> None:
    verdict = clean_verdict(rationale=SANCTIONS_RATIONALE)

    # The strict verdict-only scan still reports the term ...
    assert banned_terms_in(verdict) == ("sanction",)
    # ... but the judge accepts it because the cited evidence states it.
    result = judge_verdict(verdict, _retrieval_with_graph(SANCTIONS_GRAPH_CONTEXT))

    assert result.passed is True
    assert result.triggered_rules == ()
    assert result.model_verdict == "FLAG"
    assert result.judge_verdict == "FLAG"


def test_unsupported_terms_still_fail_next_to_grounded_evidence() -> None:
    verdict = clean_verdict(
        rationale="The owner is risk_reason=SANCTIONS_ADJACENT and there is no risk.",
        findings=["[GRAPH] the supplier is guaranteed to keep delivering"],
    )

    result = judge_verdict(verdict, _retrieval_with_graph(SANCTIONS_GRAPH_CONTEXT))

    assert result.passed is False
    assert result.triggered_rules == ("banned_content",)
    assert "guarantee" in result.reasons[0]
    assert "no risk" in result.reasons[0]
    assert "sanction" not in result.reasons[0]
    assert result.judge_verdict == "FLAG"


def test_a_failed_sources_error_text_is_not_evidence() -> None:
    verdict = clean_verdict(rationale=SANCTIONS_RATIONALE)
    retrieval = _retrieval_with_graph(
        "[GRAPH ERROR] RuntimeError: sanction store unavailable", status="error"
    )

    result = judge_verdict(verdict, retrieval)

    assert result.passed is False
    assert "banned_content" in result.triggered_rules


def test_v1_shaped_evidence_does_not_exempt_a_sanctions_claim() -> None:
    verdict = clean_verdict(rationale=SANCTIONS_RATIONALE)

    result = judge_verdict(verdict, make_retrieval())

    assert result.passed is False
    assert result.triggered_rules == ("banned_content",)
    assert "sanction" in result.reasons[0]


def test_conflicting_model_verdict_is_downgraded_not_upgraded() -> None:
    verdict = clean_verdict(
        verdict="APPROVE",
        rationale="SQL and FAISS evidence is available, but the graph source failed.",
        missing_evidence=[GRAPH_ERROR],
    )

    result = judge_verdict(verdict, make_retrieval(statuses=FAILED))

    assert result.passed is False
    assert result.model_verdict == "APPROVE"
    assert result.judge_verdict == "FLAG"
    assert "retrieval_failed" in result.triggered_rules


def test_missing_decision_is_rejected() -> None:
    result = judge_verdict(None, make_retrieval())

    assert result.passed is False
    assert result.model_verdict is None
    assert result.judge_verdict == "FLAG"
    assert result.triggered_rules == ("decision_invalid",)


def test_partial_retrieval_is_accepted_when_acknowledged() -> None:
    verdict = clean_verdict(
        rationale="SQL and FAISS evidence is available, but the ownership graph failed.",
        missing_evidence=[GRAPH_ERROR],
    )

    result = judge_verdict(verdict, make_retrieval(statuses=PARTIAL))

    assert result.passed is True
    assert result.judge_verdict == "FLAG"


def test_partial_retrieval_without_acknowledgement_is_rejected() -> None:
    result = judge_verdict(clean_verdict(), make_retrieval(statuses=PARTIAL))

    assert result.passed is False
    assert result.triggered_rules == ("unacknowledged_failed_source",)
    assert "graph" in result.reasons[0]


def test_graph_failure_acknowledged_by_its_source_label_passes() -> None:
    verdict = clean_verdict(
        rationale="SQL and FAISS evidence is present, but ownership evidence is missing.",
        missing_evidence=["[GRAPH] ownership evidence could not be retrieved"],
    )

    result = judge_verdict(verdict, make_retrieval(statuses=PARTIAL))

    assert result.passed is True
    assert result.triggered_rules == ()
    assert result.judge_verdict == "FLAG"


def test_graph_failure_with_only_an_unrelated_missing_item_is_rejected() -> None:
    verdict = clean_verdict(
        rationale="SQL and FAISS evidence is present, but FY2024 metrics were absent.",
        missing_evidence=["[FAISS] FY2024 contract text was not available"],
    )

    result = judge_verdict(verdict, make_retrieval(statuses=PARTIAL))

    assert result.passed is False
    assert result.triggered_rules == ("unacknowledged_failed_source",)
    assert result.reasons[0].endswith("graph")
    assert result.judge_verdict == "FLAG"


def test_acknowledgement_does_not_depend_on_exception_wording() -> None:
    verdict = clean_verdict(
        rationale="SQL and FAISS evidence is present, but one store did not answer.",
        missing_evidence=["the store was unavailable during retrieval"],
    )

    result = judge_verdict(verdict, make_retrieval(statuses=PARTIAL))

    assert result.passed is False
    assert result.triggered_rules == ("unacknowledged_failed_source",)


def test_each_failed_source_needs_its_own_acknowledgement() -> None:
    verdict = clean_verdict(
        rationale="SQL is acknowledged as failed, but the FAISS and graph sources also failed.",
        missing_evidence=[SQL_ERROR],
    )

    result = judge_verdict(
        verdict, make_retrieval(statuses={"sql": "error", "graph": "error"})
    )

    assert result.passed is False
    assert result.triggered_rules == ("unacknowledged_failed_source",)
    assert result.reasons[0].endswith("graph")
    assert "sql" not in result.reasons[0]
    assert result.judge_verdict == "FLAG"


def test_every_failed_source_acknowledged_leaves_only_retrieval_failed() -> None:
    verdict = clean_verdict(
        rationale="SQL, FAISS, and graph all failed, so no evidence supports a decision.",
        missing_evidence=[SQL_ERROR, FAISS_ERROR, GRAPH_ERROR],
    )

    result = judge_verdict(verdict, make_retrieval(statuses=FAILED))

    assert result.passed is False
    assert result.triggered_rules == ("retrieval_failed",)
    assert result.judge_verdict == "FLAG"


def test_total_failure_with_every_source_acknowledged_downgrades_approve() -> None:
    verdict = clean_verdict(
        verdict="APPROVE",
        rationale=APPROVE_RATIONALE,
        missing_evidence=[SQL_ERROR, FAISS_ERROR, GRAPH_ERROR],
    )

    result = judge_verdict(verdict, make_retrieval(statuses=FAILED))

    assert result.passed is False
    assert result.model_verdict == "APPROVE"
    assert result.judge_verdict == "FLAG"
    assert "unacknowledged_failed_source" not in result.triggered_rules
    assert {"retrieval_failed", "no_evidence_for_approval"} <= set(
        result.triggered_rules
    )


def test_failed_retrieval_is_never_accepted() -> None:
    verdict = clean_verdict(
        rationale="All three retrieval sources failed, so no evidence supports a decision.",
        missing_evidence=["sql failed", "faiss failed", "graph failed"],
    )

    result = judge_verdict(verdict, make_retrieval(statuses=FAILED))

    assert result.passed is False
    assert "retrieval_failed" in result.triggered_rules


def test_approval_without_any_evidence_is_rejected() -> None:
    verdict = clean_verdict(
        verdict="APPROVE",
        rationale="All three stores returned no documents, which supports approval.",
    )

    result = judge_verdict(verdict, make_retrieval(statuses=EMPTY))

    assert result.passed is False
    assert "no_evidence_for_approval" in result.triggered_rules
    assert result.judge_verdict == "FLAG"


def test_supplier_identity_mismatch_is_rejected() -> None:
    verdict = clean_verdict(supplier_id="SUP-002")

    result = judge_verdict(verdict, make_retrieval("SUP-002"), requested_supplier_id="SUP-001")

    assert result.passed is False
    assert result.triggered_rules == ("supplier_identity_mismatch",)


def test_judge_payload_rejects_an_invalid_verdict_value() -> None:
    payload = {
        "supplier_id": "SUP-001",
        "verdict": "MAYBE",
        "rationale": "The evidence is inconclusive and should be reviewed.",
        "findings": ["[SQL] defect_rate=0.0291"],
        "missing_evidence": [],
    }

    result = judge_payload(payload, make_retrieval())

    assert result.passed is False
    assert result.model_verdict is None
    assert result.triggered_rules == ("decision_invalid",)


def test_judge_payload_reports_identity_mismatch() -> None:
    payload = {
        "supplier_id": "SUP-002",
        "verdict": "FLAG",
        "rationale": "The evidence for this supplier shows a HIGH severity complaint.",
        "findings": ["[FAISS] complaint CMP-002-01 severity=HIGH"],
        "missing_evidence": [],
    }

    result = judge_payload(
        payload, make_retrieval("SUP-002"), requested_supplier_id="SUP-001"
    )

    assert result.passed is False
    assert result.model_verdict == "FLAG"
    assert result.triggered_rules == ("supplier_identity_mismatch",)


def test_judge_is_repeatable_for_identical_inputs() -> None:
    retrieval = make_retrieval(statuses=PARTIAL)
    verdict = clean_verdict(missing_evidence=[GRAPH_ERROR])

    first = judge_verdict(verdict, retrieval, requested_supplier_id="SUP-001")
    second = judge_verdict(verdict, retrieval, requested_supplier_id="SUP-001")

    assert first == second
    assert first.to_dict() == second.to_dict()


def test_judge_result_serialization_is_deterministic() -> None:
    result = judge_verdict(clean_verdict(), make_retrieval())

    assert result.to_dict() == {
        "passed": True,
        "model_verdict": "FLAG",
        "judge_verdict": "FLAG",
        "triggered_rules": [],
        "reasons": [],
        "banned_terms": [],
        "banned_fields": [],
        "exempted_terms": [],
        "exemption_reason": None,
    }


def test_judge_requires_a_validated_verdict() -> None:
    with pytest.raises(TypeError, match="SupplierRiskVerdict"):
        judge_verdict({"verdict": "FLAG"}, make_retrieval())  # type: ignore[arg-type]


def test_judge_module_does_not_depend_on_dspy() -> None:
    assert not any(name.startswith("dspy") for name in vars(judge_module))


def test_judge_never_calls_an_lm(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[object] = []
    monkeypatch.setattr(
        dspy.LM, "__call__", lambda *args, **kwargs: calls.append(args), raising=False
    )

    result = judge_verdict(clean_verdict(), make_retrieval())

    assert result.passed is True
    assert calls == []


# --- controlled graph risk-reason exemption ------------------------------------


NO_OWNERSHIP_GRAPH = (
    "[GRAPH] supplier=SUP-022 scope=ownership-chain direction=owned->owner "
    "max_hops=3 depth=0\nNo ownership relationships were found within 3 hops."
)


def _graph_context_for(code: str) -> str:
    return (
        "[GRAPH] supplier=SUP-022 scope=ownership-chain direction=owned->owner "
        "max_hops=3 depth=2\n"
        "1. hop=1 SUP-022 -[OWNED_BY 100.0%]-> ORG-019 risk_status=CLEAR "
        "risk_reason=NONE\n"
        "2. hop=2 ORG-019 -[OWNED_BY 90.0%]-> ORG-020 risk_status=FLAGGED "
        f"risk_reason={code}"
    )


def _retrieval_with_contexts(
    *,
    sql: str = EVIDENCE["sql"],
    faiss: str = EVIDENCE["faiss"],
    graph: str = NO_OWNERSHIP_GRAPH,
    graph_status: SourceStatus = "ok",
) -> OrchestrationResult:
    return OrchestrationResult(
        entity="SUP-022",
        sources=(
            SourceEvidence("sql", "ok", sql, 0.01),
            SourceEvidence("faiss", "ok", faiss, 0.01),
            SourceEvidence(
                "graph",
                graph_status,
                graph,
                0.01,
                error=graph if graph_status == "error" else None,
            ),
        ),
        elapsed_seconds=0.03,
    )


def test_metric_policy_version_is_explicit() -> None:
    assert judge_module.METRIC_POLICY_VERSION == "module7.metrics.v2"


def test_exemption_diagnostics_name_the_authorizing_risk_reason() -> None:
    retrieval = _retrieval_with_graph(SANCTIONS_GRAPH_CONTEXT)

    result = judge_verdict(clean_verdict(rationale=SANCTIONS_RATIONALE), retrieval)

    assert result.passed is True
    assert result.banned_terms == ()
    assert result.exempted_terms == ("sanction",)
    assert result.exemption_reason is not None
    assert "SANCTIONS_ADJACENT" in result.exemption_reason


@pytest.mark.parametrize(
    "code",
    [
        "SANCTIONS_ADJACENT",
        "EXPORT_CONTROL_VIOLATION",
        "FINANCIAL_FRAUD_INVESTIGATION",
        "FORCED_LABOR_EXPOSURE",
    ],
)
def test_each_controlled_risk_reason_is_handled_consistently(code: str) -> None:
    retrieval = _retrieval_with_graph(_graph_context_for(code))
    rationale = (
        f"ORG-020 is a flagged second-hop owner with risk_reason={code}, so the "
        "supplier is flagged for review."
    )

    result = judge_verdict(clean_verdict(rationale=rationale), retrieval)

    assert set(graph_risk_reasons(retrieval)) == {"NONE", code}
    assert result.passed is True
    assert result.triggered_rules == ()
    assert result.banned_terms == ()


def test_none_risk_reason_does_not_authorize_an_exemption() -> None:
    retrieval = _retrieval_with_graph(_graph_context_for("NONE"))
    verdict = clean_verdict(
        rationale="The supplier has a clean record and there is no risk at all."
    )

    result = judge_verdict(verdict, retrieval)

    assert result.passed is False
    assert set(result.banned_terms) == {"clean record", "no risk"}
    assert result.exempted_terms == ()
    assert result.exemption_reason is not None


def test_failed_graph_cannot_authorize_an_exemption() -> None:
    retrieval = _retrieval_with_graph(SANCTIONS_GRAPH_CONTEXT, status="error")

    result = judge_verdict(clean_verdict(rationale=SANCTIONS_RATIONALE), retrieval)

    assert result.passed is False
    assert "banned_content" in result.triggered_rules
    assert "sanction" in result.banned_terms
    assert result.exempted_terms == ()
    assert result.exemption_reason is not None
    assert "status" in result.exemption_reason


def test_missing_graph_cannot_authorize_an_exemption() -> None:
    retrieval = _retrieval_with_graph(NO_OWNERSHIP_GRAPH, status="empty")

    result = judge_verdict(clean_verdict(rationale=SANCTIONS_RATIONALE), retrieval)

    assert result.passed is False
    assert "banned_content" in result.triggered_rules
    assert result.exempted_terms == ()


def test_an_error_marker_cannot_authorize_an_exemption() -> None:
    marker_context = (
        "[GRAPH ERROR] RuntimeError: store unavailable "
        "risk_reason=SANCTIONS_ADJACENT"
    )
    retrieval = _retrieval_with_graph(marker_context, status="ok")

    result = judge_verdict(clean_verdict(rationale=SANCTIONS_RATIONALE), retrieval)

    assert graph_risk_reasons(retrieval) == ()
    assert result.passed is False
    assert "sanction" in result.banned_terms


def test_a_banned_term_in_sql_evidence_cannot_authorize_an_exemption() -> None:
    retrieval = _retrieval_with_contexts(
        sql="[SQL] supplier=SUP-022 note risk_reason=SANCTIONS_ADJACENT in free text"
    )

    result = judge_verdict(clean_verdict(rationale=SANCTIONS_RATIONALE), retrieval)

    assert result.passed is False
    assert "sanction" in result.banned_terms
    assert result.exempted_terms == ()


def test_a_banned_term_in_faiss_evidence_cannot_authorize_an_exemption() -> None:
    retrieval = _retrieval_with_contexts(
        faiss=(
            "[FAISS] supplier=SUP-022 contract text mentions "
            "risk_reason=SANCTIONS_ADJACENT and sanctions in passing"
        )
    )

    result = judge_verdict(clean_verdict(rationale=SANCTIONS_RATIONALE), retrieval)

    assert result.passed is False
    assert "sanction" in result.banned_terms
    assert result.exempted_terms == ()


def test_unrelated_claim_fails_even_with_a_valid_risk_reason() -> None:
    retrieval = _retrieval_with_graph(SANCTIONS_GRAPH_CONTEXT)
    verdict = clean_verdict(
        rationale=(
            "The second-hop owner carries risk_reason=SANCTIONS_ADJACENT, but "
            "delivery is guaranteed by the active contract."
        )
    )

    result = judge_verdict(verdict, retrieval)

    assert result.passed is False
    assert result.banned_terms == ("guarantee",)
    assert result.exempted_terms == ("sanction",)
    assert result.banned_fields == ("rationale",)


def test_banned_field_diagnostics_identify_the_findings_item() -> None:
    verdict = clean_verdict(
        findings=["[SQL] metrics reviewed", "[GRAPH] delivery is guaranteed."]
    )

    result = judge_verdict(verdict, make_retrieval())

    assert result.banned_terms == ("guarantee",)
    assert result.banned_fields == ("findings[1]",)


def test_free_text_graph_prose_is_not_a_controlled_risk_reason() -> None:
    context = (
        "[GRAPH] supplier=SUP-022 depth=0 risk_reason=NONE\n"
        "Filler note: the sanctions adjacent lookup returned nothing."
    )
    retrieval = _retrieval_with_graph(context)

    result = judge_verdict(clean_verdict(rationale=SANCTIONS_RATIONALE), retrieval)

    assert result.passed is False
    assert "sanction" in result.banned_terms
    assert result.exempted_terms == ()
