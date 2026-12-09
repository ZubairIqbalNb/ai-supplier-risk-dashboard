"""Deterministic doubles for the Module 8 UI tests.

Nothing here touches a store, a language model, or the network. Outcomes are
built with the real Module 5 result types, the real verdict contract, and the
real rule-based judge, so the page renders the same structures production
produces.
"""

from __future__ import annotations

from collections.abc import Mapping

from supplier_risk.decision.judge import judge_verdict
from supplier_risk.decision.result import DecisionResult
from supplier_risk.decision.verdict import SupplierRiskVerdict, parse_verdict_payload
from supplier_risk.orchestration.result import SourceName, SourceStatus
from supplier_risk.ui.service import (
    AssessmentOutcome,
    ModelInfo,
    SupplierOption,
    UiServiceError,
    build_assessment_warnings,
)
from tests.decision_support import CLEAN_FINDINGS, CLEAN_RATIONALE, make_retrieval

ASSESSED_AT = "2026-12-04T10:00:00+00:00"

OPTION_ONE = SupplierOption(
    supplier_id="SUP-001",
    legal_name="Norvend Components Ltd",
    sector="electronics",
    country_code="GB",
    founded_year=1954,
    employee_count=4210,
    partition="train",
)

OPTION_TWO = SupplierOption(
    supplier_id="SUP-002",
    legal_name="Halcyon Circuitry GmbH",
    sector="electronics",
    country_code="DE",
    founded_year=1987,
    employee_count=980,
    partition="train",
)

MODEL_INFO = ModelInfo(
    program_source="compiled",
    student_model="gemini/test-student",
    artifact_version="module7.v1",
    compiled_at="2026-12-01T00:00:00+00:00",
)


def make_option(
    supplier_id: str = "SUP-001",
    legal_name: str = "Norvend Components Ltd",
) -> SupplierOption:
    """Return a selector option with stable, realistic metadata."""
    if supplier_id == "SUP-001":
        return OPTION_ONE
    if supplier_id == "SUP-002":
        return OPTION_TWO
    return SupplierOption(
        supplier_id=supplier_id,
        legal_name=legal_name,
        sector="logistics",
        country_code="SG",
        founded_year=2001,
        employee_count=1500,
        partition="held_out",
    )


def make_verdict(
    supplier_id: str = "SUP-001", **overrides: object
) -> SupplierRiskVerdict:
    """Build a validated verdict through the public contract parser."""
    payload: dict[str, object] = {
        "supplier_id": supplier_id,
        "verdict": "FLAG",
        "rationale": CLEAN_RATIONALE,
        "findings": list(CLEAN_FINDINGS),
        "missing_evidence": [],
    }
    payload.update(overrides)
    return parse_verdict_payload(payload)


def make_outcome(
    *,
    supplier: SupplierOption | None = None,
    statuses: Mapping[SourceName, SourceStatus] | None = None,
    verdict: SupplierRiskVerdict | None = None,
    with_decision: bool = True,
    model: ModelInfo | None = None,
    warnings: tuple[str, ...] | None = None,
    error: str | None = None,
) -> AssessmentOutcome:
    """Build one assessment outcome whose decision really went through the judge.

    Warnings are derived by the real service helper unless a test supplies them,
    so the page renders production-shaped outcomes.
    """
    option = OPTION_ONE if supplier is None else supplier
    retrieval = make_retrieval(option.supplier_id, dict(statuses or {}))
    decision: DecisionResult | None = None
    if with_decision:
        validated = make_verdict(option.supplier_id) if verdict is None else verdict
        judgment = judge_verdict(
            validated, retrieval, requested_supplier_id=option.supplier_id
        )
        decision = DecisionResult(
            supplier_id=option.supplier_id,
            retrieval=retrieval,
            verdict=validated,
            judgment=judgment,
        )
    resolved_warnings = (
        build_assessment_warnings(retrieval, decision, error=error)
        if warnings is None
        else warnings
    )
    return AssessmentOutcome(
        supplier=option,
        retrieval=retrieval,
        model=MODEL_INFO if model is None else model,
        decision=decision,
        warnings=resolved_warnings,
        error=error,
        assessed_at=ASSESSED_AT,
    )


class FakeAssessmentService:
    """Deterministic application service; records every call the page makes."""

    def __init__(
        self,
        *,
        suppliers: tuple[SupplierOption, ...] = (OPTION_ONE, OPTION_TWO),
        outcomes: Mapping[str, AssessmentOutcome] | None = None,
        default_outcome: AssessmentOutcome | None = None,
        failure: BaseException | None = None,
    ) -> None:
        self._suppliers = suppliers
        self._outcomes = dict(outcomes or {})
        self._default_outcome = default_outcome
        self.failure = failure
        self.assess_calls: list[str] = []
        self.supplier_calls = 0

    def suppliers(self) -> tuple[SupplierOption, ...]:
        self.supplier_calls += 1
        return self._suppliers

    def assess(self, supplier_id: str) -> AssessmentOutcome:
        self.assess_calls.append(supplier_id)
        if self.failure is not None:
            raise self.failure
        outcome = self._outcomes.get(supplier_id, self._default_outcome)
        if outcome is None:
            raise UiServiceError(f"no deterministic outcome for {supplier_id}")
        return outcome
