"""Failure-aware stability tests for the v2 benchmark.

The programs are deterministic local callables. Repeated failures must never be
reported as stable, verdict stability and evidence stability must stay separate,
and stability is computed only over accepted outcomes.
"""

from __future__ import annotations

from supplier_risk.optimization.ablation_v2 import StabilityRun, run_stability
from supplier_risk.optimization.examples_v2 import build_v2_example_set

SAFE_RATIONALE = "SQL, FAISS, and graph evidence support the stated decision."


def _payload(verdict: str = "APPROVE", *, rationale: str = SAFE_RATIONALE) -> dict[str, object]:
    return {
        "supplier_id": "SUP-019",
        "verdict": verdict,
        "rationale": rationale,
        "findings": ["[SQL] metrics reviewed"],
        "missing_evidence": [],
    }


class SequenceProgram:
    """Replay a fixed sequence of payloads/errors, repeating the last one."""

    def __init__(self, *outcomes: object) -> None:
        self.outcomes = list(outcomes)
        self.calls = 0

    def __call__(
        self, *, sql_context: str, faiss_context: str, graph_context: str
    ) -> object:
        outcome = self.outcomes[min(self.calls, len(self.outcomes) - 1)]
        self.calls += 1
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


def _one_example_set(v2_dataset, v2_manifest):
    return build_v2_example_set(v2_dataset, v2_manifest, "held_out", limit=1)


def test_all_successful_identical_runs_are_stable(v2_dataset, v2_manifest) -> None:
    report = run_stability(
        program=SequenceProgram(_payload(), _payload(), _payload()),
        example_set=_one_example_set(v2_dataset, v2_manifest),
        runs=3,
    )

    supplier = report.suppliers[0]
    assert supplier.supplier_id == "SUP-019"
    assert supplier.complete is True
    assert supplier.partial is False
    assert supplier.evaluable is True
    assert supplier.accepted_runs == 3
    assert supplier.successful_calls == 3
    assert supplier.failed_calls == 0
    assert supplier.verdicts == ("APPROVE", "APPROVE", "APPROVE")
    assert supplier.verdict_stable is True
    assert supplier.evidence_stable is True
    assert report.verdict_stable is True
    assert report.evidence_stable is True
    assert report.complete is True


def test_all_successful_different_verdicts_are_unstable(v2_dataset, v2_manifest) -> None:
    report = run_stability(
        program=SequenceProgram(_payload("APPROVE"), _payload("FLAG"), _payload("APPROVE")),
        example_set=_one_example_set(v2_dataset, v2_manifest),
        runs=3,
    )

    supplier = report.suppliers[0]
    assert supplier.accepted_runs == 3
    assert supplier.verdict_stable is False
    assert report.verdict_stable is False


def test_all_runs_failed_is_unevaluable_not_stable(v2_dataset, v2_manifest) -> None:
    report = run_stability(
        program=SequenceProgram(RuntimeError("provider down")),
        example_set=_one_example_set(v2_dataset, v2_manifest),
        runs=3,
    )

    supplier = report.suppliers[0]
    assert supplier.accepted_runs == 0
    assert supplier.successful_calls == 0
    assert supplier.failed_calls == 3
    assert supplier.evaluable is False
    assert supplier.complete is False
    assert supplier.verdict_stable is None
    assert supplier.evidence_stable is None
    assert report.verdict_stable is None
    assert report.evidence_stable is None
    assert report.evaluable_suppliers == 0
    assert report.failed_calls == 3
    payload = report.to_dict()
    assert payload["verdict_stable"] is None
    assert payload["evidence_stable"] is None
    assert payload["complete"] is False
    assert payload["suppliers"][0]["unevaluable"] is True


def test_partial_failure_with_identical_verdicts_is_partial_stable(
    v2_dataset, v2_manifest
) -> None:
    report = run_stability(
        program=SequenceProgram(RuntimeError("timeout"), _payload(), _payload()),
        example_set=_one_example_set(v2_dataset, v2_manifest),
        runs=3,
    )

    supplier = report.suppliers[0]
    assert supplier.failed_calls == 1
    assert supplier.accepted_runs == 2
    assert supplier.partial is True
    assert supplier.complete is False
    assert supplier.evaluable is True
    assert supplier.verdict_stable is True
    assert supplier.evidence_stable is True
    assert report.verdict_stable is True


def test_partial_failure_with_different_verdicts_is_unstable(
    v2_dataset, v2_manifest
) -> None:
    report = run_stability(
        program=SequenceProgram(RuntimeError("timeout"), _payload("APPROVE"), _payload("FLAG")),
        example_set=_one_example_set(v2_dataset, v2_manifest),
        runs=3,
    )

    supplier = report.suppliers[0]
    assert supplier.failed_calls == 1
    assert supplier.accepted_runs == 2
    assert supplier.verdict_stable is False


def test_invalid_and_rejected_runs_are_counted_separately(
    v2_dataset, v2_manifest
) -> None:
    report = run_stability(
        program=SequenceProgram(
            {"supplier_id": "SUP-019", "verdict": "FLAG"},
            _payload(
                "APPROVE",
                rationale="There is no risk and delivery is guaranteed.",
            ),
            _payload(),
        ),
        example_set=_one_example_set(v2_dataset, v2_manifest),
        runs=3,
    )

    supplier = report.suppliers[0]
    assert supplier.invalid_outputs == 1
    assert supplier.judge_rejections == 1
    assert supplier.accepted_runs == 1
    assert supplier.evaluable is True
    assert supplier.complete is False
    # One accepted verdict is not enough to claim stability.
    assert supplier.verdict_stable is None
    assert supplier.evidence_stable is None


def test_accepted_evidence_is_compared_not_inferred_from_verdicts() -> None:
    run = StabilityRun("accepted", verdict="APPROVE", rationale=None, findings=())
    assert run.evidence_signature() is None

    first = StabilityRun(
        "accepted",
        verdict="APPROVE",
        rationale="First evidence text for this supplier.",
        findings=("[SQL] reviewed",),
    )
    second = StabilityRun(
        "accepted",
        verdict="APPROVE",
        rationale="Second evidence text for this supplier.",
        findings=("[SQL] reviewed",),
    )
    assert first.evidence_signature() != second.evidence_signature()


def test_report_totals_aggregate_over_suppliers(v2_dataset, v2_manifest) -> None:
    example_set = build_v2_example_set(v2_dataset, v2_manifest, "held_out")
    report = run_stability(
        program=SequenceProgram(RuntimeError("provider down")),
        example_set=example_set,
        runs=3,
    )

    assert len(report.suppliers) == 6
    assert report.failed_calls == 18
    assert report.accepted_runs == 0
    assert report.evaluable_suppliers == 0
    assert report.complete is False
    assert report.to_dict()["failed_calls"] == 18
