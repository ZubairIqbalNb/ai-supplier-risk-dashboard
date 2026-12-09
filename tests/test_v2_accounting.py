"""Prediction accounting and evidence-observability tests for the v2 benchmark.

Everything here is deterministic: the programs are local callables, and the real
metric, judge, and evaluation code run unchanged. No model, network, or store is
involved.
"""

from __future__ import annotations

import re
from typing import cast

from supplier_risk.optimization.ablation_v2 import report_summary, run_ablation
from supplier_risk.optimization.evaluation import evaluate_program
from supplier_risk.optimization.examples import ExampleSet
from supplier_risk.optimization.examples_v2 import build_v2_example_set

SUPPLIER = re.compile(r"supplier=(SUP-\d{3})")
SAFE_RATIONALE = "The supplied evidence supports the stated decision for review."
BANNED_RATIONALE = "There is no risk and delivery is guaranteed for this supplier."


def _decision(
    supplier_id: str,
    verdict: str,
    *,
    rationale: str = SAFE_RATIONALE,
    findings: list[str] | None = None,
) -> dict[str, object]:
    return {
        "supplier_id": supplier_id,
        "verdict": verdict,
        "rationale": rationale,
        "findings": findings or ["[SQL] metrics reviewed"],
        "missing_evidence": [],
    }


class ScriptedProgram:
    """Return a scripted payload (or raise a scripted error) per supplier."""

    def __init__(self, script: dict[str, object]) -> None:
        self.script = script
        self.calls = 0

    def __call__(
        self, *, sql_context: str, faiss_context: str, graph_context: str
    ) -> object:
        match = (
            SUPPLIER.search(sql_context)
            or SUPPLIER.search(faiss_context)
            or SUPPLIER.search(graph_context)
        )
        assert match is not None
        supplier_id = match.group(1)
        self.calls += 1
        outcome = self.script[supplier_id]
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


def _held_out_script() -> dict[str, object]:
    return {
        "SUP-019": _decision("SUP-019", "APPROVE"),
        "SUP-020": _decision("SUP-020", "FLAG"),
        "SUP-021": _decision("SUP-021", "FLAG"),
        "SUP-022": _decision("SUP-022", "FLAG"),
        "SUP-023": _decision("SUP-023", "APPROVE"),
        "SUP-024": _decision(
            "SUP-024", "FLAG", rationale=BANNED_RATIONALE
        ),
    }


def _held_out_set(v2_dataset, v2_manifest) -> ExampleSet:
    return cast(
        ExampleSet, build_v2_example_set(v2_dataset, v2_manifest, "held_out")
    )


def test_mixed_report_accounts_for_every_supplier_exactly_once(
    v2_dataset, v2_manifest
) -> None:
    report = evaluate_program(
        ScriptedProgram(_held_out_script()), _held_out_set(v2_dataset, v2_manifest), name="mixed"
    )

    assert report.total == 6
    assert report.accepted == 5
    assert report.no_prediction == 1
    assert report.judge_rejections == 1
    assert report.invalid_outputs == 0
    assert report.model_failures == 0
    assert report.unclassified_no_prediction == 0
    assert report.structurally_valid == 6
    # Legacy ``invalid`` still counts every outcome without a validated payload.
    assert report.invalid == 0
    # Correct: SUP-019 and SUP-022. SUP-024 was rejected, so it is not correct.
    assert report.correct == 2
    assert report.accuracy == 2 / 6


def test_confusion_matrix_uses_accepted_predictions_only(
    v2_dataset, v2_manifest
) -> None:
    report = evaluate_program(
        ScriptedProgram(_held_out_script()), _held_out_set(v2_dataset, v2_manifest), name="mixed"
    )

    summary = report_summary(report)

    assert summary["confusion_matrix"] == {
        "expected_APPROVE": {"APPROVE": 1, "FLAG": 2},
        "expected_FLAG": {"APPROVE": 1, "FLAG": 1},
    }
    cells = summary["confusion_matrix"]
    assert isinstance(cells, dict)
    assert sum(sum(row.values()) for row in cells.values()) == report.accepted
    assert summary["accepted_predictions"] == 5
    assert summary["no_prediction"] == 1
    assert summary["no_prediction_by_expected"] == {"APPROVE": 0, "FLAG": 1}
    assert summary["judge_rejections"] == 1


def test_false_positive_and_false_negative_cells_are_not_swapped(
    v2_dataset, v2_manifest
) -> None:
    report = evaluate_program(
        ScriptedProgram(_held_out_script()), _held_out_set(v2_dataset, v2_manifest), name="mixed"
    )

    # APPROVE support 3: one true positive, two false negatives (predicted FLAG).
    assert report.approve.true_positives == 1
    assert report.approve.false_positives == 1
    assert report.approve.false_negatives == 2
    # FLAG support 3: one true positive, two false positives.
    assert report.flag.true_positives == 1
    assert report.flag.false_positives == 2
    # The class metric's false negatives also count the rejected prediction
    # (SUP-023 is a wrong APPROVE, SUP-024 has no accepted prediction).
    assert report.flag.false_negatives == 2
    summary = report_summary(report)
    assert summary["classes"]["APPROVE"]["false_negatives"] == 2
    assert summary["classes"]["FLAG"]["false_negatives"] == 2
    # The 2x2 matrix still counts the wrong FLAG->APPROVE prediction only once.
    assert summary["confusion_matrix"]["expected_FLAG"]["APPROVE"] == 1


def test_invalid_and_failed_calls_are_separate_no_prediction_categories(
    v2_dataset, v2_manifest
) -> None:
    examples = cast(
        ExampleSet, build_v2_example_set(v2_dataset, v2_manifest, "dev")
    )
    script: dict[str, object] = {
        "SUP-015": {"supplier_id": "SUP-015", "verdict": "FLAG"},
        "SUP-016": RuntimeError("provider unavailable"),
        "SUP-017": _decision("SUP-017", "FLAG"),
        "SUP-018": _decision("SUP-018", "APPROVE"),
    }

    report = evaluate_program(ScriptedProgram(script), examples, name="broken")
    summary = report_summary(report)

    assert report.total == 4
    assert report.accepted == 2
    assert report.no_prediction == 2
    assert report.invalid_outputs == 1
    assert report.model_failures == 1
    assert report.judge_rejections == 0
    # Legacy invalid still counts both non-valid outcomes.
    assert report.invalid == 2
    assert summary["confusion_matrix"] == {
        "expected_APPROVE": {"APPROVE": 0, "FLAG": 0},
        "expected_FLAG": {"APPROVE": 1, "FLAG": 1},
    }
    assert summary["no_prediction_by_expected"] == {"APPROVE": 2, "FLAG": 0}
    assert summary["unclassified_no_prediction"] == 0


def test_rejected_prediction_is_not_forced_into_the_flag_cell(
    v2_dataset, v2_manifest
) -> None:
    report = evaluate_program(
        ScriptedProgram(_held_out_script()), _held_out_set(v2_dataset, v2_manifest), name="mixed"
    )

    outcome = next(item for item in report.outcomes if item.supplier_id == "SUP-024")

    assert outcome.predicted_verdict == "FLAG"
    assert outcome.accepted is False
    assert outcome.correct is False
    assert outcome.prediction_category == "judge_rejected"
    assert outcome.to_dict()["no_prediction_reason"] == "judge_rejected"
    assert report_summary(report)["confusion_matrix"]["expected_FLAG"]["FLAG"] == 1


def test_matrix_reconciles_for_a_single_class_distribution(
    v2_dataset, v2_manifest
) -> None:
    held_out = _held_out_set(v2_dataset, v2_manifest)
    approve_only = ExampleSet(
        partition="held_out",
        examples=tuple(
            example for example in held_out.examples if example.expected_verdict == "APPROVE"
        ),
    )
    script = {
        example.supplier_id: _decision(example.supplier_id, "APPROVE")
        for example in approve_only.examples
    }

    report = evaluate_program(ScriptedProgram(script), approve_only, name="approve-only")
    summary = report_summary(report)

    assert report.total == 3
    assert summary["confusion_matrix"] == {
        "expected_APPROVE": {"APPROVE": 3, "FLAG": 0},
        "expected_FLAG": {"APPROVE": 0, "FLAG": 0},
    }
    assert summary["macro_f1"] is None
    assert summary["classes"]["FLAG"]["precision"] is None
    assert summary["classes"]["FLAG"]["recall"] is None
    assert summary["classes"]["FLAG"]["f1"] is None
    assert summary["accuracy"] == 1.0


def test_matrix_reconciles_for_an_all_flag_distribution(
    v2_dataset, v2_manifest
) -> None:
    held_out = _held_out_set(v2_dataset, v2_manifest)
    flag_only = ExampleSet(
        partition="held_out",
        examples=tuple(
            example for example in held_out.examples if example.expected_verdict == "FLAG"
        ),
    )
    script = {
        example.supplier_id: _decision(example.supplier_id, "FLAG")
        for example in flag_only.examples
    }

    report = evaluate_program(ScriptedProgram(script), flag_only, name="flag-only")
    summary = report_summary(report)

    assert report.total == 3
    assert summary["confusion_matrix"] == {
        "expected_APPROVE": {"APPROVE": 0, "FLAG": 0},
        "expected_FLAG": {"APPROVE": 0, "FLAG": 3},
    }
    assert summary["macro_f1"] is None
    assert summary["accuracy"] == 1.0


def test_outcome_records_validated_evidence_and_sources(
    v2_dataset, v2_manifest
) -> None:
    examples = cast(
        ExampleSet, build_v2_example_set(v2_dataset, v2_manifest, "held_out", limit=1)
    )
    rationale = (
        "SQL metrics are stable, FAISS documents are clean, and the graph shows "
        "a clear owner chain."
    )
    findings = [
        "[SQL] on_time_delivery_rate reviewed",
        "[GRAPH] owners are CLEAR",
    ]
    program = ScriptedProgram(
        {"SUP-019": _decision("SUP-019", "APPROVE", rationale=rationale, findings=findings)}
    )

    report = evaluate_program(program, examples, name="observable")
    outcome = report.outcomes[0]

    assert outcome.rationale == rationale
    assert outcome.findings == tuple(findings)
    assert outcome.source_citations == ("sql", "graph")
    assert outcome.source_statuses == (
        ("sql", "ok"),
        ("faiss", "ok"),
        ("graph", "empty"),
    )
    assert outcome.prediction_category is None
    payload = outcome.to_dict()
    assert payload["source_citations"] == {"sql": True, "faiss": False, "graph": True}
    assert payload["source_statuses"] == {"sql": "ok", "faiss": "ok", "graph": "empty"}
    assert payload["rationale"] == rationale
    assert payload["findings"] == findings


def test_citation_presence_is_not_verdict_correctness(
    v2_dataset, v2_manifest
) -> None:
    examples = cast(
        ExampleSet, build_v2_example_set(v2_dataset, v2_manifest, "held_out", limit=1)
    )
    program = ScriptedProgram(
        {
            "SUP-019": _decision(
                "SUP-019",
                "FLAG",
                findings=["[GRAPH] an owner is marked FLAGGED"],
            )
        }
    )

    report = evaluate_program(program, examples, name="cited-but-wrong")

    assert report.outcomes[0].accepted is True
    assert report.outcomes[0].correct is False
    assert "graph" in report.outcomes[0].source_citations


def test_ablation_cases_persist_reasoning_and_interpretation(
    v2_dataset, v2_manifest
) -> None:
    ablation = run_ablation(
        dataset=v2_dataset,
        manifest=v2_manifest,
        program=ScriptedProgram(
            {
                supplier_id: _decision(
                    supplier_id,
                    "APPROVE" if supplier_id in {"SUP-019", "SUP-020", "SUP-021"} else "FLAG",
                )
                for supplier_id in (
                    "SUP-019",
                    "SUP-020",
                    "SUP-021",
                    "SUP-022",
                    "SUP-023",
                    "SUP-024",
                )
            }
        ),
        program_name="observable",
        scenarios=("sql+faiss+graph",),
        partition="held_out",
    )

    payload = ablation.to_dict()
    assert payload["judge_policy_version"] == "module7.metrics.v2"
    interpretation = payload["interpretation"]
    assert isinstance(interpretation, dict)
    assert set(interpretation) == {
        "verdict_correctness",
        "citation_presence",
        "source_necessity",
    }
    scenario = payload["scenarios"][0]
    assert scenario["judge_rejections"] == 0
    case = scenario["cases"][0]
    assert case["supplier_id"] == "SUP-019"
    assert case["rationale"] == SAFE_RATIONALE
    assert case["findings"] == ["[SQL] metrics reviewed"]
    assert case["no_prediction_reason"] is None
    assert case["source_citations"] == {"sql": True, "faiss": False, "graph": False}
    assert case["source_statuses"] == {"sql": "ok", "faiss": "ok", "graph": "empty"}
    assert case["judge_verdict"] == "APPROVE"
