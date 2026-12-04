"""Source-necessity ablations, metric reporting, and stability tests for v2.

The decision system used here is a deterministic, rule-based stand-in that reads
the rendered contexts. It exercises the ablation plumbing, the judge-backed
metric, and the reporting contract without making a model call.
"""

from __future__ import annotations

import re
from typing import cast

import pytest

from supplier_risk.optimization.ablation_v2 import (
    ALL_ABLATION_SCENARIOS,
    CUMULATIVE_ABLATIONS,
    DECISIVE_HELD_OUT_CASES,
    LEAVE_ONE_OUT_ABLATIONS,
    SCENARIO_SOURCES,
    report_summary,
    run_ablation,
    run_stability,
)
from supplier_risk.optimization.errors import OptimizationError
from supplier_risk.optimization.evaluation import evaluate_program
from supplier_risk.optimization.examples import ExampleSet
from supplier_risk.optimization.examples_v2 import (
    build_v2_example_set,
    build_v2_partition_examples,
)
from supplier_risk.orchestration.result import SOURCE_ORDER


class EvidenceOracle:
    """Deterministic stand-in decision system driven by visible evidence."""

    def __call__(
        self, *, sql_context: str, faiss_context: str, graph_context: str
    ) -> dict[str, object]:
        contexts = {
            "sql": sql_context,
            "faiss": faiss_context,
            "graph": graph_context,
        }
        missing = [
            f"{name} source not available"
            for name in SOURCE_ORDER
            if f"[{name.upper()} ERROR]" in contexts[name]
        ]
        supplier_id = ""
        for name in ("faiss", "sql", "graph"):
            match = re.search(r"supplier=(SUP-\d{3})", contexts[name])
            if match is not None:
                supplier_id = match.group(1)
                break

        flagged = (
            "[GRAPH ERROR]" not in graph_context
            and "risk_status=FLAGGED" in graph_context
        )
        high = 0
        if "[FAISS ERROR]" not in faiss_context:
            match = re.search(r"complaint_severity_counts high=(\d+)", faiss_context)
            high = int(match.group(1)) if match is not None else 0
        breach = False
        if "[SQL ERROR]" not in sql_context:
            defect = re.search(r"defect_rate=([0-9.]+)", sql_context)
            on_time = re.search(r"on_time_delivery_rate=([0-9.]+)", sql_context)
            assert defect is not None and on_time is not None
            breach = float(defect.group(1)) > 0.02 or float(on_time.group(1)) < 0.85

        verdict = "FLAG" if (flagged or high >= 2 or breach) else "APPROVE"
        return {
            "supplier_id": supplier_id,
            "verdict": verdict,
            "rationale": "Deterministic test decision derived from the visible evidence.",
            "findings": ["Reviewed the supplied evidence contexts."],
            "missing_evidence": missing,
        }


class UnstableEvidenceOracle(EvidenceOracle):
    """Keeps the verdict fixed while changing the rationale on every call."""

    def __init__(self) -> None:
        self.run = 0

    def __call__(self, **kwargs: str) -> dict[str, object]:
        self.run += 1
        payload = super().__call__(**kwargs)
        payload["rationale"] = (
            f"Evidence run {self.run} produced this deterministic decision text."
        )
        return payload


@pytest.fixture(scope="module")
def oracle_program() -> EvidenceOracle:
    return EvidenceOracle()


@pytest.fixture(scope="module")
def uncompiled_ablation(v2_dataset, v2_manifest, oracle_program):
    return run_ablation(
        dataset=v2_dataset,
        manifest=v2_manifest,
        program=oracle_program,
        program_name="oracle-uncompiled",
        scenarios=ALL_ABLATION_SCENARIOS,
        partition="held_out",
        pooled=True,
    )


@pytest.fixture(scope="module")
def compiled_scope_ablation(v2_dataset, v2_manifest, oracle_program):
    return run_ablation(
        dataset=v2_dataset,
        manifest=v2_manifest,
        program=oracle_program,
        program_name="oracle-compiled",
        scenarios=CUMULATIVE_ABLATIONS,
        partition="held_out",
        pooled=False,
    )


def test_scenario_orders_match_the_manifest(v2_manifest) -> None:
    contract = v2_manifest.evaluation_contract
    assert tuple(contract.ablation_order) == CUMULATIVE_ABLATIONS
    assert tuple(contract.leave_one_out) == LEAVE_ONE_OUT_ABLATIONS
    assert CUMULATIVE_ABLATIONS + LEAVE_ONE_OUT_ABLATIONS == ALL_ABLATION_SCENARIOS


def test_leave_one_out_source_sets() -> None:
    assert SCENARIO_SOURCES["all_minus_graph"] == ("sql", "faiss")
    assert SCENARIO_SOURCES["all_minus_graph"] == SCENARIO_SOURCES["sql+faiss"]
    assert SCENARIO_SOURCES["all_minus_faiss"] == ("sql", "graph")
    assert SCENARIO_SOURCES["all_minus_sql"] == ("faiss", "graph")


def test_supplier_022_graph_is_decisive(uncompiled_ablation) -> None:
    assert (
        uncompiled_ablation.scenario("sql").case("SUP-022").predicted_verdict
        == "APPROVE"
    )
    assert (
        uncompiled_ablation.scenario("sql+faiss").case("SUP-022").predicted_verdict
        == "APPROVE"
    )
    assert (
        uncompiled_ablation.scenario("sql+faiss+graph").case("SUP-022").predicted_verdict
        == "FLAG"
    )
    assert uncompiled_ablation.decisive_cases["SUP-022"]["sql+faiss+graph"] == "FLAG"


def test_supplier_023_faiss_is_decisive(uncompiled_ablation) -> None:
    assert (
        uncompiled_ablation.scenario("sql").case("SUP-023").predicted_verdict
        == "APPROVE"
    )
    assert (
        uncompiled_ablation.scenario("sql+faiss").case("SUP-023").predicted_verdict
        == "FLAG"
    )
    assert uncompiled_ablation.decisive_cases["SUP-023"]["sql+faiss"] == "FLAG"


def test_supplier_024_sql_is_decisive(uncompiled_ablation) -> None:
    assert (
        uncompiled_ablation.scenario("sql").case("SUP-024").predicted_verdict == "FLAG"
    )
    assert uncompiled_ablation.decisive_cases["SUP-024"]["sql"] == "FLAG"


def test_pooled_report_covers_all_24(uncompiled_ablation) -> None:
    pooled = uncompiled_ablation.scenario("pooled")
    assert pooled.partition == "pooled"
    assert pooled.report.total == 24
    assert len(pooled.cases) == 24


def test_compiled_scope_has_no_pooled_report(compiled_scope_ablation) -> None:
    assert compiled_scope_ablation.partition == "held_out"
    assert all(item.partition == "held_out" for item in compiled_scope_ablation.scenarios)
    assert "pooled" not in [item.scenario for item in compiled_scope_ablation.scenarios]


def test_report_metrics_are_auditable(uncompiled_ablation) -> None:
    summary = report_summary(
        uncompiled_ablation.scenario("sql+faiss+graph").report
    )
    assert summary["accuracy_denominator"] == 6
    assert summary["accuracy_numerator"] == 6
    assert summary["accuracy"] == 1.0
    assert summary["macro_f1"] == 1.0
    matrix = summary["confusion_matrix"]
    assert isinstance(matrix, dict)
    assert matrix["expected_APPROVE"] == {"APPROVE": 3, "FLAG": 0}
    assert matrix["expected_FLAG"] == {"APPROVE": 0, "FLAG": 3}
    classes = summary["classes"]
    assert isinstance(classes, dict)
    assert classes["APPROVE"]["support"] == 3
    assert classes["FLAG"]["support"] == 3


def test_macro_f1_is_null_when_a_class_is_undefined(
    v2_dataset, v2_manifest, oracle_program
) -> None:
    single = build_v2_example_set(v2_dataset, v2_manifest, "held_out", limit=1)
    report = evaluate_program(
        oracle_program, cast(ExampleSet, single), name="single-class"
    )
    summary = report_summary(report)
    assert summary["total"] == 1
    assert summary["macro_f1"] is None
    classes = summary["classes"]
    assert isinstance(classes, dict)
    assert classes["FLAG"]["precision"] is None
    assert classes["FLAG"]["recall"] is None
    assert classes["FLAG"]["f1"] is None


def test_stable_program_is_stable_on_both_dimensions(
    v2_dataset, v2_manifest, oracle_program
) -> None:
    example_set = build_v2_example_set(v2_dataset, v2_manifest, "held_out")
    report = run_stability(program=oracle_program, example_set=example_set, runs=3)
    assert report.runs == 3
    assert len(report.suppliers) == 6
    assert report.verdict_stable is True
    assert report.evidence_stable is True


def test_unstable_evidence_is_reported_separately(v2_dataset, v2_manifest) -> None:
    example_set = build_v2_example_set(v2_dataset, v2_manifest, "held_out")
    report = run_stability(
        program=UnstableEvidenceOracle(), example_set=example_set, runs=3
    )
    assert report.verdict_stable is True
    assert report.evidence_stable is False
    payload = report.to_dict()
    assert payload["verdict_stable"] is True
    assert payload["evidence_stable"] is False


def test_unknown_scenario_and_partition_are_rejected(
    v2_dataset, v2_manifest, oracle_program
) -> None:
    with pytest.raises(OptimizationError):
        run_ablation(
            dataset=v2_dataset,
            manifest=v2_manifest,
            program=oracle_program,
            program_name="bad",
            scenarios=("sql", "nope"),
        )
    with pytest.raises(OptimizationError):
        run_ablation(
            dataset=v2_dataset,
            manifest=v2_manifest,
            program=oracle_program,
            program_name="bad",
            scenarios=("sql",),
            partition="validation",
        )


def test_stability_requires_at_least_two_runs(v2_dataset, v2_manifest) -> None:
    example_set = build_v2_example_set(v2_dataset, v2_manifest, "held_out")
    with pytest.raises(OptimizationError):
        run_stability(program=EvidenceOracle(), example_set=example_set, runs=1)


def test_partitions_are_isolated(v2_dataset, v2_manifest) -> None:
    example_sets = build_v2_partition_examples(v2_dataset, v2_manifest)
    train_ids = set(example_sets["train"].supplier_ids)
    dev_ids = set(example_sets["dev"].supplier_ids)
    held_out_ids = set(example_sets["held_out"].supplier_ids)

    assert train_ids == set(v2_manifest.supplier_ids_for("train"))
    assert len(train_ids) == 14
    assert not train_ids & held_out_ids
    assert not dev_ids & held_out_ids
    assert held_out_ids == set(v2_manifest.supplier_ids_for("held_out"))


def test_decisive_case_counts_are_documented(v2_manifest, uncompiled_ablation) -> None:
    assert v2_manifest.evaluation_contract.ablation_scope.decisive_case_counts_in_held_out == {
        "graph": 1,
        "faiss": 1,
        "sql": 1,
    }
    assert len(DECISIVE_HELD_OUT_CASES) == 3
    payload = uncompiled_ablation.to_dict()
    assert payload["decisive_case_counts_in_held_out"] == {
        "graph": 1,
        "faiss": 1,
        "sql": 1,
    }
    limitations = payload["limitations"]
    assert isinstance(limitations, list)
    assert any("distribution-shifted" in item for item in limitations)
