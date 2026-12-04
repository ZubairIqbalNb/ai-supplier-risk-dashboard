"""Source-necessity ablations and repeated evaluation for the v2 benchmark.

Two ablation families are implemented exactly as the manifest declares them:

- cumulative: ``sql`` -> ``sql+faiss`` -> ``sql+faiss+graph``;
- leave-one-out: ``all_minus_graph``, ``all_minus_faiss``, ``all_minus_sql``.

Every scenario keeps all three Signature inputs. A removed source is replaced by
an explicit ``[<SOURCE> ERROR]`` marker, so the prompt format and the
missing-source contract are identical across configurations and the model can see
what it is missing.

Scope
-----
- Uncompiled programs are evaluated on the held-out partition *and* pooled over
  all 24 suppliers, because nothing was trained on either view.
- Compiled programs are evaluated on the held-out partition only: train and dev
  were seen during compilation, so ablating a source afterwards can create a
  distribution shift as well as a missing source.

The held-out partition contains exactly one decisive supplier per source
(SUP-022 graph, SUP-023 FAISS, SUP-024 SQL). Those results are reported as
individual case observations, not as source-necessity statistics.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Final, cast

from supplier_risk.contracts import Partition
from supplier_risk.data.contracts_v2 import SupplierDatasetV2
from supplier_risk.data.generate_v2 import dataset_fingerprint_v2
from supplier_risk.data.manifest_v2 import ManifestV2
from supplier_risk.decision.errors import DecisionError
from supplier_risk.decision.verdict import Verdict, parse_verdict_payload
from supplier_risk.optimization.errors import OptimizationError
from supplier_risk.optimization.evaluation import EvaluationReport, evaluate_program
from supplier_risk.optimization.examples import ExampleSet, LabeledDecisionExample
from supplier_risk.optimization.examples_v2 import (
    ALL_SOURCES_V2,
    V2ExampleSet,
    build_v2_example_set,
    build_v2_pooled_example_set,
)
from supplier_risk.orchestration.result import SourceName

Program = Callable[..., object]

CUMULATIVE_ABLATIONS: Final[tuple[str, ...]] = ("sql", "sql+faiss", "sql+faiss+graph")
LEAVE_ONE_OUT_ABLATIONS: Final[tuple[str, ...]] = (
    "all_minus_graph",
    "all_minus_faiss",
    "all_minus_sql",
)
ALL_ABLATION_SCENARIOS: Final[tuple[str, ...]] = (
    CUMULATIVE_ABLATIONS + LEAVE_ONE_OUT_ABLATIONS
)

SCENARIO_SOURCES: Final[dict[str, tuple[SourceName, ...]]] = {
    "sql": ("sql",),
    "sql+faiss": ("sql", "faiss"),
    "sql+faiss+graph": ("sql", "faiss", "graph"),
    "all_minus_graph": ("sql", "faiss"),
    "all_minus_faiss": ("sql", "graph"),
    "all_minus_sql": ("faiss", "graph"),
}

DECISIVE_HELD_OUT_CASES: Final[tuple[tuple[str, str], ...]] = (
    ("SUP-022", "graph"),
    ("SUP-023", "faiss"),
    ("SUP-024", "sql"),
)

DECISIVE_CASE_EXPECTATIONS: Final[dict[str, dict[str, str]]] = {
    "SUP-022": {
        "sql": "FLAG expected to be missed",
        "sql+faiss": "FLAG expected to be missed",
        "sql+faiss+graph": "FLAG expected",
    },
    "SUP-023": {
        "sql": "FLAG expected to be missed",
        "sql+faiss": "FLAG expected",
    },
    "SUP-024": {
        "sql": "FLAG expected",
    },
}

BENCHMARK_LIMITATIONS: Final[tuple[str, ...]] = (
    (
        "This is a small, deterministic synthetic benchmark, not evidence of "
        "real-world generalization."
    ),
    (
        "Remote model/API results may vary; record the model, prompt, optimizer, "
        "and run configuration."
    ),
    (
        "Ablations of compiled programs may be distribution-shifted because "
        "compilation saw all three sources."
    ),
    (
        "Each source has exactly one decisive held-out supplier, so held-out "
        "source necessity is a per-case observation, not a statistic."
    ),
)


@dataclass(frozen=True, slots=True)
class ScenarioCase:
    """One supplier's outcome under one source configuration."""

    supplier_id: str
    expected_verdict: Verdict
    predicted_verdict: Verdict | None
    accepted: bool
    correct: bool


@dataclass(frozen=True, slots=True)
class ScenarioResult:
    """One ablation scenario's report plus per-supplier outcomes."""

    scenario: str
    sources: tuple[SourceName, ...]
    partition: str
    report: EvaluationReport
    cases: tuple[ScenarioCase, ...]

    def case(self, supplier_id: str) -> ScenarioCase:
        for case in self.cases:
            if case.supplier_id == supplier_id:
                return case
        raise KeyError(supplier_id)

    def to_dict(self) -> dict[str, object]:
        return {
            "scenario": self.scenario,
            "sources": list(self.sources),
            "partition": self.partition,
            **report_summary(self.report),
            "cases": [
                {
                    "supplier_id": case.supplier_id,
                    "expected_verdict": case.expected_verdict,
                    "predicted_verdict": case.predicted_verdict,
                    "accepted": case.accepted,
                    "correct": case.correct,
                }
                for case in self.cases
            ],
        }


@dataclass(frozen=True, slots=True)
class AblationReport:
    """All scenarios for one program, with decisive-case observations."""

    program_name: str
    partition: str
    manifest_version: str
    label_policy: str
    dataset_fingerprint: str
    scenarios: tuple[ScenarioResult, ...]
    decisive_cases: dict[str, dict[str, str | None]]
    limitations: tuple[str, ...]

    def scenario(self, name: str) -> ScenarioResult:
        for result in self.scenarios:
            if result.scenario == name:
                return result
        raise KeyError(name)

    def to_dict(self) -> dict[str, object]:
        return {
            "program": self.program_name,
            "partition": self.partition,
            "manifest_version": self.manifest_version,
            "label_policy": self.label_policy,
            "dataset_fingerprint": self.dataset_fingerprint,
            "scenarios": [scenario.to_dict() for scenario in self.scenarios],
            "decisive_case_observations": self.decisive_cases,
            "decisive_case_counts_in_held_out": {
                "graph": 1,
                "faiss": 1,
                "sql": 1,
            },
            "limitations": list(self.limitations),
        }


def _outcome_cases(report: EvaluationReport) -> tuple[ScenarioCase, ...]:
    return tuple(
        ScenarioCase(
            supplier_id=outcome.supplier_id,
            expected_verdict=outcome.expected_verdict,
            predicted_verdict=outcome.predicted_verdict,
            accepted=outcome.accepted,
            correct=outcome.correct,
        )
        for outcome in report.outcomes
    )


def _evaluate(
    program: Program, example_set: ExampleSet | V2ExampleSet, *, name: str
) -> EvaluationReport:
    # ``V2ExampleSet`` satisfies the fields ``evaluate_program`` reads
    # (``partition`` and ``examples``); the cast documents that duck-typed reuse.
    return evaluate_program(program, cast(ExampleSet, example_set), name=name)


def _evaluate_pooled(
    program: Program, example_set: object, *, name: str
) -> EvaluationReport:
    return evaluate_program(program, cast(ExampleSet, example_set), name=name)


def run_ablation(
    *,
    dataset: SupplierDatasetV2,
    manifest: ManifestV2,
    program: Program,
    program_name: str,
    scenarios: Sequence[str] = ALL_ABLATION_SCENARIOS,
    partition: str = "held_out",
    pooled: bool = False,
) -> AblationReport:
    """Evaluate ``program`` under every requested source configuration.

    Args:
        dataset: The validated v2 dataset.
        manifest: The validated manifest (gold labels and metadata).
        program: A callable invoked as ``program(sql_context=..., faiss_context=...,
            graph_context=...)``.
        program_name: Label recorded in the report.
        scenarios: Scenario names; defaults to the cumulative plus leave-one-out
            families declared by the manifest.
        partition: ``"held_out"`` only for compiled programs; ``"pooled"`` is
            produced through ``pooled=True`` for uncompiled ones.
        pooled: Also evaluate all 24 suppliers for every scenario.

    Raises:
        OptimizationError: if ``partition`` is not a canonical partition or a
            scenario name is unknown.
    """
    if partition not in ("train", "dev", "held_out"):
        raise OptimizationError(
            f"unknown partition {partition!r}; expected train, dev, or held_out"
        )
    results: list[ScenarioResult] = []
    for scenario in scenarios:
        if scenario not in SCENARIO_SOURCES:
            raise OptimizationError(f"unknown ablation scenario {scenario!r}")
        sources = SCENARIO_SOURCES[scenario]
        example_set = build_v2_example_set(
            dataset,
            manifest,
            cast(Partition, partition),
            sources=sources,
            scenario=scenario,
        )
        report = _evaluate(program, example_set, name=f"{program_name}:{scenario}")
        results.append(
            ScenarioResult(
                scenario=scenario,
                sources=sources,
                partition=partition,
                report=report,
                cases=_outcome_cases(report),
            )
        )

    if pooled:
        pooled_example_set = build_v2_pooled_example_set(
            dataset,
            manifest,
            sources=ALL_SOURCES_V2,
            scenario="pooled",
        )
        report = _evaluate_pooled(
            program, pooled_example_set, name=f"{program_name}:pooled"
        )
        results.append(
            ScenarioResult(
                scenario="pooled",
                sources=ALL_SOURCES_V2,
                partition="pooled",
                report=report,
                cases=_outcome_cases(report),
            )
        )

    decisive: dict[str, dict[str, str | None]] = {}
    for supplier_id, source in DECISIVE_HELD_OUT_CASES:
        observations: dict[str, str | None] = {
            "decisive_source": source,
            "manifest_expectation": DECISIVE_CASE_EXPECTATIONS[supplier_id].get(
                "sql+faiss+graph", "see manifest"
            ),
        }
        for result in results:
            if result.partition != "held_out":
                continue
            try:
                case = result.case(supplier_id)
            except KeyError:
                continue
            observations[result.scenario] = case.predicted_verdict
        decisive[supplier_id] = observations

    return AblationReport(
        program_name=program_name,
        partition=partition,
        manifest_version=manifest.manifest_version,
        label_policy=manifest.label_policy,
        dataset_fingerprint=dataset_fingerprint_v2(dataset),
        scenarios=tuple(results),
        decisive_cases=decisive,
        limitations=BENCHMARK_LIMITATIONS,
    )


def report_summary(report: EvaluationReport) -> dict[str, object]:
    """Return an auditable metric summary, including the accuracy fraction.

    Per-class precision/recall/F1 keep their undefined values as ``None``, and
    macro-F1 is ``None`` when either class F1 is undefined.
    """
    approve = report.approve
    flag = report.flag
    return {
        "total": report.total,
        "correct": report.correct,
        "incorrect": report.incorrect,
        "accuracy": report.accuracy,
        "accuracy_numerator": report.correct,
        "accuracy_denominator": report.total,
        "structurally_valid": report.structurally_valid,
        "invalid": report.invalid,
        "judge_rejections": report.judge_rejections,
        "macro_f1": report.macro_f1,
        "confusion_matrix": {
            "expected_APPROVE": {
                "APPROVE": approve.true_positives,
                "FLAG": approve.false_negatives,
            },
            "expected_FLAG": {
                "APPROVE": flag.false_positives,
                "FLAG": flag.true_positives,
            },
        },
        "classes": {
            "APPROVE": approve.to_dict(),
            "FLAG": flag.to_dict(),
        },
    }


@dataclass(frozen=True, slots=True)
class SupplierStability:
    """Per-supplier verdict and evidence stability across repeated runs."""

    supplier_id: str
    verdicts: tuple[Verdict | None, ...]
    verdict_stable: bool
    evidence_stable: bool


@dataclass(frozen=True, slots=True)
class StabilityReport:
    """Verdict stability and evidence/reasoning stability, reported separately."""

    runs: int
    suppliers: tuple[SupplierStability, ...]

    @property
    def verdict_stable(self) -> bool:
        return all(item.verdict_stable for item in self.suppliers)

    @property
    def evidence_stable(self) -> bool:
        return all(item.evidence_stable for item in self.suppliers)

    def to_dict(self) -> dict[str, object]:
        return {
            "runs": self.runs,
            "verdict_stable": self.verdict_stable,
            "evidence_stable": self.evidence_stable,
            "suppliers": [
                {
                    "supplier_id": item.supplier_id,
                    "verdicts": list(item.verdicts),
                    "verdict_stable": item.verdict_stable,
                    "evidence_stable": item.evidence_stable,
                }
                for item in self.suppliers
            ],
        }


def _run_once(
    program: Program, example: LabeledDecisionExample
) -> tuple[Verdict | None, tuple[str, tuple[str, ...], tuple[str, ...]] | None]:
    retrieval = example.retrieval
    try:
        payload = program(
            sql_context=retrieval.sql.context,
            faiss_context=retrieval.faiss.context,
            graph_context=retrieval.graph.context,
        )
    except Exception:  # noqa: BLE001 - a failed call is an unstable observation
        return None, None
    try:
        verdict = parse_verdict_payload(payload)
    except DecisionError:
        return None, None
    return verdict.verdict, (
        verdict.rationale,
        verdict.findings,
        verdict.missing_evidence,
    )


def run_stability(
    *,
    program: Program,
    example_set: V2ExampleSet,
    runs: int = 3,
) -> StabilityReport:
    """Run the same held-out evaluation repeatedly, separating two stabilities.

    A stable verdict does not imply stable evidence: the verdict is compared on
    its own, and the rationale, findings, and missing-evidence list are compared
    separately.
    """
    if runs < 2:
        raise OptimizationError("stability requires at least two runs")
    suppliers: list[SupplierStability] = []
    for example in example_set.examples:
        verdicts: list[Verdict | None] = []
        evidence: list[tuple[str, tuple[str, ...], tuple[str, ...]] | None] = []
        for _ in range(runs):
            verdict, payload = _run_once(program, example)
            verdicts.append(verdict)
            evidence.append(payload)
        suppliers.append(
            SupplierStability(
                supplier_id=example.supplier_id,
                verdicts=tuple(verdicts),
                verdict_stable=len(set(verdicts)) == 1,
                evidence_stable=all(item == evidence[0] for item in evidence),
            )
        )
    return StabilityReport(runs=runs, suppliers=tuple(suppliers))
