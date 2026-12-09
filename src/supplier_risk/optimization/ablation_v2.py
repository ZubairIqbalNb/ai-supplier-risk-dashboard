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
from typing import Final, Literal, cast

from supplier_risk.contracts import Partition
from supplier_risk.data.contracts_v2 import SupplierDatasetV2
from supplier_risk.data.generate_v2 import dataset_fingerprint_v2
from supplier_risk.data.manifest_v2 import ManifestV2
from supplier_risk.decision.errors import DecisionError, sanitize_error_message
from supplier_risk.decision.judge import METRIC_POLICY_VERSION, judge_verdict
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
    """One supplier's outcome under one source configuration.

    ``correct`` is verdict correctness only. ``source_citations`` records which
    source tags appear in the validated findings/rationale; it is citation
    presence, not evidence that the source caused the verdict.
    """

    supplier_id: str
    expected_verdict: Verdict
    predicted_verdict: Verdict | None
    accepted: bool
    correct: bool
    judge_verdict: Verdict | None = None
    structurally_valid: bool = True
    triggered_rules: tuple[str, ...] = ()
    judge_reasons: tuple[str, ...] = ()
    no_prediction_reason: str | None = None
    rationale: str | None = None
    findings: tuple[str, ...] = ()
    missing_evidence: tuple[str, ...] = ()
    source_citations: tuple[str, ...] = ()
    source_statuses: tuple[tuple[str, str], ...] = ()

    def to_dict(self) -> dict[str, object]:
        statuses = dict(self.source_statuses)
        citations = set(self.source_citations)
        return {
            "supplier_id": self.supplier_id,
            "expected_verdict": self.expected_verdict,
            "predicted_verdict": self.predicted_verdict,
            "judge_verdict": self.judge_verdict,
            "structurally_valid": self.structurally_valid,
            "accepted": self.accepted,
            "correct": self.correct,
            "no_prediction_reason": self.no_prediction_reason,
            "triggered_rules": list(self.triggered_rules),
            "judge_reasons": list(self.judge_reasons),
            "rationale": self.rationale,
            "findings": list(self.findings),
            "missing_evidence": list(self.missing_evidence),
            "source_citations": {
                name: name in citations for name in ("sql", "faiss", "graph")
            },
            "source_statuses": {
                name: statuses.get(name) for name in ("sql", "faiss", "graph")
            },
        }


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
            "cases": [case.to_dict() for case in self.cases],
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
            "judge_policy_version": METRIC_POLICY_VERSION,
            "dataset_fingerprint": self.dataset_fingerprint,
            "scenarios": [scenario.to_dict() for scenario in self.scenarios],
            "decisive_case_observations": self.decisive_cases,
            "decisive_case_counts_in_held_out": {
                "graph": 1,
                "faiss": 1,
                "sql": 1,
            },
            "interpretation": {
                "verdict_correctness": (
                    "correct compares the accepted, judge-validated verdict with the "
                    "gold label"
                ),
                "citation_presence": (
                    "source_citations records whether a [SQL]/[FAISS]/[GRAPH] tag "
                    "appears in the validated findings or rationale; it is not proof "
                    "that the source was used"
                ),
                "source_necessity": (
                    "an accuracy change under ablation is not by itself evidence of "
                    "source necessity or causal contribution"
                ),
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
            judge_verdict=outcome.judge_verdict,
            structurally_valid=outcome.structurally_valid,
            triggered_rules=outcome.triggered_rules,
            judge_reasons=outcome.judge_reasons,
            no_prediction_reason=outcome.prediction_category,
            rationale=outcome.rationale,
            findings=outcome.findings,
            missing_evidence=outcome.missing_evidence,
            source_citations=outcome.source_citations,
            source_statuses=outcome.source_statuses,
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

    The confusion matrix counts **accepted predictions only**. A rejected or
    invalid prediction is not forced into a matrix cell; it appears in
    ``no_prediction`` and in exactly one of ``judge_rejections``,
    ``invalid_outputs``, or ``model_failures``.

    Per-class precision/recall/F1 keep their undefined values as ``None``, and
    macro-F1 is ``None`` when either class F1 is undefined.
    """
    approve = report.approve
    flag = report.flag
    matrix: dict[str, dict[str, int]] = {
        "expected_APPROVE": {"APPROVE": 0, "FLAG": 0},
        "expected_FLAG": {"APPROVE": 0, "FLAG": 0},
    }
    no_prediction_by_expected = {"APPROVE": 0, "FLAG": 0}
    for outcome in report.outcomes:
        row = f"expected_{outcome.expected_verdict}"
        if not outcome.accepted:
            no_prediction_by_expected[outcome.expected_verdict] += 1
            continue
        predicted = outcome.predicted_verdict
        if predicted is None:  # pragma: no cover - accepted implies a verdict
            raise ValueError(
                f"{outcome.supplier_id} was accepted without a validated verdict"
            )
        matrix[row][predicted] += 1

    if sum(sum(row.values()) for row in matrix.values()) != report.accepted:
        raise ValueError(
            "confusion matrix does not reconcile with the accepted prediction count"
        )

    return {
        "total": report.total,
        "correct": report.correct,
        "incorrect": report.incorrect,
        "accuracy": report.accuracy,
        "accuracy_numerator": report.correct,
        "accuracy_denominator": report.total,
        "structurally_valid": report.structurally_valid,
        "invalid": report.invalid,
        "accepted_predictions": report.accepted,
        "no_prediction": report.no_prediction,
        "no_prediction_by_expected": no_prediction_by_expected,
        "judge_rejections": report.judge_rejections,
        "invalid_outputs": report.invalid_outputs,
        "model_failures": report.model_failures,
        "unclassified_no_prediction": report.unclassified_no_prediction,
        "macro_f1": report.macro_f1,
        "confusion_matrix": matrix,
        "classes": {
            "APPROVE": approve.to_dict(),
            "FLAG": flag.to_dict(),
        },
    }


RunOutcome = Literal["accepted", "judge_rejected", "invalid_output", "model_failure"]


@dataclass(frozen=True, slots=True)
class StabilityRun:
    """One stability run's classified outcome.

    A failed call, an invalid payload, a judge rejection, and an accepted verdict
    are four different observations. Collapsing them into ``None`` is what made a
    program that failed every run look stable.
    """

    outcome: RunOutcome
    verdict: Verdict | None = None
    rationale: str | None = None
    findings: tuple[str, ...] = ()
    missing_evidence: tuple[str, ...] = ()
    triggered_rules: tuple[str, ...] = ()
    reason: str | None = None

    def evidence_signature(
        self,
    ) -> tuple[str, tuple[str, ...], tuple[str, ...]] | None:
        """Return comparable evidence, or ``None`` when none is available."""
        if self.rationale is None or not self.findings:
            return None
        return (self.rationale, self.findings, self.missing_evidence)


@dataclass(frozen=True, slots=True)
class SupplierStability:
    """Per-supplier execution and stability across repeated runs.

    Stability is computed only over accepted verdicts. ``verdict_stable`` and
    ``evidence_stable`` are ``None`` when fewer than two accepted runs exist, so
    a supplier can never be reported stable because every run failed.
    """

    supplier_id: str
    runs: int
    successful_calls: int
    accepted_runs: int
    failed_calls: int
    invalid_outputs: int
    judge_rejections: int
    verdicts: tuple[Verdict, ...]
    verdict_stable: bool | None
    evidence_stable: bool | None
    evaluable: bool
    complete: bool

    @property
    def partial(self) -> bool:
        """True when at least one run did not produce an accepted verdict."""
        return not self.complete

    def to_dict(self) -> dict[str, object]:
        return {
            "supplier_id": self.supplier_id,
            "runs": self.runs,
            "successful_calls": self.successful_calls,
            "accepted_runs": self.accepted_runs,
            "failed_calls": self.failed_calls,
            "invalid_outputs": self.invalid_outputs,
            "judge_rejections": self.judge_rejections,
            "verdicts": list(self.verdicts),
            "verdict_stable": self.verdict_stable,
            "evidence_stable": self.evidence_stable,
            "evaluable": self.evaluable,
            "unevaluable": not self.evaluable,
            "complete": self.complete,
            "partial": self.partial,
        }


def _aggregate_stability(values: Sequence[bool | None]) -> bool | None:
    """Return True/False only when every supplier's value is known."""
    if not values:
        return None
    if any(value is None for value in values):
        return None
    return all(values)


@dataclass(frozen=True, slots=True)
class StabilityReport:
    """Execution-aware stability, with verdict and evidence kept separate."""

    runs: int
    suppliers: tuple[SupplierStability, ...]

    @property
    def verdict_stable(self) -> bool | None:
        return _aggregate_stability([item.verdict_stable for item in self.suppliers])

    @property
    def evidence_stable(self) -> bool | None:
        return _aggregate_stability([item.evidence_stable for item in self.suppliers])

    @property
    def complete(self) -> bool:
        return all(item.complete for item in self.suppliers)

    @property
    def evaluable_suppliers(self) -> int:
        return sum(1 for item in self.suppliers if item.evaluable)

    @property
    def accepted_runs(self) -> int:
        return sum(item.accepted_runs for item in self.suppliers)

    @property
    def failed_calls(self) -> int:
        return sum(item.failed_calls for item in self.suppliers)

    @property
    def invalid_outputs(self) -> int:
        return sum(item.invalid_outputs for item in self.suppliers)

    @property
    def judge_rejections(self) -> int:
        return sum(item.judge_rejections for item in self.suppliers)

    def to_dict(self) -> dict[str, object]:
        return {
            "runs": self.runs,
            "verdict_stable": self.verdict_stable,
            "evidence_stable": self.evidence_stable,
            "complete": self.complete,
            "evaluable_suppliers": self.evaluable_suppliers,
            "accepted_runs": self.accepted_runs,
            "failed_calls": self.failed_calls,
            "invalid_outputs": self.invalid_outputs,
            "judge_rejections": self.judge_rejections,
            "suppliers": [item.to_dict() for item in self.suppliers],
        }


def _run_once(program: Program, example: LabeledDecisionExample) -> StabilityRun:
    """Run one example once and classify the outcome without losing the reason."""
    retrieval = example.retrieval
    try:
        payload = program(
            sql_context=retrieval.sql.context,
            faiss_context=retrieval.faiss.context,
            graph_context=retrieval.graph.context,
        )
    except Exception as error:  # noqa: BLE001 - a failed call is an observation
        return StabilityRun(
            "model_failure",
            reason=f"{type(error).__name__}: {sanitize_error_message(str(error))}",
        )
    try:
        verdict = parse_verdict_payload(payload)
    except DecisionError as error:
        return StabilityRun("invalid_output", reason=sanitize_error_message(str(error)))

    judgment = judge_verdict(
        verdict, retrieval, requested_supplier_id=example.supplier_id
    )
    if not judgment.passed:
        return StabilityRun(
            "judge_rejected",
            verdict=verdict.verdict,
            triggered_rules=tuple(str(rule) for rule in judgment.triggered_rules),
            reason="; ".join(judgment.reasons) or None,
        )
    return StabilityRun(
        "accepted",
        verdict=verdict.verdict,
        rationale=verdict.rationale,
        findings=verdict.findings,
        missing_evidence=verdict.missing_evidence,
    )


def run_stability(
    *,
    program: Program,
    example_set: V2ExampleSet,
    runs: int = 3,
) -> StabilityReport:
    """Run the same held-out evaluation repeatedly, separating the observations.

    A stable verdict does not imply stable evidence, and neither is inferred from
    failed or rejected runs. Stability is computed only over accepted verdicts;
    when fewer than two accepted runs exist the result is ``None`` and the
    supplier is reported with its failure/invalid/rejection counts.
    """
    if runs < 2:
        raise OptimizationError("stability requires at least two runs")
    suppliers: list[SupplierStability] = []
    for example in example_set.examples:
        observations = [_run_once(program, example) for _ in range(runs)]
        accepted = [item for item in observations if item.outcome == "accepted"]
        verdicts = tuple(
            cast(Verdict, item.verdict) for item in accepted if item.verdict is not None
        )
        signatures = [item.evidence_signature() for item in accepted]
        comparable = [item for item in signatures if item is not None]
        verdict_stable: bool | None
        if len(verdicts) < 2:
            verdict_stable = None
        else:
            verdict_stable = len(set(verdicts)) == 1
        evidence_stable: bool | None
        if len(comparable) < 2 or len(comparable) != len(signatures):
            evidence_stable = None
        else:
            evidence_stable = all(item == comparable[0] for item in comparable)
        suppliers.append(
            SupplierStability(
                supplier_id=example.supplier_id,
                runs=runs,
                successful_calls=sum(
                    1 for item in observations if item.outcome != "model_failure"
                ),
                accepted_runs=len(accepted),
                failed_calls=sum(
                    1 for item in observations if item.outcome == "model_failure"
                ),
                invalid_outputs=sum(
                    1 for item in observations if item.outcome == "invalid_output"
                ),
                judge_rejections=sum(
                    1 for item in observations if item.outcome == "judge_rejected"
                ),
                verdicts=verdicts,
                verdict_stable=verdict_stable,
                evidence_stable=evidence_stable,
                evaluable=bool(accepted),
                complete=len(accepted) == runs,
            )
        )
    return StabilityReport(runs=runs, suppliers=tuple(suppliers))
