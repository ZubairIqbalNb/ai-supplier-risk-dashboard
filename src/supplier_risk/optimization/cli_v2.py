"""Command-line interface for the Module 7 v2 benchmark.

Subcommands::

    python -m supplier_risk.optimization.cli_v2 validate-manifest
    python -m supplier_risk.optimization.cli_v2 generate
    python -m supplier_risk.optimization.cli_v2 validate-labels
    python -m supplier_risk.optimization.cli_v2 ingest-graph
    python -m supplier_risk.optimization.cli_v2 evaluate --mode both

``validate-manifest``, ``generate``, and ``validate-labels`` are offline: they
make no model or database call. ``evaluate`` uses the real Module 6 student, the
real ``dspy.BootstrapFewShot`` optimizer, and the real judge-backed metric, and
records the model, prompt, optimizer, run, dataset, and manifest identity with
the results.

Scope follows the manifest: the uncompiled program is evaluated on ``held_out``
and pooled over all 24 suppliers; the compiled program is evaluated on
``held_out`` only, because train and dev were seen during compilation.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Final, cast

import dspy

from supplier_risk.config import ConfigError, load_language_model_settings
from supplier_risk.data.contracts_v2 import DatasetV2ValidationError, SupplierDatasetV2
from supplier_risk.data.generate_v2 import (
    DEFAULT_OUTPUT_V2,
    DEFAULT_SEED_V2,
    build_v2_dataset,
    dataset_fingerprint_v2,
    load_dataset_v2,
    write_dataset_v2,
)
from supplier_risk.data.manifest_v2 import (
    DEFAULT_MANIFEST_PATH,
    ManifestV2,
    load_manifest,
    manifest_fingerprint,
)
from supplier_risk.decision.judge import METRIC_POLICY_VERSION
from supplier_risk.decision.lm import RoleLanguageModels, build_role_language_models
from supplier_risk.decision.module import VerdictGenerator
from supplier_risk.graph.ingest_v2 import main as graph_ingest_main
from supplier_risk.optimization.ablation_v2 import (
    ALL_ABLATION_SCENARIOS,
    BENCHMARK_LIMITATIONS,
    AblationReport,
    StabilityReport,
    report_summary,
    run_ablation,
    run_stability,
)
from supplier_risk.optimization.errors import OptimizationError
from supplier_risk.optimization.evaluation import EvaluationReport, evaluate_program
from supplier_risk.optimization.examples import ExampleSet
from supplier_risk.optimization.examples_v2 import (
    SIGNATURE_INPUTS_V2,
    V2ExampleSet,
    build_v2_example_set,
    build_v2_partition_examples,
)
from supplier_risk.optimization.labels_v2 import label_dataset_v2, label_policy_description_v2
from supplier_risk.optimization.metric import build_decision_metric
from supplier_risk.optimization.optimizer import (
    DEFAULT_OPTIMIZER_NAME,
    OptimizerSettings,
    optimize_student,
)
from supplier_risk.optimization.persistence import (
    ARTIFACT_VERSION_V2,
    V2_METADATA_FILENAME,
    V2_PROGRAM_FILENAME,
    artifact_sha256,
    build_artifact_metadata,
    count_demonstrations,
    save_compiled_student,
)
from supplier_risk.optimization.provenance import (
    SourceProvenance,
    collect_source_provenance,
)

RESULTS_FILENAME = "evaluation_results_v2.json"
PROJECT_ROOT: Final = Path(__file__).resolve().parents[3]
DEFAULT_ARTIFACT_DIR_V2: Final = PROJECT_ROOT / "artifacts" / "optimization_v2"
PROMPT_VERSION: Final = "module6.signature.v1"

Program = Callable[..., object]


@dataclass(frozen=True, slots=True)
class RunConfig:
    """Non-secret run configuration recorded with the results."""

    mode: str
    stability_runs: int
    settings: OptimizerSettings

    def to_dict(self) -> dict[str, object]:
        return {
            "mode": self.mode,
            "stability_runs": self.stability_runs,
            "optimizer": {
                "name": DEFAULT_OPTIMIZER_NAME,
                "settings": self.settings.to_dict(),
            },
            "prompt": {
                "version": PROMPT_VERSION,
                "signature": "SupplierRiskSignature",
                "inputs": list(SIGNATURE_INPUTS_V2),
            },
            "generated_at": datetime.now(UTC).isoformat(),
        }


def _load_dataset(manifest: ManifestV2, dataset_path: Path) -> SupplierDatasetV2:
    if dataset_path.exists():
        return load_dataset_v2(dataset_path)
    return build_v2_dataset(manifest)


def _with_lm(program: Program, lm: object) -> Program:
    """Return a program callable that always runs under ``lm``."""

    def run(**kwargs: object) -> object:
        with dspy.context(lm=lm):
            return program(**kwargs)

    return run


def _evaluate(
    program: Program, example_set: ExampleSet | V2ExampleSet, lm: object, *, name: str
) -> EvaluationReport:
    with dspy.context(lm=lm):
        return evaluate_program(program, cast(ExampleSet, example_set), name=name)


def _evaluation_partitions(mode: str) -> list[str]:
    """Return the partitions a run mode evaluates, for the metadata record."""
    if mode == "compiled":
        return ["held_out", "dev"]
    if mode == "uncompiled":
        return ["held_out", "pooled"]
    return ["held_out", "dev", "pooled"]


def _provenance_payload(
    provenance: SourceProvenance | dict[str, object] | None,
) -> dict[str, object]:
    """Return a JSON-compatible provenance mapping, collecting it when omitted."""
    if provenance is None:
        return collect_source_provenance().to_dict()
    if isinstance(provenance, SourceProvenance):
        return provenance.to_dict()
    return dict(provenance)


def _metadata(
    *,
    dataset: SupplierDatasetV2,
    manifest: ManifestV2,
    lms: RoleLanguageModels,
    config: RunConfig,
    dataset_path: Path | None = None,
    manifest_path: Path | None = None,
    provenance: SourceProvenance | dict[str, object] | None = None,
) -> dict[str, object]:
    """Return the non-secret metadata recorded alongside evaluation results.

    ``manifest_schema_version`` is the manifest's own schema version and
    ``dataset_schema_version`` is the dataset's; they are independent fields.
    """
    return {
        "artifact_version": ARTIFACT_VERSION_V2,
        "manifest_version": manifest.manifest_version,
        "manifest_schema_version": manifest.schema_version,
        "dataset_schema_version": dataset.schema_version,
        "manifest_label_policy": manifest.label_policy,
        "manifest_fingerprint": dataset.manifest_fingerprint,
        "dataset_seed": dataset.seed,
        "dataset_fingerprint": dataset_fingerprint_v2(dataset),
        "dataset_path": None if dataset_path is None else str(dataset_path),
        "manifest_path": None if manifest_path is None else str(manifest_path),
        "label_policy": label_policy_description_v2(),
        "judge_policy_version": METRIC_POLICY_VERSION,
        "model": lms.masked(),
        "provenance": _provenance_payload(provenance),
        "evaluation_partitions": _evaluation_partitions(config.mode),
        "run": config.to_dict(),
        "limitations": list(BENCHMARK_LIMITATIONS),
    }


def run_uncompiled(
    *,
    dataset: SupplierDatasetV2,
    manifest: ManifestV2,
    lms: RoleLanguageModels,
    runs: int,
) -> dict[str, object]:
    """Evaluate the uncompiled student on held_out and pooled over all 24."""
    program = _with_lm(VerdictGenerator(), lms.student)
    ablations: AblationReport = run_ablation(
        dataset=dataset,
        manifest=manifest,
        program=program,
        program_name="uncompiled",
        scenarios=ALL_ABLATION_SCENARIOS,
        partition="held_out",
        pooled=True,
    )
    held_out = build_v2_example_set(dataset, manifest, "held_out")
    stability: StabilityReport = run_stability(
        program=program, example_set=held_out, runs=runs
    )
    return {
        "scope": (
            "Uncompiled: held_out plus pooled over all 24 suppliers; nothing was "
            "trained, so both views are unseen."
        ),
        "ablations": ablations.to_dict(),
        "stability": stability.to_dict(),
    }


def run_compiled(
    *,
    dataset: SupplierDatasetV2,
    manifest: ManifestV2,
    lms: RoleLanguageModels,
    config: RunConfig,
    artifact_dir: Path,
    dataset_path: Path | None = None,
    manifest_path: Path | None = None,
    provenance: SourceProvenance | dict[str, object] | None = None,
) -> dict[str, object]:
    """Compile with BootstrapFewShot on train, then evaluate held_out only."""
    example_sets = build_v2_partition_examples(
        dataset,
        manifest,
        train_limit=config.settings.train_limit,
        dev_limit=config.settings.dev_limit,
    )
    compiled = optimize_student(
        trainset=example_sets["train"].dspy_examples(),
        metric=build_decision_metric(),
        student=VerdictGenerator(),
        teacher=VerdictGenerator(),
        lms=lms,
        settings=config.settings,
    )
    program = _with_lm(compiled, lms.student)

    held_out = example_sets["held_out"]
    dev_set = example_sets["dev"]
    baseline = _evaluate(VerdictGenerator(), held_out, lms.student, name="baseline")
    optimized = _evaluate(compiled, held_out, lms.student, name="compiled")
    dev_baseline = _evaluate(VerdictGenerator(), dev_set, lms.student, name="baseline")
    dev_compiled = _evaluate(compiled, dev_set, lms.student, name="compiled")

    ablations: AblationReport = run_ablation(
        dataset=dataset,
        manifest=manifest,
        program=program,
        program_name="compiled",
        scenarios=ALL_ABLATION_SCENARIOS,
        partition="held_out",
        pooled=False,
    )
    stability: StabilityReport = run_stability(
        program=program, example_set=held_out, runs=config.stability_runs
    )

    artifact_dir.mkdir(parents=True, exist_ok=True)
    metadata = build_artifact_metadata(
        lms=lms,
        settings=config.settings,
        dataset=dataset,
        dataset_fingerprint=dataset_fingerprint_v2(dataset),
        partitions={
            "train": list(example_sets["train"].supplier_ids),
            "dev": list(dev_set.supplier_ids),
            "held_out": list(held_out.supplier_ids),
        },
        metrics={
            "held_out": {
                "baseline": report_summary(baseline),
                "compiled": report_summary(optimized),
            },
            "dev": {
                "baseline": report_summary(dev_baseline),
                "compiled": report_summary(dev_compiled),
            },
        },
        program_filename=V2_PROGRAM_FILENAME,
        artifact_version=ARTIFACT_VERSION_V2,
        label_policy=label_policy_description_v2(),
        manifest_version=manifest.manifest_version,
        manifest_fingerprint=manifest_fingerprint(manifest),
        judge_policy_version=METRIC_POLICY_VERSION,
        dataset_path=None if dataset_path is None else str(dataset_path),
        manifest_path=None if manifest_path is None else str(manifest_path),
        training_selection_order=list(example_sets["train"].supplier_ids),
        requested_max_bootstrapped_demos=config.settings.max_bootstrapped_demos,
        actual_demonstration_count=count_demonstrations(compiled),
        provenance=_provenance_payload(provenance),
    )
    saved = save_compiled_student(
        compiled, metadata, directory=artifact_dir, metadata_filename=V2_METADATA_FILENAME
    )

    return {
        "scope": (
            "Compiled: held_out only for ablations. Train and dev were seen during "
            "compilation, and ablating a source afterwards can create a distribution "
            "shift. Dev is reported for both programs as a second, independent view."
        ),
        "train_supplier_ids": list(example_sets["train"].supplier_ids),
        "dev_supplier_ids": list(dev_set.supplier_ids),
        "held_out_supplier_ids": list(held_out.supplier_ids),
        "held_out_baseline": baseline.to_dict(),
        "held_out_compiled": optimized.to_dict(),
        "dev_baseline": dev_baseline.to_dict(),
        "dev_compiled": dev_compiled.to_dict(),
        "compiled_artifact": str(saved.program_path),
        "compiled_metadata": str(saved.metadata_path),
        "artifact_identity": {
            "artifact_version": metadata.artifact_version,
            "manifest_version": metadata.manifest_version,
            "manifest_fingerprint": metadata.manifest_fingerprint,
            "dataset_fingerprint": metadata.dataset_fingerprint,
            "dataset_schema_version": metadata.dataset_schema_version,
            "teacher_model": metadata.teacher_model,
            "student_model": metadata.student_model,
            "optimizer": metadata.optimizer,
            "optimizer_settings": metadata.optimizer_settings,
            "compiled_at": metadata.compiled_at,
            "judge_policy_version": metadata.judge_policy_version,
            "training_selection_order": metadata.training_selection_order,
            "requested_max_bootstrapped_demos": (
                metadata.requested_max_bootstrapped_demos
            ),
            "actual_demonstration_count": metadata.actual_demonstration_count,
            "program_sha256": artifact_sha256(saved.program_path),
        },
        "ablations": ablations.to_dict(),
        "stability": stability.to_dict(),
    }


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m supplier_risk.optimization.cli_v2",
        description="Validate, generate, ingest, and evaluate the Module 7 v2 benchmark.",
    )
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST_PATH,
        help=f"Canonical v2 manifest (default: {DEFAULT_MANIFEST_PATH}).",
    )
    common.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_OUTPUT_V2,
        help=f"v2 dataset path (default: {DEFAULT_OUTPUT_V2}).",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("validate-manifest", parents=[common])
    generate = subparsers.add_parser("generate", parents=[common])
    generate.add_argument("--seed", type=int, default=DEFAULT_SEED_V2)
    generate.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_V2)
    subparsers.add_parser("validate-labels", parents=[common])
    subparsers.add_parser("ingest-graph", parents=[common])

    evaluate = subparsers.add_parser("evaluate", parents=[common])
    evaluate.add_argument(
        "--mode",
        choices=("uncompiled", "compiled", "both"),
        default="both",
        help="Which program to evaluate (default: both).",
    )
    evaluate.add_argument("--runs", type=int, default=3, help="Stability runs.")
    evaluate.add_argument("--artifact-dir", type=Path, default=DEFAULT_ARTIFACT_DIR_V2)
    evaluate.add_argument("--env-file", type=Path, default=Path(".env"))
    evaluate.add_argument("--check-config", action="store_true")
    evaluate.add_argument("--max-bootstrapped-demos", type=int, default=6)
    evaluate.add_argument("--max-labeled-demos", type=int, default=0)
    evaluate.add_argument("--max-rounds", type=int, default=1)
    evaluate.add_argument("--optimizer-seed", type=int, default=0)
    evaluate.add_argument("--train-limit", type=int, default=None)
    evaluate.add_argument("--dev-limit", type=int, default=None)
    return parser.parse_args(argv)


def _load_lms(env_file: Path) -> RoleLanguageModels:
    return build_role_language_models(load_language_model_settings(env_file=env_file))


def _build_settings(args: argparse.Namespace) -> OptimizerSettings:
    try:
        return OptimizerSettings(
            max_bootstrapped_demos=args.max_bootstrapped_demos,
            max_labeled_demos=args.max_labeled_demos,
            max_rounds=args.max_rounds,
            seed=args.optimizer_seed,
            train_limit=args.train_limit,
            dev_limit=args.dev_limit,
        )
    except Exception as error:  # noqa: BLE001 - pydantic message is non-secret
        raise OptimizationError(
            f"invalid optimizer settings ({type(error).__name__})"
        ) from None


def _command_validate_manifest(args: argparse.Namespace) -> int:
    manifest = load_manifest(args.manifest)
    print(f"Manifest: {args.manifest}")
    print(f"manifest_version: {manifest.manifest_version}")
    print(f"schema_version: {manifest.schema_version}")
    print(f"label_policy: {manifest.label_policy}")
    print(f"Suppliers: {len(manifest.suppliers)}")
    print(f"Archetypes: {len(manifest.archetypes)}")
    print("Manifest is valid.")
    return 0


def _command_generate(args: argparse.Namespace) -> int:
    manifest = load_manifest(args.manifest)
    dataset = build_v2_dataset(manifest, seed=args.seed)
    output = write_dataset_v2(dataset, args.output)
    print(f"Wrote {len(dataset.suppliers)} suppliers to {output}")
    print(f"Manifest fingerprint: {dataset.manifest_fingerprint}")
    print(f"Dataset fingerprint: {dataset_fingerprint_v2(dataset)}")
    return 0


def _command_validate_labels(args: argparse.Namespace) -> int:
    manifest = load_manifest(args.manifest)
    dataset = _load_dataset(manifest, args.dataset)
    computed = label_dataset_v2(dataset)
    gold = {supplier.id: supplier.gold_label for supplier in manifest.suppliers}
    mismatches = [
        (supplier_id, computed.get(supplier_id), gold[supplier_id])
        for supplier_id in gold
        if computed.get(supplier_id) != gold[supplier_id]
    ]
    for supplier_id, actual, expected in mismatches:
        print(
            f"MISMATCH {supplier_id}: computed {actual}, manifest gold {expected}",
            file=sys.stderr,
        )
    counts = {"APPROVE": 0, "FLAG": 0}
    for verdict in computed.values():
        counts[verdict] += 1
    print(
        f"labels.v2 matches the manifest for {len(computed) - len(mismatches)}"
        f"/{len(computed)} suppliers (APPROVE={counts['APPROVE']} FLAG={counts['FLAG']})."
    )
    return 1 if mismatches else 0


def _command_evaluate(args: argparse.Namespace) -> int:
    try:
        lms = _load_lms(args.env_file)
        config = RunConfig(
            mode=args.mode,
            stability_runs=args.runs,
            settings=_build_settings(args),
        )
    except (ConfigError, OptimizationError) as error:
        print(f"configuration error: {error}", file=sys.stderr)
        return 2

    masked = lms.masked()
    print(
        "Module 7 v2 benchmark evaluation\n"
        f"  teacher model: {masked['teacher_model']}\n"
        f"  student model: {masked['student_model']}\n"
        f"  mode:          {args.mode}\n"
        "  This makes real language-model calls and runs the real optimizer."
    )
    if args.check_config:
        print("configuration is valid; no model call was made.")
        return 0

    try:
        manifest = load_manifest(args.manifest)
        dataset = _load_dataset(manifest, args.dataset)
        provenance = collect_source_provenance()
        results: dict[str, object] = {
            "metadata": _metadata(
                dataset=dataset,
                manifest=manifest,
                lms=lms,
                config=config,
                dataset_path=args.dataset,
                manifest_path=args.manifest,
                provenance=provenance,
            )
        }
        if args.mode in ("uncompiled", "both"):
            results["uncompiled"] = run_uncompiled(
                dataset=dataset, manifest=manifest, lms=lms, runs=args.runs
            )
        if args.mode in ("compiled", "both"):
            results["compiled"] = run_compiled(
                dataset=dataset,
                manifest=manifest,
                lms=lms,
                config=config,
                artifact_dir=Path(args.artifact_dir),
                dataset_path=args.dataset,
                manifest_path=args.manifest,
                provenance=provenance,
            )
        output = Path(args.artifact_dir) / RESULTS_FILENAME
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    except (OptimizationError, DatasetV2ValidationError, ConfigError) as error:
        print(f"evaluation failed: {error}", file=sys.stderr)
        return 1
    except Exception as error:  # noqa: BLE001 - never leak a raw traceback with secrets
        print(f"evaluation failed: {type(error).__name__}", file=sys.stderr)
        return 1

    print(f"\nResults written to {output}")
    print("Source-necessity results are per-case observations, not statistics.")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run the v2 CLI. Returns a POSIX exit status."""
    args = _parse_args(argv)
    try:
        if args.command == "validate-manifest":
            return _command_validate_manifest(args)
        if args.command == "generate":
            return _command_generate(args)
        if args.command == "validate-labels":
            return _command_validate_labels(args)
        if args.command == "ingest-graph":
            return graph_ingest_main(
                ["--manifest", str(args.manifest), "--dataset", str(args.dataset)]
            )
        if args.command == "evaluate":
            return _command_evaluate(args)
    except (ValueError, ConfigError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(f"unknown command: {args.command}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
