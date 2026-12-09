"""Build DSPy examples for the Module 7 v2 benchmark.

Each v2 example has exactly the three Module 6 Signature inputs, assembled from
the v2 supplier's *own* planted source facts:

- ``sql_context``: SQL-owned delivery and defect metrics;
- ``faiss_context``: FAISS-owned contract and complaint text with its severity
  metadata;
- ``graph_context``: Neo4j-owned owner nodes, ``OWNED_BY`` edges, and risk facts.

The deterministic v2 label (:mod:`supplier_risk.optimization.labels_v2`) is the
supervised target only. Archetype, gold label, rationale, ablation expectation,
and manifest version are never part of an example object at all, so they cannot
become an input feature. Each example also carries an
:class:`~supplier_risk.orchestration.result.OrchestrationResult` built from the
same contexts, so the existing judge-backed metric can score predictions without
any fabricated retrieval evidence.

Source ablation reuses the same builder: an excluded source keeps its slot in the
result but is replaced by an explicit ``[<SOURCE> ERROR]`` marker. The three
inputs always exist, so the prompt format never changes between configurations.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Final

import dspy

from supplier_risk.contracts import PARTITION_SIZES, Partition
from supplier_risk.data.contracts_v2 import SupplierDatasetV2, SupplierRecordV2
from supplier_risk.data.generate_v2 import dataset_fingerprint_v2
from supplier_risk.data.manifest_v2 import ManifestV2
from supplier_risk.graph.schema_v2 import format_owner_chain, owner_chain
from supplier_risk.optimization.errors import ExampleConstructionError, OptimizationError
from supplier_risk.optimization.examples import LabeledDecisionExample
from supplier_risk.optimization.labels_v2 import expected_verdict_v2
from supplier_risk.orchestration.result import (
    SOURCE_LABELS,
    SOURCE_ORDER,
    OrchestrationResult,
    SourceEvidence,
    SourceName,
    SourceStatus,
)

SIGNATURE_INPUTS_V2: Final[tuple[str, ...]] = (
    "sql_context",
    "faiss_context",
    "graph_context",
)

ALL_SOURCES_V2: Final[tuple[SourceName, ...]] = SOURCE_ORDER

# Deterministic training-example order for ``BootstrapFewShot``.
#
# DSPy's bootstrap consumes the trainset in order and stops once it has enough
# accepted demonstrations, so the *order* decides which archetypes the compiled
# prompt sees. Sorting by supplier id put APPROVE archetypes first and produced an
# all-APPROVE demonstration set. This order interleaves labels and decisive
# sources:
#
#   SUP-001 ARCH_CLEAN                 APPROVE
#   SUP-003 ARCH_CLEAR_PARENT_2HOP     APPROVE
#   SUP-005 ARCH_CONFLICTED_MITIGATED  APPROVE
#   SUP-008 ARCH_HIDDEN_PARENT         FLAG (graph)
#   SUP-011 ARCH_COMPLAINT_HEAVY       FLAG (faiss)
#   SUP-013 ARCH_BAD_NUMBERS           FLAG (sql)
#
# Every id is in the manifest's training partition; the ordering only changes
# which examples are offered first, not what they contain. The remaining training
# suppliers follow in supplier-id order so the full partition stays available.
TRAINING_SELECTION_ORDER: Final[tuple[str, ...]] = (
    "SUP-001",
    "SUP-003",
    "SUP-005",
    "SUP-008",
    "SUP-011",
    "SUP-013",
)


def validate_training_selection_order(manifest: ManifestV2) -> tuple[str, ...]:
    """Return the deterministic order after checking every id is a training id.

    Raises:
        OptimizationError: if an id is unknown or belongs to dev/held_out. The
            optimizer must never receive a non-training example.
    """
    train_ids = set(manifest.supplier_ids_for("train"))
    invalid = [
        supplier_id
        for supplier_id in TRAINING_SELECTION_ORDER
        if supplier_id not in train_ids
    ]
    if invalid:
        raise OptimizationError(
            "training selection order references non-training suppliers: "
            + ", ".join(invalid)
        )
    return TRAINING_SELECTION_ORDER


@dataclass(frozen=True, slots=True)
class PooledV2ExampleSet:
    """All 24 suppliers in one evaluation set, for pooled uncompiled reporting."""

    partition: str
    examples: tuple[LabeledDecisionExample, ...]

    @property
    def supplier_ids(self) -> tuple[str, ...]:
        return tuple(example.supplier_id for example in self.examples)


def sql_context_v2(record: SupplierRecordV2) -> str:
    """Render the SQL-owned evidence for one supplier."""
    profile = record.profile
    metrics = record.delivery_metrics
    return "\n".join(
        (
            (
                f"[SQL] supplier={profile.supplier_id} name={profile.legal_name} "
                f"sector={profile.sector}"
            ),
            f"reporting_period={metrics.reporting_period}",
            f"on_time_delivery_rate={metrics.on_time_delivery_rate:.3f}",
            f"defect_rate={metrics.defect_rate:.3f}",
            f"average_lead_time_days={metrics.average_lead_time_days:.1f}",
            f"orders_fulfilled={metrics.orders_fulfilled}",
        )
    )


def faiss_context_v2(record: SupplierRecordV2) -> str:
    """Render the FAISS-owned contract and complaint evidence for one supplier."""
    profile = record.profile
    complaints = sorted(record.complaints, key=lambda item: item.complaint_id)
    contracts = sorted(record.contracts, key=lambda item: item.contract_id)
    high = sum(1 for complaint in complaints if complaint.severity == "HIGH")
    medium = sum(1 for complaint in complaints if complaint.severity == "MEDIUM")
    low = sum(1 for complaint in complaints if complaint.severity == "LOW")
    lines = [
        (
            f"[FAISS] supplier={profile.supplier_id} name={profile.legal_name} "
            f"complaint_count={len(complaints)}"
        ),
        f"complaint_severity_counts high={high} medium={medium} low={low}",
    ]
    for complaint in complaints:
        lines.append(
            f"{complaint.complaint_id} severity={complaint.severity} "
            f"category={complaint.category} theme={complaint.theme} "
            f"received={complaint.received_date.isoformat()} :: "
            f"{complaint.complaint_text}"
        )
    for contract in contracts:
        lines.append(
            f"{contract.contract_id} contract_type={contract.contract_type} "
            f"effective={contract.effective_date.isoformat()} "
            f"expiry={contract.expiry_date.isoformat()} :: {contract.contract_text}"
        )
    return "\n".join(lines)


def graph_context_v2(record: SupplierRecordV2) -> str:
    """Render the Neo4j-owned ownership chain for one supplier."""
    return format_owner_chain(owner_chain(record))


def source_contexts_v2(record: SupplierRecordV2) -> dict[SourceName, str]:
    """Return every source's context, keyed by source name."""
    return {
        "sql": sql_context_v2(record),
        "faiss": faiss_context_v2(record),
        "graph": graph_context_v2(record),
    }


def missing_source_context(name: SourceName, scenario: str) -> str:
    """Return the explicit missing-source marker for an ablated source."""
    label = SOURCE_LABELS[name]
    return (
        f"[{label} ERROR] source excluded by ablation scenario {scenario!r}; "
        "no evidence was collected for this source."
    )


def validate_sources(sources: Iterable[SourceName]) -> tuple[SourceName, ...]:
    """Return ``sources`` in canonical order after validating the selection.

    Raises:
        OptimizationError: if the selection is empty or names an unknown source.
    """
    selected = set(sources)
    unknown = selected - set(SOURCE_ORDER)
    if unknown:
        raise OptimizationError(f"unknown source(s): {sorted(unknown)}")
    if not selected:
        raise OptimizationError("at least one source must be selected")
    return tuple(name for name in SOURCE_ORDER if name in selected)


def build_retrieval_v2(
    record: SupplierRecordV2,
    *,
    sources: Iterable[SourceName] = ALL_SOURCES_V2,
    scenario: str = "all+graph",
    elapsed_seconds: float = 0.0,
) -> OrchestrationResult:
    """Build the three-source evidence result for one supplier and scenario."""
    selected = validate_sources(sources)
    contexts = source_contexts_v2(record)
    evidence: list[SourceEvidence] = []
    for name in SOURCE_ORDER:
        if name in selected:
            status: SourceStatus = (
                "empty" if name == "graph" and not owner_chain(record).hops else "ok"
            )
            evidence.append(
                SourceEvidence(
                    name=name,
                    status=status,
                    context=contexts[name],
                    elapsed_seconds=elapsed_seconds,
                )
            )
        else:
            marker = missing_source_context(name, scenario)
            evidence.append(
                SourceEvidence(
                    name=name,
                    status="error",
                    context=marker,
                    elapsed_seconds=elapsed_seconds,
                    error=marker,
                )
            )
    return OrchestrationResult(
        entity=record.supplier_id,
        sources=tuple(evidence),
        elapsed_seconds=elapsed_seconds,
    )


def _examples_for_records(
    records: Iterable[SupplierRecordV2],
    manifest: ManifestV2,
    *,
    sources: tuple[SourceName, ...],
    scenario: str,
) -> tuple[LabeledDecisionExample, ...]:
    examples: list[LabeledDecisionExample] = []
    for record in records:
        supplier_id = record.supplier_id
        gold = manifest.supplier(supplier_id).gold_label
        computed = expected_verdict_v2(record)
        if computed != gold:
            raise ExampleConstructionError(
                f"labels.v2 computed {computed} for {supplier_id}, but the manifest gold "
                f"label is {gold}; the dataset or the manifest has been modified"
            )
        examples.append(
            LabeledDecisionExample(
                supplier_id=supplier_id,
                partition=record.partition,
                expected_verdict=gold,
                retrieval=build_retrieval_v2(
                    record, sources=sources, scenario=scenario
                ),
            )
        )
    return tuple(examples)


def build_v2_example_set(
    dataset: SupplierDatasetV2,
    manifest: ManifestV2,
    partition: Partition,
    *,
    sources: Iterable[SourceName] = ALL_SOURCES_V2,
    scenario: str = "all+graph",
    limit: int | None = None,
    order: Sequence[str] | None = None,
) -> V2ExampleSet:
    """Build one partition's v2 examples for a source configuration.

    Args:
        order: Optional deterministic supplier order applied before ``limit``.
            Every id must exist in the requested partition; ids not listed keep
            their supplier-id order after the listed ones. Used for the training
            partition so ``BootstrapFewShot`` sees a representative sequence.

    Raises:
        OptimizationError: for an unknown partition, an invalid source selection,
            an invalid limit, or a selection order that names a supplier outside
            the partition or repeats one.
        ExampleConstructionError: if the deterministic label disagrees with the
            manifest's gold label.
    """
    if partition not in PARTITION_SIZES:
        raise OptimizationError(
            f"unknown partition {partition!r}; expected one of {sorted(PARTITION_SIZES)}"
        )
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 1):
        raise OptimizationError("limit must be a positive integer or None")
    selected = validate_sources(sources)

    records = [record for record in dataset.suppliers if record.partition == partition]
    records.sort(key=lambda record: record.supplier_id)
    if order is not None:
        by_id = {record.supplier_id: record for record in records}
        duplicates = sorted(
            supplier_id
            for supplier_id in set(order)
            if list(order).count(supplier_id) > 1
        )
        if duplicates:
            raise OptimizationError(
                "training selection order contains duplicates: " + ", ".join(duplicates)
            )
        missing = [supplier_id for supplier_id in order if supplier_id not in by_id]
        if missing:
            raise OptimizationError(
                f"training selection ids are not in partition {partition!r}: "
                + ", ".join(missing)
            )
        listed = set(order)
        records = [by_id[supplier_id] for supplier_id in order] + [
            record for record in records if record.supplier_id not in listed
        ]
    if limit is not None:
        records = records[:limit]
    return V2ExampleSet(
        partition=partition,
        scenario=scenario,
        sources=selected,
        examples=_examples_for_records(
            records, manifest, sources=selected, scenario=scenario
        ),
    )


def build_v2_pooled_example_set(
    dataset: SupplierDatasetV2,
    manifest: ManifestV2,
    *,
    sources: Iterable[SourceName] = ALL_SOURCES_V2,
    scenario: str = "all+graph",
) -> PooledV2ExampleSet:
    """Build one pooled set over all 24 suppliers for uncompiled reporting."""
    selected = validate_sources(sources)
    records = sorted(dataset.suppliers, key=lambda record: record.supplier_id)
    return PooledV2ExampleSet(
        partition="pooled",
        examples=_examples_for_records(
            records, manifest, sources=selected, scenario=scenario
        ),
    )


@dataclass(frozen=True, slots=True)
class V2ExampleSet:
    """An ordered, single-partition v2 example set with its source configuration."""

    partition: Partition
    scenario: str
    sources: tuple[SourceName, ...]
    examples: tuple[LabeledDecisionExample, ...]

    @property
    def supplier_ids(self) -> tuple[str, ...]:
        return tuple(example.supplier_id for example in self.examples)

    def dspy_examples(self) -> list[dspy.Example]:
        """Return the DSPy examples in stable order."""
        return [example.to_dspy_example() for example in self.examples]


def build_v2_partition_examples(
    dataset: SupplierDatasetV2,
    manifest: ManifestV2,
    *,
    train_limit: int | None = None,
    dev_limit: int | None = None,
    held_out_limit: int | None = None,
) -> dict[Partition, V2ExampleSet]:
    """Build the three v2 partitions independently, always with every source.

    The training partition uses :data:`TRAINING_SELECTION_ORDER` so the optimizer
    is offered a label- and archetype-balanced prefix; dev and held-out keep
    supplier-id order and are never offered to the optimizer.
    """
    selection = validate_training_selection_order(manifest)
    limits: dict[Partition, int | None] = {
        "train": train_limit,
        "dev": dev_limit,
        "held_out": held_out_limit,
    }
    return {
        partition: build_v2_example_set(
            dataset,
            manifest,
            partition,
            limit=limits[partition],
            order=selection if partition == "train" else None,
        )
        for partition in ("train", "dev", "held_out")
    }


def dataset_identity_v2(dataset: SupplierDatasetV2, manifest: ManifestV2) -> dict[str, str]:
    """Return the benchmark identity recorded alongside an evaluation run."""
    return {
        "manifest_version": manifest.manifest_version,
        "schema_version": dataset.schema_version,
        "label_policy": manifest.label_policy,
        "dataset_fingerprint": dataset_fingerprint_v2(dataset),
    }
