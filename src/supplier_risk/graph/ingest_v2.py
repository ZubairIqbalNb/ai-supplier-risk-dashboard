"""Deterministic Neo4j ingestion for the v2 ownership graph.

Run::

    uv run --locked python -m supplier_risk.graph.ingest_v2

The command loads or rebuilds the v2 dataset, validates every planted graph fact
into a v2 graph plan, creates the two uniqueness constraints, writes nodes and
``OWNED_BY`` edges in one transaction, and verifies the stored counts. Re-running
it against the same dataset is idempotent.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from supplier_risk.config import ConfigError, load_neo4j_settings
from supplier_risk.data.contracts_v2 import DatasetV2ValidationError, SupplierDatasetV2
from supplier_risk.data.generate_v2 import (
    DEFAULT_OUTPUT_V2,
    build_v2_dataset,
    dataset_fingerprint_v2,
    load_dataset_v2,
)
from supplier_risk.data.manifest_v2 import (
    DEFAULT_MANIFEST_PATH,
    ManifestV2,
    load_manifest,
)
from supplier_risk.graph.errors import GraphDataIntegrityError, GraphError
from supplier_risk.graph.schema_v2 import build_graph_plan_v2
from supplier_risk.graph.store_v2 import GraphCountsV2, Neo4jGraphStoreV2

GENERATE_COMMAND: Final = "uv run --locked python -m supplier_risk.data.generate_v2"


@dataclass(frozen=True, slots=True)
class IngestSummaryV2:
    """Validated counts and write statistics for one v2 ingestion run."""

    dataset_path: Path | None
    manifest_version: str
    dataset_fingerprint: str
    supplier_count: int
    owner_count: int
    edge_count: int
    suppliers_created: int
    owners_created: int
    relationships_created: int
    graph_counts: GraphCountsV2
    constraints: tuple[str, ...]


def load_v2_inputs(
    *, manifest_path: Path, dataset_path: Path | None
) -> tuple[ManifestV2, SupplierDatasetV2]:
    """Load the manifest and either the persisted dataset or a fresh in-memory build."""
    manifest = load_manifest(manifest_path)
    if dataset_path is None or not dataset_path.exists():
        if dataset_path is not None and dataset_path != DEFAULT_OUTPUT_V2:
            raise DatasetV2ValidationError(
                f"v2 dataset not found at {dataset_path}; run `{GENERATE_COMMAND}` first."
            )
        return manifest, build_v2_dataset(manifest)
    try:
        dataset = load_dataset_v2(dataset_path)
    except DatasetV2ValidationError:
        raise
    except OSError:
        raise DatasetV2ValidationError(
            f"could not read the v2 dataset at {dataset_path}"
        ) from None
    return manifest, dataset


def ingest_v2(
    store: Neo4jGraphStoreV2,
    dataset: SupplierDatasetV2,
    *,
    dataset_path: Path | None = None,
    manifest_version: str = "module7.manifest.v2",
) -> IngestSummaryV2:
    """Validate, write, and verify the v2 ownership graph."""
    plan = build_graph_plan_v2(dataset)
    store.verify_connectivity()
    store.ensure_constraints()
    stats = store.upsert_plan(plan)
    counts = store.canonical_counts(plan)
    if (counts.suppliers, counts.owners, counts.relationships) != (
        len(plan.supplier_ids),
        len(plan.nodes),
        len(plan.edges),
    ):
        raise GraphDataIntegrityError(
            "graph counts after ingestion do not match the validated v2 plan"
        )
    return IngestSummaryV2(
        dataset_path=dataset_path,
        manifest_version=manifest_version,
        dataset_fingerprint=dataset_fingerprint_v2(dataset),
        supplier_count=len(plan.supplier_ids),
        owner_count=len(plan.nodes),
        edge_count=len(plan.edges),
        suppliers_created=stats.suppliers_created,
        owners_created=stats.owners_created,
        relationships_created=stats.relationships_created,
        graph_counts=counts,
        constraints=store.constraint_names(),
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Run the v2 graph-ingestion CLI."""
    parser = argparse.ArgumentParser(
        description="Load the Module 7 v2 ownership graph into Neo4j."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST_PATH,
        help=f"Canonical v2 manifest (default: {DEFAULT_MANIFEST_PATH}).",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_OUTPUT_V2,
        help=(
            f"Persisted v2 dataset (default: {DEFAULT_OUTPUT_V2}); "
            "a fresh in-memory build is used when the file does not exist."
        ),
    )
    args = parser.parse_args(argv)

    try:
        manifest, dataset = load_v2_inputs(
            manifest_path=args.manifest, dataset_path=args.dataset
        )
        settings = load_neo4j_settings()
        with Neo4jGraphStoreV2.from_settings(settings) as store:
            summary = ingest_v2(
                store,
                dataset,
                dataset_path=args.dataset if args.dataset.exists() else None,
                manifest_version=manifest.manifest_version,
            )
    except (ConfigError, GraphError, DatasetV2ValidationError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    print(f"Manifest version: {summary.manifest_version}")
    print(f"Dataset fingerprint: {summary.dataset_fingerprint}")
    print(
        f"Suppliers: {summary.supplier_count} "
        f"(created {summary.suppliers_created}, "
        f"matched {summary.supplier_count - summary.suppliers_created})"
    )
    print(
        f"Owners: {summary.owner_count} "
        f"(created {summary.owners_created}, "
        f"matched {summary.owner_count - summary.owners_created})"
    )
    print(
        f"OWNED_BY edges: {summary.edge_count} "
        f"(created {summary.relationships_created}, "
        f"matched {summary.edge_count - summary.relationships_created})"
    )
    print(
        "Graph counts: "
        f"Supplier={summary.graph_counts.suppliers} "
        f"Owner={summary.graph_counts.owners} "
        f"OWNED_BY={summary.graph_counts.relationships}"
    )
    print(f"Constraints: {', '.join(summary.constraints) or 'none'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
