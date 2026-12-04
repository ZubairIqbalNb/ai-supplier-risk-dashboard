"""Deterministic v2 benchmark generator driven by the canonical manifest.

The manifest is the only source of archetypes, supplier ids, partitions, planted
SQL/FAISS/graph facts, and gold labels. The generator copies those facts exactly
and adds only deterministic seeded filler (identity details, neutral contract
clauses, and complaint prose), which is written so that it cannot introduce a
risk fact of its own:

- filler never contains a decimal number, so it cannot mimic a delivery or defect
  rate;
- filler never contains a risk-reason code, a flagged owner name, an archetype
  code, or a severity word;
- filler text is derived from neutral templates, seeded per supplier.

Generate it with::

    uv run --locked python -m supplier_risk.data.generate_v2

The output, ``data/generated/suppliers.v2.json``, is Git-ignored. The v1
generator in :mod:`supplier_risk.data.generate` is unchanged.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Final, Literal

from supplier_risk.data.contracts_v2 import (
    REQUIRED_SUPPLIER_IDS,
    ComplaintV2,
    ContractV2,
    DatasetV2ValidationError,
    DeliveryMetricsV2,
    OwnerNodeV2,
    OwnershipEdgeV2,
    OwnershipGraphV2,
    SupplierDatasetV2,
    SupplierProfileV2,
    SupplierRecordV2,
    validate_canonical_dataset,
)
from supplier_risk.data.manifest_v2 import (
    DEFAULT_MANIFEST_PATH,
    ManifestSupplier,
    ManifestV2,
    load_manifest,
    manifest_fingerprint,
)
from supplier_risk.decision.verdict import Verdict

DEFAULT_SEED_V2: Final = 20261019
PROJECT_ROOT: Final = Path(__file__).resolve().parents[3]
DEFAULT_OUTPUT_V2: Final = PROJECT_ROOT / "data" / "generated" / "suppliers.v2.json"

# Neutral identity filler. Every word is disjoint from the manifest's owner names
# so a generated supplier name can never contain a planted owner name.
_NAME_PREFIXES: Final = (
    "Aldervale",
    "Bramblewick",
    "Cindermoor",
    "Duncastle",
    "Ebberton",
    "Fernhollow",
    "Glimmerstead",
    "Harrowfen",
    "Ivybridge",
    "Junipercroft",
    "Kelvindale",
    "Larkmoor",
    "Mossgrove",
    "Nettleford",
    "Oakhurst",
    "Pennywick",
    "Quillhaven",
    "Ravensmoor",
    "Silverbrook",
    "Thornbury",
    "Umbralake",
    "Vesperton",
    "Willowmere",
    "Yarrowfield",
)
_NAME_SUFFIXES: Final = (
    "Components Ltd",
    "Industrial Inc",
    "Logistics BV",
    "Materials SA",
    "Supply Co",
    "Manufacturing KK",
    "Trading LLC",
    "Products AS",
    "Works Pty Ltd",
    "Systems SpA",
)
_COUNTRY_CODES: Final = ("GB", "DE", "NL", "SE", "CA", "US", "FR", "IT", "ES", "JP")
_SECTORS: Final = (
    "electronics",
    "industrial_components",
    "logistics",
    "packaging",
    "raw_materials",
)
_SECTOR_LABELS: Final[dict[str, str]] = {
    "electronics": "electronic components",
    "industrial_components": "industrial components",
    "logistics": "logistics services",
    "packaging": "packaging materials",
    "raw_materials": "processed raw materials",
}
ContractTypeV2 = Literal["MASTER_SUPPLY", "QUALITY_ASSURANCE", "LOGISTICS_SERVICES"]
ComplaintCategoryV2 = Literal["DELIVERY", "QUALITY", "DOCUMENTATION", "COMPLIANCE"]

_CONTRACT_TYPES: Final[tuple[ContractTypeV2, ...]] = (
    "MASTER_SUPPLY",
    "QUALITY_ASSURANCE",
    "LOGISTICS_SERVICES",
)
_CONTRACT_TYPE_LABELS: Final[dict[ContractTypeV2, str]] = {
    "MASTER_SUPPLY": "Master Supply Agreement",
    "QUALITY_ASSURANCE": "Quality Assurance Agreement",
    "LOGISTICS_SERVICES": "Logistics Services Agreement",
}
_CONTRACT_CLAUSES: Final = (
    (
        "The supplier must maintain written quality procedures and retain inspection "
        "records for three years."
    ),
    (
        "Delivery schedules may be revised by mutual written agreement with at least "
        "fourteen days notice."
    ),
    (
        "The supplier must notify the buyer promptly of any material change in "
        "ownership or production location."
    ),
    (
        "Confidential information must be protected and used only to perform this "
        "agreement."
    ),
    (
        "Either party may terminate for material breach after written notice and an "
        "opportunity to cure."
    ),
    (
        "The supplier must comply with applicable labour, environmental, and "
        "restricted-substance requirements."
    ),
)

# One neutral prose template per planted complaint theme. No template contains a
# severity word, a risk-reason code, a decimal number, or an owner name.
_THEME_TEMPLATES: Final[dict[str, tuple[ComplaintCategoryV2, str]]] = {
    "ROUTINE_DELAY_NOTES": (
        "DELIVERY",
        (
            "A scheduled shipment from {name} arrived later than the agreed window "
            "after a carrier routing change; the lot was accepted and production "
            "recovered the same week."
        ),
    ),
    "PACKAGING_FEEDBACK": (
        "QUALITY",
        (
            "The buyer asked {name} to adjust carton labelling for lot {lot}; the "
            "change was agreed and applied to the next delivery."
        ),
    ),
    "ONE_OFF_QUALITY_ESCALATION_RESOLVED": (
        "QUALITY",
        (
            "A single inspection escalation for lot {lot} from {name} was reviewed "
            "with the supplier, corrective action was agreed, and the follow-up "
            "sample passed."
        ),
    ),
    "CORRECTIVE_ACTION_COMPLETED": (
        "QUALITY",
        (
            "A documented deviation on lot {lot} from {name} was closed after the "
            "supplier completed the agreed corrective action and verification."
        ),
    ),
    "UNSAFE_MATERIAL_BATCHES": (
        "COMPLIANCE",
        (
            "Several batches of lot {lot} from {name} were found to contain material "
            "outside the agreed specification, and the affected units had to be "
            "quarantined before use."
        ),
    ),
    "UNDISCLOSED_SUBCONTRACTING": (
        "DOCUMENTATION",
        (
            "Production of lot {lot} for {name} was moved to an unapproved "
            "subcontractor without notifying the buyer, and the paperwork did not "
            "identify the change."
        ),
    ),
    "DOCUMENTATION_FALSIFICATION": (
        "DOCUMENTATION",
        (
            "The conformity records supplied for lot {lot} by {name} did not match "
            "the tested samples, and the discrepancy could not be explained."
        ),
    ),
    "REPEATED_SHORT_SHIPMENTS_WITH_FALSE_DOCS": (
        "DELIVERY",
        (
            "Repeated shipments for lot {lot} from {name} arrived short of the "
            "confirmed quantity while the accompanying paperwork claimed the full "
            "amount."
        ),
    ),
}


@dataclass(frozen=True, slots=True)
class GenerationSummary:
    """Counts and identity for one deterministic v2 generation run."""

    manifest_path: Path
    manifest_fingerprint: str
    dataset_fingerprint: str
    seed: int
    supplier_count: int
    partition_counts: dict[str, int]


def _supplier_number(supplier_id: str) -> int:
    return int(supplier_id.rsplit("-", maxsplit=1)[1])


def _per_supplier_rng(seed: int, supplier_id: str) -> random.Random:
    """Return an independent deterministic RNG for one supplier.

    Seeding per supplier (rather than consuming one stream in order) keeps filler
    stable when unrelated suppliers are added or reordered.
    """
    return random.Random(f"{seed}:{supplier_id}")


def _legal_name(number: int) -> str:
    prefix = _NAME_PREFIXES[(number - 1) % len(_NAME_PREFIXES)]
    suffix = _NAME_SUFFIXES[(number - 1) % len(_NAME_SUFFIXES)]
    return f"{prefix} {suffix}"


def _build_profile(number: int, supplier_id: str, seed: int) -> SupplierProfileV2:
    rng = _per_supplier_rng(seed, supplier_id)
    return SupplierProfileV2(
        supplier_id=supplier_id,
        legal_name=_legal_name(number),
        country_code=_COUNTRY_CODES[(number - 1) % len(_COUNTRY_CODES)],
        sector=_SECTORS[(number - 1) % len(_SECTORS)],
        founded_year=rng.randrange(1900, 2018),
        employee_count=rng.randrange(120, 9_600),
    )


def _build_metrics(
    supplier_id: str, supplier: ManifestSupplier, seed: int
) -> DeliveryMetricsV2:
    rng = _per_supplier_rng(seed, f"{supplier_id}:metrics")
    return DeliveryMetricsV2(
        supplier_id=supplier_id,
        reporting_period="FY2025",
        on_time_delivery_rate=supplier.sql.ot,
        defect_rate=supplier.sql.dr,
        average_lead_time_days=round(rng.uniform(6.0, 58.0), 1),
        orders_fulfilled=rng.randrange(150, 5_400),
    )


def _build_contract(number: int, supplier_id: str, seed: int) -> ContractV2:
    rng = _per_supplier_rng(seed, f"{supplier_id}:contract")
    contract_type = _CONTRACT_TYPES[(number - 1) % len(_CONTRACT_TYPES)]
    effective_date = date(2023, 1, 1) + timedelta(days=30 * (number % 6))
    expiry_date = date(effective_date.year + 3, effective_date.month, effective_date.day)
    clauses = rng.sample(_CONTRACT_CLAUSES, k=2)
    text = (
        f"{_CONTRACT_TYPE_LABELS[contract_type]} between the buyer and "
        f"{_legal_name(number)}, a supplier of {_SECTOR_LABELS[_sector_of(number)]} "
        f"registered in {_COUNTRY_CODES[(number - 1) % len(_COUNTRY_CODES)]}. "
        f"The agreement takes effect on {effective_date.isoformat()} and expires on "
        f"{expiry_date.isoformat()}. " + " ".join(clauses)
    )
    return ContractV2(
        contract_id=f"CON-{number:03d}-01",
        supplier_id=supplier_id,
        contract_type=contract_type,
        effective_date=effective_date,
        expiry_date=expiry_date,
        annual_value_usd=rng.randrange(250, 32_000) * 1000,
        contract_text=text,
    )


def _sector_of(number: int) -> str:
    return _SECTORS[(number - 1) % len(_SECTORS)]


def _build_complaints(
    number: int, supplier_id: str, supplier: ManifestSupplier, seed: int
) -> tuple[ComplaintV2, ...]:
    """Build exactly the planted HIGH/MEDIUM/LOW complaint counts."""
    counts = supplier.faiss
    planned: tuple[tuple[Literal["HIGH", "MEDIUM", "LOW"], int], ...] = (
        ("HIGH", counts.high),
        ("MEDIUM", counts.medium),
        ("LOW", counts.low),
    )
    severities: list[Literal["HIGH", "MEDIUM", "LOW"]] = []
    for severity, count in planned:
        severities.extend([severity] * count)
    rng = _per_supplier_rng(seed, f"{supplier_id}:complaints")
    category, template = _THEME_TEMPLATES[supplier.faiss.theme]
    complaints: list[ComplaintV2] = []
    for index, severity in enumerate(severities, start=1):
        text = template.format(
            name=_legal_name(number),
            lot=f"LOT-{rng.randrange(1000, 9999)}",
            days=rng.randrange(1, 31),
        )
        complaints.append(
            ComplaintV2(
                complaint_id=f"CMP-{number:03d}-{index:02d}",
                supplier_id=supplier_id,
                received_date=date(2024, 1, 1)
                + timedelta(days=rng.randrange(0, 700)),
                severity=severity,
                category=category,
                theme=supplier.faiss.theme,
                complaint_text=text,
            )
        )
    return tuple(complaints)


def _build_graph(supplier: ManifestSupplier) -> OwnershipGraphV2:
    """Copy the manifest graph exactly; never infer or normalise an edge."""
    return OwnershipGraphV2(
        nodes=tuple(
            OwnerNodeV2(
                id=node.id,
                name=node.name,
                risk_status=node.risk_status,
                risk_reason=node.risk_reason,
            )
            for node in supplier.graph.nodes
        ),
        edges=tuple(
            OwnershipEdgeV2.model_validate(
                {
                    "from": edge.from_id,
                    "to": edge.to_id,
                    "relationship_type": edge.relationship_type,
                    "ownership_percentage": edge.ownership_percentage,
                }
            )
            for edge in supplier.graph.edges
        ),
    )


def _build_record(
    supplier: ManifestSupplier, *, seed: int
) -> SupplierRecordV2:
    number = _supplier_number(supplier.id)
    return SupplierRecordV2(
        profile=_build_profile(number, supplier.id, seed),
        partition=supplier.partition,
        delivery_metrics=_build_metrics(supplier.id, supplier, seed),
        contracts=(_build_contract(number, supplier.id, seed),),
        complaints=_build_complaints(number, supplier.id, supplier, seed),
        graph=_build_graph(supplier),
    )


def build_v2_dataset(
    manifest: ManifestV2 | None = None,
    *,
    seed: int = DEFAULT_SEED_V2,
) -> SupplierDatasetV2:
    """Build, validate, and return the deterministic v2 dataset.

    Args:
        manifest: A validated manifest; the packaged canonical manifest is loaded
            when omitted.
        seed: Non-negative integer seed for filler text only. Planted facts always
            come from the manifest.

    Raises:
        DatasetV2ValidationError: if the generated dataset does not match the
            canonical identity, partition, or planted-fact contract.
    """
    if not 0 <= seed <= 2**32 - 1:
        raise ValueError("seed must be between 0 and 2**32 - 1")
    active_manifest = load_manifest() if manifest is None else manifest
    records = tuple(_build_record(supplier, seed=seed) for supplier in active_manifest.suppliers)
    dataset = SupplierDatasetV2(
        manifest_fingerprint=manifest_fingerprint(active_manifest),
        seed=seed,
        suppliers=records,
    )
    validate_canonical_dataset(dataset)
    validate_against_manifest(dataset, active_manifest)
    return dataset


def validate_against_manifest(dataset: SupplierDatasetV2, manifest: ManifestV2) -> None:
    """Require every planted source fact to equal its manifest entry.

    Raises:
        DatasetV2ValidationError: with every mismatch found, joined into one
            message. Nothing is silently repaired.
    """
    issues: list[str] = []
    if tuple(sorted(dataset.supplier_ids)) != REQUIRED_SUPPLIER_IDS:
        issues.append("dataset supplier ids do not match the manifest identity contract")
    if dataset.manifest_version != manifest.manifest_version:
        issues.append("dataset manifest_version does not match the manifest")
    if dataset.manifest_fingerprint != manifest_fingerprint(manifest):
        issues.append("dataset manifest_fingerprint does not match the manifest contents")

    for supplier in manifest.suppliers:
        try:
            record = dataset.record(supplier.id)
        except KeyError:
            issues.append(f"missing supplier: {supplier.id}")
            continue
        if record.partition != supplier.partition:
            issues.append(
                f"{supplier.id} partition {record.partition} != {supplier.partition}"
            )
        metrics = record.delivery_metrics
        if metrics.on_time_delivery_rate != supplier.sql.ot:
            issues.append(f"{supplier.id} on_time_delivery_rate does not match the manifest")
        if metrics.defect_rate != supplier.sql.dr:
            issues.append(f"{supplier.id} defect_rate does not match the manifest")
        severity_counts = {
            severity: sum(1 for complaint in record.complaints if complaint.severity == severity)
            for severity in ("HIGH", "MEDIUM", "LOW")
        }
        planted = {
            "HIGH": supplier.faiss.high,
            "MEDIUM": supplier.faiss.medium,
            "LOW": supplier.faiss.low,
        }
        if severity_counts != planted:
            issues.append(f"{supplier.id} complaint severity counts do not match the manifest")
        if {complaint.theme for complaint in record.complaints} - {supplier.faiss.theme}:
            issues.append(f"{supplier.id} complaint theme does not match the manifest")

        node_ids = tuple(node.id for node in record.graph.nodes)
        expected_nodes = tuple(node.id for node in supplier.graph.nodes)
        if node_ids != expected_nodes:
            issues.append(f"{supplier.id} owner nodes do not match the manifest")
        expected_edges = tuple(
            (edge.from_id, edge.to_id, edge.relationship_type, edge.ownership_percentage)
            for edge in supplier.graph.edges
        )
        actual_edges = tuple(
            (edge.from_id, edge.to_id, edge.relationship_type, edge.ownership_percentage)
            for edge in record.graph.edges
        )
        if actual_edges != expected_edges:
            issues.append(f"{supplier.id} ownership edges do not match the manifest")

    if issues:
        raise DatasetV2ValidationError("; ".join(issues))


def dataset_fingerprint_v2(dataset: SupplierDatasetV2) -> str:
    """Return a stable SHA-256 fingerprint of a validated v2 dataset.

    The digest covers the canonical JSON of the dataset, which includes the
    manifest fingerprint and the manifest version. A manifest change is therefore
    detectable even when the generated records happen to be unchanged, and a v2
    fingerprint can never equal a v1 fingerprint because the schema identity
    differs.
    """
    canonical = json.dumps(
        dataset.model_dump(mode="json"),
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def serialize_dataset_v2(dataset: SupplierDatasetV2) -> str:
    """Serialize a v2 dataset to stable, human-readable JSON."""
    return json.dumps(dataset.model_dump(mode="json"), indent=2) + "\n"


def write_dataset_v2(
    dataset: SupplierDatasetV2, path: str | Path = DEFAULT_OUTPUT_V2
) -> Path:
    """Write a validated v2 dataset to ``path`` and return the output path."""
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(serialize_dataset_v2(dataset), encoding="utf-8")
    return output


def load_dataset_v2(path: str | Path = DEFAULT_OUTPUT_V2) -> SupplierDatasetV2:
    """Load and validate a persisted v2 dataset."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except FileNotFoundError:
        raise DatasetV2ValidationError(f"v2 dataset not found: {path}") from None
    return SupplierDatasetV2.model_validate_json(text)


def summarize(
    dataset: SupplierDatasetV2, manifest: ManifestV2, *, manifest_path: Path
) -> GenerationSummary:
    """Return the deterministic summary printed by the generator CLI."""
    counts: dict[str, int] = {partition: 0 for partition in ("train", "dev", "held_out")}
    for record in dataset.suppliers:
        counts[record.partition] += 1
    return GenerationSummary(
        manifest_path=manifest_path,
        manifest_fingerprint=manifest_fingerprint(manifest),
        dataset_fingerprint=dataset_fingerprint_v2(dataset),
        seed=dataset.seed,
        supplier_count=len(dataset.suppliers),
        partition_counts=counts,
    )


def labels_from_manifest(manifest: ManifestV2) -> dict[str, Verdict]:
    """Return ``{supplier_id: gold_label}`` from the manifest, in stable order."""
    return {supplier.id: supplier.gold_label for supplier in manifest.suppliers}


def main(argv: Sequence[str] | None = None) -> int:
    """Run the v2 generator CLI."""
    parser = argparse.ArgumentParser(
        description="Generate the deterministic Module 7 v2 benchmark dataset."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST_PATH,
        help=f"Canonical v2 manifest (default: {DEFAULT_MANIFEST_PATH}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED_V2,
        help=f"Filler seed (default: {DEFAULT_SEED_V2}).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_V2,
        help=f"Output JSON path (default: {DEFAULT_OUTPUT_V2}).",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate the manifest, generate in memory, and print fingerprints only.",
    )
    args = parser.parse_args(argv)

    try:
        manifest = load_manifest(args.manifest)
        dataset = build_v2_dataset(manifest, seed=args.seed)
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    summary = summarize(dataset, manifest, manifest_path=args.manifest)
    if not args.check:
        write_dataset_v2(dataset, args.output)

    print(f"Manifest: {summary.manifest_path}")
    print(f"Manifest version: {manifest.manifest_version}")
    print(f"Manifest fingerprint: {summary.manifest_fingerprint}")
    print(f"Dataset schema version: {dataset.schema_version}")
    print(f"Seed: {summary.seed}")
    print(f"Dataset fingerprint: {summary.dataset_fingerprint}")
    print(f"Suppliers: {summary.supplier_count}")
    print(
        "Partitions: "
        + " ".join(
            f"{partition}={count}" for partition, count in summary.partition_counts.items()
        )
    )
    if args.check:
        print("Check only: no dataset file was written.")
    else:
        print(f"Wrote {summary.supplier_count} suppliers to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
