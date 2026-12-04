"""Additive Module 2 v2 source-fact contracts.

The v1 contracts in :mod:`supplier_risk.contracts` describe one parent company per
supplier and one free-text complaint per record. The v2 benchmark needs an
explicit ownership chain, planted complaint-severity counts, and an explicit
manifest identity, so this module defines an independent, additive set of models.

The v2 dataset deliberately contains **planted source facts only**:

- SQL facts: ``delivery_metrics`` (delivery and defect rates).
- FAISS facts: ``contracts`` and ``complaints`` (text plus severity metadata).
- Neo4j facts: ``graph`` (owner nodes and ``OWNED_BY`` edges).

Archetype, gold label, rationale, and ablation expectations are evaluation
metadata. They live in the manifest and never appear here, so they cannot leak
into a retrieval source by construction. Partition membership and supplier ids
still follow the unchanged Module 2 contract.
"""

from __future__ import annotations

import math
import re
from datetime import date
from typing import Final, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from supplier_risk.contracts import (
    PARTITION_ID_RANGES,
    PARTITION_SIZES,
    Partition,
    partition_for_supplier_id,
)

SCHEMA_VERSION_V2: Final = "module2.v2"
MANIFEST_VERSION_V2: Final = "module7.manifest.v2"

MAX_OWNER_HOPS_V2: Final = 3
OWNED_BY_RELATIONSHIP: Final = "OWNED_BY"

RiskStatus = Literal["CLEAR", "FLAGGED"]
ComplaintTone = Literal["positive", "neutral", "mixed", "negative"]
SectorV2 = Literal[
    "electronics",
    "industrial_components",
    "logistics",
    "packaging",
    "raw_materials",
]

NONE_RISK_REASON: Final = "NONE"
RISK_REASONS: Final[tuple[str, ...]] = (
    "SANCTIONS_ADJACENT",
    "EXPORT_CONTROL_VIOLATION",
    "FINANCIAL_FRAUD_INVESTIGATION",
    "FORCED_LABOR_EXPOSURE",
)
RISK_REASON_VOCABULARY: Final[tuple[str, ...]] = RISK_REASONS + (NONE_RISK_REASON,)

REQUIRED_SUPPLIER_IDS: Final[tuple[str, ...]] = tuple(
    f"SUP-{number:03d}" for number in range(1, 25)
)

_SUPPLIER_ID_PATTERN: Final = re.compile(r"^SUP-\d{3}$")
_OWNER_ID_PATTERN: Final = re.compile(r"^ORG-\d{3}$")
_REPORTING_PERIOD_PATTERN: Final = re.compile(r"^FY\d{4}$")


class DatasetV2ValidationError(ValueError):
    """Raised when a v2 dataset payload fails canonical validation."""


def _strict_config() -> ConfigDict:
    return ConfigDict(
        allow_inf_nan=False,
        extra="forbid",
        frozen=True,
        strict=True,
    )


class _V2Model(BaseModel):
    """Shared strict, immutable configuration for v2 source facts."""

    model_config = _strict_config()


class SupplierProfileV2(_V2Model):
    """Stable identity and categorical facts about one v2 supplier."""

    supplier_id: str = Field(pattern=r"^SUP-\d{3}$")
    legal_name: str = Field(min_length=2, max_length=120)
    country_code: str = Field(pattern=r"^[A-Z]{2}$")
    sector: SectorV2
    founded_year: int = Field(ge=1800, le=2025)
    employee_count: int = Field(ge=1, le=1_000_000)

    @field_validator("legal_name")
    @classmethod
    def _legal_name_has_no_surrounding_whitespace(cls, value: str) -> str:
        if value != value.strip():
            raise ValueError("legal_name must not have leading or trailing whitespace")
        return value


class DeliveryMetricsV2(_V2Model):
    """One annual SQL-owned delivery/defect observation for one supplier."""

    supplier_id: str = Field(pattern=r"^SUP-\d{3}$")
    reporting_period: str = Field(pattern=r"^FY\d{4}$")
    on_time_delivery_rate: float = Field(ge=0.0, le=1.0)
    defect_rate: float = Field(ge=0.0, le=1.0)
    average_lead_time_days: float = Field(gt=0.0, le=365.0)
    orders_fulfilled: int = Field(ge=0, le=10_000_000)


class ContractV2(_V2Model):
    """A FAISS-owned contract whose text is the searchable contract evidence."""

    contract_id: str = Field(pattern=r"^CON-\d{3}-\d{2}$")
    supplier_id: str = Field(pattern=r"^SUP-\d{3}$")
    contract_type: Literal["MASTER_SUPPLY", "QUALITY_ASSURANCE", "LOGISTICS_SERVICES"]
    effective_date: date
    expiry_date: date
    annual_value_usd: int = Field(ge=0, le=1_000_000_000_000)
    contract_text: str = Field(min_length=40, max_length=4000)

    @model_validator(mode="after")
    def _expiry_after_effective(self) -> Self:
        if self.expiry_date <= self.effective_date:
            raise ValueError("expiry_date must be later than effective_date")
        return self


class ComplaintV2(_V2Model):
    """A FAISS-owned complaint with its planted severity and theme."""

    complaint_id: str = Field(pattern=r"^CMP-\d{3}-\d{2}$")
    supplier_id: str = Field(pattern=r"^SUP-\d{3}$")
    received_date: date
    severity: Literal["LOW", "MEDIUM", "HIGH"]
    category: Literal["DELIVERY", "QUALITY", "DOCUMENTATION", "COMPLIANCE"]
    theme: str = Field(pattern=r"^[A-Z][A-Z0-9_]+$")
    complaint_text: str = Field(min_length=20, max_length=4000)


class OwnerNodeV2(_V2Model):
    """One Neo4j-owned owner node with its planted risk facts."""

    id: str = Field(pattern=r"^ORG-\d{3}$")
    name: str = Field(min_length=2, max_length=120)
    risk_status: RiskStatus
    risk_reason: str = Field(min_length=1, max_length=64)

    @model_validator(mode="after")
    def _risk_reason_matches_status(self) -> Self:
        if self.risk_status == "CLEAR" and self.risk_reason != NONE_RISK_REASON:
            raise ValueError("a CLEAR owner node must have risk_reason NONE")
        if self.risk_status == "FLAGGED" and self.risk_reason == NONE_RISK_REASON:
            raise ValueError("a FLAGGED owner node requires a non-NONE risk_reason")
        if self.risk_reason not in RISK_REASON_VOCABULARY:
            raise ValueError("risk_reason is outside the manifest vocabulary")
        return self


class OwnershipEdgeV2(_V2Model):
    """One Neo4j-owned edge: the source entity is owned by the target entity.

    The relationship is ``(owned)-[:OWNED_BY {ownership_percentage}]->(owner)``,
    so ``from_id`` is the owned entity and ``to_id`` is its owner.
    """

    model_config = ConfigDict(
        allow_inf_nan=False,
        extra="forbid",
        frozen=True,
        strict=True,
        populate_by_name=True,
    )

    from_id: str = Field(alias="from")
    to_id: str = Field(alias="to")
    relationship_type: Literal["OWNED_BY"]
    ownership_percentage: float = Field(gt=0.0, le=100.0)

    @model_validator(mode="after")
    def _endpoints_differ(self) -> Self:
        if self.from_id == self.to_id:
            raise ValueError("an ownership edge cannot point at its own source")
        return self


class OwnershipGraphV2(_V2Model):
    """The Neo4j-owned ownership facts planted for one supplier."""

    nodes: tuple[OwnerNodeV2, ...] = ()
    edges: tuple[OwnershipEdgeV2, ...] = ()

    @model_validator(mode="after")
    def _local_graph_integrity(self) -> Self:
        issues: list[str] = []
        node_ids: set[str] = set()
        for node in self.nodes:
            if node.id in node_ids:
                issues.append(f"duplicate owner id: {node.id}")
            node_ids.add(node.id)
        for edge in self.edges:
            if edge.to_id not in node_ids:
                issues.append(f"unknown owner endpoint: {edge.to_id}")
            if edge.from_id.startswith("ORG-") and edge.from_id not in node_ids:
                issues.append(f"unknown owned endpoint: {edge.from_id}")
            if edge.relationship_type != OWNED_BY_RELATIONSHIP:
                issues.append(f"unsupported relationship type: {edge.relationship_type}")
        if issues:
            raise ValueError("; ".join(issues))
        return self


class SupplierRecordV2(_V2Model):
    """All planted source facts that belong to one v2 supplier identity."""

    profile: SupplierProfileV2
    partition: Partition
    delivery_metrics: DeliveryMetricsV2
    contracts: tuple[ContractV2, ...] = Field(min_length=1, max_length=10)
    complaints: tuple[ComplaintV2, ...] = Field(default=(), max_length=20)
    graph: OwnershipGraphV2 = Field(default_factory=OwnershipGraphV2)

    @model_validator(mode="after")
    def _nested_records_match_supplier(self) -> Self:
        supplier_id = self.profile.supplier_id
        related_ids = [self.delivery_metrics.supplier_id]
        related_ids.extend(contract.supplier_id for contract in self.contracts)
        related_ids.extend(complaint.supplier_id for complaint in self.complaints)
        if any(related_id != supplier_id for related_id in related_ids):
            raise ValueError(f"nested records must all reference supplier_id {supplier_id}")
        if len({contract.contract_id for contract in self.contracts}) != len(self.contracts):
            raise ValueError("contract_id values must be unique within a supplier record")
        if len({complaint.complaint_id for complaint in self.complaints}) != len(
            self.complaints
        ):
            raise ValueError("complaint_id values must be unique within a supplier record")
        return self

    @property
    def supplier_id(self) -> str:
        """The supplier id this record belongs to."""
        return self.profile.supplier_id

    @property
    def high_complaint_count(self) -> int:
        """The number of HIGH-severity complaints planted for this supplier."""
        return sum(1 for complaint in self.complaints if complaint.severity == "HIGH")


class SupplierDatasetV2(_V2Model):
    """The complete v2 synthetic dataset, including manifest identity."""

    schema_version: Literal["module2.v2"] = SCHEMA_VERSION_V2
    manifest_version: Literal["module7.manifest.v2"] = MANIFEST_VERSION_V2
    manifest_fingerprint: str = Field(min_length=64, max_length=64)
    seed: int = Field(ge=0, le=2**32 - 1)
    suppliers: tuple[SupplierRecordV2, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _dataset_integrity(self) -> Self:
        issues = collect_dataset_issues(self)
        if issues:
            raise ValueError("; ".join(issues))
        return self

    @property
    def supplier_ids(self) -> tuple[str, ...]:
        """Supplier ids in stored order."""
        return tuple(record.supplier_id for record in self.suppliers)

    def record(self, supplier_id: str) -> SupplierRecordV2:
        """Return the record for ``supplier_id``.

        Raises:
            KeyError: when the supplier is not in this dataset.
        """
        for record in self.suppliers:
            if record.supplier_id == supplier_id:
                return record
        raise KeyError(supplier_id)


def collect_dataset_issues(dataset: SupplierDatasetV2) -> list[str]:
    """Return every structural integrity problem found in ``dataset``.

    The checks are global on purpose: owner ids must be unique across the complete
    graph, every edge endpoint must resolve, and each supplier chain must be
    acyclic and at most :data:`MAX_OWNER_HOPS_V2` ownership hops long.
    """
    issues: list[str] = []
    supplier_ids: set[str] = set()
    legal_names: set[str] = set()
    contract_ids: set[str] = set()
    complaint_ids: set[str] = set()
    owner_ids: dict[str, OwnerNodeV2] = {}
    adjacency: dict[str, list[str]] = {}

    for record in dataset.suppliers:
        supplier_id = record.profile.supplier_id
        if _SUPPLIER_ID_PATTERN.fullmatch(supplier_id) is None:
            issues.append(f"invalid supplier_id: {supplier_id!r}")
        if supplier_id in supplier_ids:
            issues.append(f"duplicate supplier_id: {supplier_id}")
        supplier_ids.add(supplier_id)

        name_key = record.profile.legal_name.casefold()
        if name_key in legal_names:
            issues.append(f"duplicate supplier legal_name for {supplier_id}")
        legal_names.add(name_key)

        try:
            expected_partition = partition_for_supplier_id(supplier_id)
        except ValueError:
            issues.append(f"supplier_id is outside the fixed manifest: {supplier_id}")
        else:
            if record.partition != expected_partition:
                issues.append(
                    f"supplier_id {supplier_id} must be in partition {expected_partition}; "
                    f"found {record.partition}"
                )

        if _REPORTING_PERIOD_PATTERN.fullmatch(
            record.delivery_metrics.reporting_period
        ) is None:
            issues.append(f"invalid reporting_period for {supplier_id}")

        for contract in record.contracts:
            if contract.contract_id in contract_ids:
                issues.append(f"duplicate contract_id: {contract.contract_id}")
            contract_ids.add(contract.contract_id)

        for complaint in record.complaints:
            if complaint.complaint_id in complaint_ids:
                issues.append(f"duplicate complaint_id: {complaint.complaint_id}")
            complaint_ids.add(complaint.complaint_id)

        for node in record.graph.nodes:
            if _OWNER_ID_PATTERN.fullmatch(node.id) is None:
                issues.append(f"invalid owner id: {node.id!r}")
            known = owner_ids.get(node.id)
            if known is None:
                owner_ids[node.id] = node
            elif known != node:
                issues.append(f"owner node {node.id} has conflicting planted facts")

        for edge in record.graph.edges:
            if edge.from_id != supplier_id and edge.from_id not in {
                node.id for node in record.graph.nodes
            }:
                issues.append(
                    f"edge endpoint {edge.from_id} does not resolve for {supplier_id}"
                )
            if edge.from_id != supplier_id and not edge.from_id.startswith("ORG-"):
                issues.append(f"invalid edge source endpoint: {edge.from_id!r}")
            adjacency.setdefault(edge.from_id, []).append(edge.to_id)

    for node_id, node in owner_ids.items():
        if node_id in supplier_ids:
            issues.append(f"owner id collides with a supplier id: {node_id}")
        if node.risk_status not in ("CLEAR", "FLAGGED"):
            issues.append(f"invalid risk_status for {node_id}: {node.risk_status!r}")
        if node.risk_status == "CLEAR" and node.risk_reason != NONE_RISK_REASON:
            issues.append(f"CLEAR owner {node_id} must have risk_reason NONE")
        if node.risk_status == "FLAGGED" and node.risk_reason == NONE_RISK_REASON:
            issues.append(f"FLAGGED owner {node_id} requires a non-NONE risk_reason")
        if node.risk_reason not in RISK_REASON_VOCABULARY:
            issues.append(f"risk_reason for {node_id} is outside the vocabulary")

    for source, targets in adjacency.items():
        if len(targets) > 1:
            issues.append(f"entity {source} has more than one owner edge")
        for target in targets:
            if target not in owner_ids:
                issues.append(f"unknown owner endpoint: {target}")

    issues.extend(_chain_issues(adjacency, supplier_ids, owner_ids))
    return issues


def _chain_issues(
    adjacency: dict[str, list[str]],
    supplier_ids: set[str],
    owner_ids: dict[str, OwnerNodeV2],
) -> list[str]:
    """Reject cyclic, over-deep, or dangling ownership chains."""
    issues: list[str] = []
    for supplier_id in sorted(supplier_ids):
        seen: set[str] = set()
        current = supplier_id
        hops = 0
        while True:
            targets = adjacency.get(current)
            if not targets:
                break
            target = targets[0]
            hops += 1
            if target in seen or target == supplier_id:
                issues.append(f"cyclic ownership chain from {supplier_id}")
                break
            seen.add(target)
            if hops > MAX_OWNER_HOPS_V2:
                issues.append(
                    f"ownership chain from {supplier_id} exceeds "
                    f"{MAX_OWNER_HOPS_V2} hops"
                )
                break
            if target not in owner_ids:
                break
            current = target
    return issues


def validate_canonical_dataset(dataset: SupplierDatasetV2) -> None:
    """Require the exact 24-supplier Module 2 identity and partition contract.

    Raises:
        DatasetV2ValidationError: if the dataset is not the canonical benchmark
            set, or a partition count does not match the Module 2 contract.
    """
    issues: list[str] = []
    actual_ids = tuple(sorted(dataset.supplier_ids))
    if actual_ids != REQUIRED_SUPPLIER_IDS:
        issues.append(
            "the v2 dataset must contain exactly the 24 manifest suppliers; "
            f"found {len(actual_ids)}"
        )
    counts: dict[Partition, int] = {partition: 0 for partition in PARTITION_SIZES}
    for record in dataset.suppliers:
        counts[record.partition] += 1
    if counts != PARTITION_SIZES:
        issues.append(f"partition counts must be {PARTITION_SIZES}; found {counts}")
    expected_numbers = {
        partition: {number for number in numbers}
        for partition, numbers in PARTITION_ID_RANGES.items()
    }
    for record in dataset.suppliers:
        match = re.fullmatch(r"SUP-(\d{3})", record.supplier_id)
        if match is None:
            continue
        number = int(match.group(1))
        allowed = expected_numbers[record.partition]
        if number not in allowed:
            issues.append(
                f"{record.supplier_id} is not in the id range for partition "
                f"{record.partition}"
            )
    if issues:
        raise DatasetV2ValidationError("; ".join(issues))


def format_validation_error_v2(error: ValidationError) -> str:
    """Return a concise v2 validation report that omits rejected input values."""
    entries: list[str] = []
    for detail in error.errors(include_input=False, include_url=False):
        location = ".".join(str(part) for part in detail["loc"]) or "<dataset>"
        entries.append(f"{location}: {detail['msg']}")
    return "Invalid supplier dataset (v2):\n" + "\n".join(entries[:20])


def is_finite_number(value: object) -> bool:
    """Return True for a finite int or float that is not a bool."""
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )
