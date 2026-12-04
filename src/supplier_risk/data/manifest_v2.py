"""Loader and validator for the canonical Module 7 benchmark manifest (v2).

``data/manifest/archetypes.v2.yaml`` is the source of truth for the additive
module2.v2 / module7.labels.v2 benchmark. This module parses it into typed,
immutable models and validates every structural claim the tasks depend on:

- the manifest, schema, and label-policy version strings;
- the Module 2 supplier identity and partition contract;
- the expected per-partition and total label distribution;
- the ownership graph (unique owner ids, resolvable endpoints, acyclic chains of
  at most three hops, ``OWNED_BY`` direction, percentage bounds, risk metadata);
- manifest references (every supplier archetype exists and its gold label agrees
  with the archetype's declared gold label).

No value is invented here. Anything that is missing or inconsistent raises
:class:`ManifestError` instead of being silently repaired.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Final, Literal, Self

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from supplier_risk.contracts import PARTITION_SIZES, Partition, partition_for_supplier_id
from supplier_risk.data.contracts_v2 import (
    MAX_OWNER_HOPS_V2,
    NONE_RISK_REASON,
    OWNED_BY_RELATIONSHIP,
    RISK_REASON_VOCABULARY,
)
from supplier_risk.decision.verdict import VERDICT_VALUES, Verdict

MANIFEST_VERSION_V2: Final = "module7.manifest.v2"
SCHEMA_VERSION_V2: Final = "module2.v2"
LABEL_POLICY_VERSION_V2: Final = "module7.labels.v2"

MANIFEST_DIR: Final = Path(__file__).resolve().parent / "manifest"
DEFAULT_MANIFEST_PATH: Final = MANIFEST_DIR / "archetypes.v2.yaml"

_SUPPLIER_ID_PATTERN: Final = re.compile(r"^SUP-\d{3}$")
_OWNER_ID_PATTERN: Final = re.compile(r"^ORG-\d{3}$")
_THEME_PATTERN: Final = re.compile(r"^[A-Z][A-Z0-9_]+$")


class ManifestError(ValueError):
    """Raised when the v2 manifest is missing, unreadable, or invalid."""


class _ManifestModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class SqlFacts(_ManifestModel):
    """The SQL-owned planted delivery/defect metrics."""

    ot: float = Field(ge=0.0, le=1.0)
    dr: float = Field(ge=0.0, le=1.0)


class FaissFacts(_ManifestModel):
    """The FAISS-owned planted complaint counts, tone, and theme."""

    high: int = Field(ge=0, le=20)
    medium: int = Field(ge=0, le=20)
    low: int = Field(ge=0, le=20)
    tone: Literal["positive", "neutral", "mixed", "negative"]
    theme: str = Field(pattern=r"^[A-Z][A-Z0-9_]+$")

    @field_validator("theme")
    @classmethod
    def _theme_is_a_code(cls, value: str) -> str:
        if _THEME_PATTERN.fullmatch(value) is None:
            raise ValueError("theme must be an upper-case code")
        return value


class ManifestOwnerNode(_ManifestModel):
    """One planted Neo4j owner node."""

    id: str = Field(pattern=r"^ORG-\d{3}$")
    name: str = Field(min_length=2, max_length=120)
    risk_status: Literal["CLEAR", "FLAGGED"]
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


class ManifestOwnershipEdge(_ManifestModel):
    """One planted ``(owned)-[:OWNED_BY]->(owner)`` edge."""

    model_config = ConfigDict(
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


class ManifestGraphFacts(_ManifestModel):
    """The planted ownership graph for one supplier."""

    nodes: list[ManifestOwnerNode] = Field(default_factory=list)
    edges: list[ManifestOwnershipEdge] = Field(default_factory=list)


class ManifestSupplier(_ManifestModel):
    """One manifest supplier entry: planted facts plus evaluation metadata."""

    id: str = Field(pattern=r"^SUP-\d{3}$")
    partition: Partition
    archetype: str = Field(min_length=1, max_length=64)
    gold_label: Verdict
    sql: SqlFacts
    faiss: FaissFacts
    graph: ManifestGraphFacts
    rationale: str = Field(min_length=1, max_length=1000)


class ArchetypeSpec(_ManifestModel):
    """One archetype's gold label and evaluation expectations."""

    gold: Verdict
    decisive_source: str = Field(min_length=1, max_length=64)
    ablation_expectation: str = Field(min_length=1, max_length=2000)


class MetricThresholds(_ManifestModel):
    max_defect_rate: float = Field(gt=0.0, le=1.0)
    min_on_time_delivery_rate: float = Field(gt=0.0, le=1.0)


class ComplaintThresholds(_ManifestModel):
    min_high_complaints_to_flag: int = Field(ge=1, le=20)


class LabelPolicyRules(_ManifestModel):
    """The manifest's machine-readable label-policy constants."""

    class _OwnerRule(_ManifestModel):
        flag_if: str
        ignores_ownership_percentage: bool

    class _MetricRule(_ManifestModel):
        flag_if: str
        thresholds: MetricThresholds

    class _ComplaintRule(_ManifestModel):
        flag_if: str
        thresholds: ComplaintThresholds

    R_OWNER: _OwnerRule
    R_METRIC: _MetricRule
    R_COMPLAINT: _ComplaintRule
    default: Verdict
    note: str


class TraversalContract(_ManifestModel):
    direction: str
    max_hops: int = Field(ge=1, le=10)
    evaluate_owner_at_hops: list[int] = Field(min_length=1)
    risk_rule: str
    cypher_shape: str

    @model_validator(mode="after")
    def _hops_are_bounded(self) -> Self:
        if max(self.evaluate_owner_at_hops) > self.max_hops:
            raise ValueError("evaluate_owner_at_hops must be inside max_hops")
        return self


class GraphContract(_ManifestModel):
    node_id_pattern: str
    supplier_node_id_pattern: str
    owner_node_properties: list[str]
    edge_properties: list[str]
    relationship_type: str
    traversal: TraversalContract
    integrity: list[str]
    edge_semantics: str
    coverage_note: str

    @model_validator(mode="after")
    def _code_constants_agree(self) -> Self:
        if self.relationship_type != OWNED_BY_RELATIONSHIP:
            raise ValueError("relationship_type must be OWNED_BY")
        if self.traversal.max_hops != MAX_OWNER_HOPS_V2:
            raise ValueError(f"traversal max_hops must be {MAX_OWNER_HOPS_V2}")
        return self


class AblationScope(_ManifestModel):
    uncompiled: str
    compiled: str
    decisive_case_counts_in_held_out: dict[str, int]
    caveat: str


class EvaluationContract(_ManifestModel):
    partition_values: list[str]
    minimum_training_examples_for_two_hop_patterns: dict[str, int]
    ablation_order: list[str]
    leave_one_out: list[str]
    run_compiled_and_uncompiled: bool
    report: list[str]
    benchmark_limitations: list[str]
    ablation_scope: AblationScope

    @model_validator(mode="after")
    def _partitions_match_the_module_2_contract(self) -> Self:
        if tuple(self.partition_values) != tuple(PARTITION_SIZES):
            raise ValueError(
                "partition_values must equal the Module 2 partition enum "
                f"{tuple(PARTITION_SIZES)}"
            )
        return self


class DspyExampleContract(_ManifestModel):
    input_fields_may_include: list[str]
    target_field: str
    prohibited_input_fields: list[str]
    rule: str

    @model_validator(mode="after")
    def _prohibited_fields_are_complete(self) -> Self:
        required = {
            "archetype",
            "gold_label",
            "rationale",
            "ablation_expectation",
            "manifest_version",
        }
        missing = required - set(self.prohibited_input_fields)
        if missing:
            raise ValueError(f"prohibited_input_fields is missing {sorted(missing)}")
        if self.target_field != "gold_label":
            raise ValueError("the supervised target field must be gold_label")
        return self


class SourceIsolationContract(_ManifestModel):
    sql: str
    faiss: str
    graph: str
    evaluation_metadata: str
    testing: str


class ManifestV2(BaseModel):
    """A fully validated Module 7 benchmark manifest."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    manifest_version: Literal["module7.manifest.v2"]
    schema_version: Literal["module2.v2"]
    label_policy: Literal["module7.labels.v2"]
    label_policy_rules: LabelPolicyRules
    risk_reason_vocabulary: list[str]
    archetypes: dict[str, ArchetypeSpec]
    suppliers: list[ManifestSupplier] = Field(min_length=1)
    expected_distribution: dict[str, dict[str, int]]
    graph_contract: GraphContract
    evaluation_contract: EvaluationContract
    dspy_example_contract: DspyExampleContract
    source_isolation_contract: SourceIsolationContract
    required_tests: list[str] = Field(min_length=1)

    @model_validator(mode="after")
    def _manifest_integrity(self) -> Self:
        issues: list[str] = []

        if set(self.risk_reason_vocabulary) != set(RISK_REASON_VOCABULARY):
            issues.append(
                "risk_reason_vocabulary must equal the code vocabulary "
                f"{sorted(RISK_REASON_VOCABULARY)}"
            )

        supplier_ids: set[str] = set()
        counts: dict[Partition, int] = {partition: 0 for partition in PARTITION_SIZES}
        label_counts: dict[str, dict[str, int]] = {
            partition: {verdict: 0 for verdict in VERDICT_VALUES}
            for partition in PARTITION_SIZES
        }
        archetype_counts: dict[str, int] = {}

        for supplier in self.suppliers:
            if _SUPPLIER_ID_PATTERN.fullmatch(supplier.id) is None:
                issues.append(f"invalid supplier id: {supplier.id!r}")
            if supplier.id in supplier_ids:
                issues.append(f"duplicate supplier id: {supplier.id}")
            supplier_ids.add(supplier.id)

            try:
                expected_partition = partition_for_supplier_id(supplier.id)
            except ValueError:
                issues.append(f"supplier id outside the Module 2 manifest: {supplier.id}")
            else:
                if supplier.partition != expected_partition:
                    issues.append(
                        f"{supplier.id} must be in partition {expected_partition}; "
                        f"found {supplier.partition}"
                    )

            counts[supplier.partition] += 1
            label_counts[supplier.partition][supplier.gold_label] += 1
            archetype_counts[supplier.archetype] = (
                archetype_counts.get(supplier.archetype, 0) + 1
            )

            spec = self.archetypes.get(supplier.archetype)
            if spec is None:
                issues.append(f"{supplier.id} references unknown archetype {supplier.archetype}")
            elif spec.gold != supplier.gold_label:
                issues.append(
                    f"{supplier.id} gold_label {supplier.gold_label} disagrees with "
                    f"archetype {supplier.archetype} gold {spec.gold}"
                )

            if supplier.faiss.theme != supplier.faiss.theme.upper():
                issues.append(f"{supplier.id} faiss theme must be upper case")

        if counts != PARTITION_SIZES:
            issues.append(f"partition counts must be {PARTITION_SIZES}; found {counts}")

        issues.extend(self._distribution_issues(label_counts))
        issues.extend(self._minimum_training_issues(archetype_counts))
        issues.extend(_graph_issues(self.suppliers))

        if issues:
            raise ValueError("; ".join(issues))
        return self

    def _distribution_issues(
        self, label_counts: Mapping[str, Mapping[str, int]]
    ) -> list[str]:
        issues: list[str] = []
        declared = self.expected_distribution
        if set(declared) != set(PARTITION_SIZES) | {"total"}:
            issues.append(
                "expected_distribution must declare train, dev, held_out, and total"
            )
            return issues
        total = {verdict: 0 for verdict in VERDICT_VALUES}
        for partition in PARTITION_SIZES:
            expected = declared[partition]
            if set(expected) != set(VERDICT_VALUES):
                issues.append(f"expected_distribution.{partition} must declare both verdicts")
                continue
            for verdict in VERDICT_VALUES:
                if expected[verdict] != label_counts[partition][verdict]:
                    issues.append(
                        f"expected_distribution.{partition}.{verdict} is "
                        f"{expected[verdict]}, but the suppliers produce "
                        f"{label_counts[partition][verdict]}"
                    )
                total[verdict] += label_counts[partition][verdict]
        declared_total = declared["total"]
        if set(declared_total) != set(VERDICT_VALUES):
            issues.append("expected_distribution.total must declare both verdicts")
        else:
            for verdict in VERDICT_VALUES:
                if declared_total[verdict] != total[verdict]:
                    issues.append(
                        f"expected_distribution.total.{verdict} is "
                        f"{declared_total[verdict]}, but the suppliers produce "
                        f"{total[verdict]}"
                    )
        return issues

    def _minimum_training_issues(self, archetype_counts: Mapping[str, int]) -> list[str]:
        issues: list[str] = []
        for archetype, minimum in (
            self.evaluation_contract.minimum_training_examples_for_two_hop_patterns.items()
        ):
            available = sum(
                1
                for supplier in self.suppliers
                if supplier.archetype == archetype and supplier.partition == "train"
            )
            if available < minimum:
                issues.append(
                    f"archetype {archetype} needs at least {minimum} training examples; "
                    f"found {available}"
                )
        return issues

    def supplier(self, supplier_id: str) -> ManifestSupplier:
        """Return the manifest entry for ``supplier_id``.

        Raises:
            KeyError: when the supplier is not in the manifest.
        """
        for supplier in self.suppliers:
            if supplier.id == supplier_id:
                return supplier
        raise KeyError(supplier_id)

    def supplier_ids_for(self, partition: Partition) -> tuple[str, ...]:
        """Return the manifest supplier ids in one partition, in stable order."""
        return tuple(
            supplier.id
            for supplier in self.suppliers
            if supplier.partition == partition
        )


def _graph_issues(suppliers: Sequence[ManifestSupplier]) -> list[str]:
    """Validate the complete ownership graph declared by the manifest."""
    issues: list[str] = []
    supplier_ids = {supplier.id for supplier in suppliers}
    owner_nodes: dict[str, ManifestOwnerNode] = {}
    adjacency: dict[str, list[str]] = {}

    for supplier in suppliers:
        local_owner_ids: set[str] = set()
        for node in supplier.graph.nodes:
            if _OWNER_ID_PATTERN.fullmatch(node.id) is None:
                issues.append(f"invalid owner id: {node.id!r}")
            if node.id in local_owner_ids:
                issues.append(f"duplicate owner id {node.id} for {supplier.id}")
            local_owner_ids.add(node.id)
            known = owner_nodes.get(node.id)
            if known is None:
                owner_nodes[node.id] = node
            elif known != node:
                issues.append(f"owner node {node.id} has conflicting planted facts")
            if node.id in supplier_ids:
                issues.append(f"owner id collides with a supplier id: {node.id}")

        for edge in supplier.graph.edges:
            if edge.relationship_type != OWNED_BY_RELATIONSHIP:
                issues.append(f"unsupported relationship type: {edge.relationship_type}")
            if edge.to_id not in local_owner_ids:
                issues.append(
                    f"edge {edge.from_id} -> {edge.to_id} points at an unknown owner"
                )
            if not edge.to_id.startswith("ORG-"):
                issues.append(
                    f"edge {edge.from_id} -> {edge.to_id} must point from the owned "
                    "entity up to an ORG owner"
                )
            if edge.from_id != supplier.id and edge.from_id not in local_owner_ids:
                issues.append(
                    f"edge endpoint {edge.from_id} does not resolve for {supplier.id}"
                )
            adjacency.setdefault(edge.from_id, []).append(edge.to_id)

    for source, targets in adjacency.items():
        if len(targets) > 1:
            issues.append(f"entity {source} has more than one owner edge")
        for target in targets:
            if target not in owner_nodes:
                issues.append(f"unknown owner endpoint: {target}")

    issues.extend(_chain_issues(adjacency, supplier_ids, owner_nodes))
    return issues


def _chain_issues(
    adjacency: Mapping[str, list[str]],
    supplier_ids: set[str],
    owner_nodes: Mapping[str, ManifestOwnerNode],
) -> list[str]:
    """Reject cyclic, over-deep, or dangling supplier ownership chains."""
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
            if target == supplier_id or target in seen:
                issues.append(f"cyclic ownership chain from {supplier_id}")
                break
            seen.add(target)
            if hops > MAX_OWNER_HOPS_V2:
                issues.append(
                    f"ownership chain from {supplier_id} exceeds "
                    f"{MAX_OWNER_HOPS_V2} hops"
                )
                break
            if target not in owner_nodes:
                break
            current = target
    return issues


def manifest_fingerprint(manifest: ManifestV2) -> str:
    """Return a stable SHA-256 fingerprint of the validated manifest.

    Any semantic change to the manifest changes this digest, so a v2 dataset
    fingerprint that includes it can detect a manifest change even when the
    generated records happen to be identical.
    """
    canonical = json.dumps(
        manifest.model_dump(mode="json"),
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def parse_manifest(payload: Mapping[str, object]) -> ManifestV2:
    """Validate an already-parsed manifest payload."""
    try:
        return ManifestV2.model_validate(payload)
    except ValidationError as error:
        details = "; ".join(
            f"{'.'.join(str(part) for part in detail['loc']) or '<manifest>'}: "
            f"{detail['msg']}"
            for detail in error.errors(include_input=False, include_url=False)
        )
        raise ManifestError(f"invalid v2 manifest:\n{details}") from None


def load_manifest(path: str | Path = DEFAULT_MANIFEST_PATH) -> ManifestV2:
    """Load, parse, and validate the canonical v2 manifest.

    Raises:
        ManifestError: if the file is missing, unreadable, not a YAML mapping, or
            fails validation.
    """
    manifest_path = Path(path)
    try:
        text = manifest_path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise ManifestError(f"v2 manifest not found: {manifest_path}") from None
    except OSError:
        raise ManifestError(f"could not read the v2 manifest: {manifest_path}") from None

    try:
        payload = yaml.safe_load(text)
    except yaml.YAMLError:
        raise ManifestError(f"the v2 manifest is not valid YAML: {manifest_path}") from None

    if not isinstance(payload, Mapping):
        raise ManifestError("the v2 manifest must be a YAML mapping")
    return parse_manifest(payload)


def load_default_manifest() -> ManifestV2:
    """Load the manifest shipped inside the package."""
    return load_manifest(DEFAULT_MANIFEST_PATH)
