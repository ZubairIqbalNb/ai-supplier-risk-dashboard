"""Manifest contract tests for the Module 7 v2 benchmark."""

from __future__ import annotations

import pytest

from supplier_risk.contracts import PARTITION_ID_RANGES, PARTITION_SIZES
from supplier_risk.data.contracts_v2 import (
    MAX_OWNER_HOPS_V2,
    NONE_RISK_REASON,
    OWNED_BY_RELATIONSHIP,
    RISK_REASON_VOCABULARY,
)
from supplier_risk.data.manifest_v2 import (
    LABEL_POLICY_VERSION_V2,
    MANIFEST_VERSION_V2,
    SCHEMA_VERSION_V2,
    ManifestError,
    parse_manifest,
)
from supplier_risk.optimization.labels_v2 import (
    MAX_DEFECT_RATE,
    MAX_OWNER_HOPS,
    MIN_HIGH_COMPLAINTS_TO_FLAG,
    MIN_ON_TIME_DELIVERY_RATE,
    label_policy_constants,
)


def test_manifest_versions_are_exact(v2_manifest) -> None:
    assert v2_manifest.manifest_version == "module7.manifest.v2" == MANIFEST_VERSION_V2
    assert v2_manifest.schema_version == "module2.v2" == SCHEMA_VERSION_V2
    assert v2_manifest.label_policy == "module7.labels.v2" == LABEL_POLICY_VERSION_V2


def test_partition_contract_is_unchanged(v2_manifest) -> None:
    assert tuple(v2_manifest.evaluation_contract.partition_values) == tuple(PARTITION_SIZES)
    assert PARTITION_SIZES == {"train": 14, "dev": 4, "held_out": 6}
    assert PARTITION_ID_RANGES["train"] == range(1, 15)
    assert PARTITION_ID_RANGES["dev"] == range(15, 19)
    assert PARTITION_ID_RANGES["held_out"] == range(19, 25)

    counts = {partition: 0 for partition in PARTITION_SIZES}
    for supplier in v2_manifest.suppliers:
        counts[supplier.partition] += 1
    assert counts == PARTITION_SIZES


def test_expected_distribution_matches_the_suppliers(v2_manifest) -> None:
    declared = v2_manifest.expected_distribution
    assert declared["train"] == {"APPROVE": 7, "FLAG": 7}
    assert declared["dev"] == {"APPROVE": 2, "FLAG": 2}
    assert declared["held_out"] == {"APPROVE": 3, "FLAG": 3}
    assert declared["total"] == {"APPROVE": 12, "FLAG": 12}

    computed: dict[str, int] = {"APPROVE": 0, "FLAG": 0}
    for supplier in v2_manifest.suppliers:
        computed[supplier.gold_label] += 1
    assert computed == declared["total"]


def test_supplier_ids_are_the_module_2_set(v2_manifest) -> None:
    ids = [supplier.id for supplier in v2_manifest.suppliers]
    assert ids == [f"SUP-{number:03d}" for number in range(1, 25)]


def test_graph_contract_matches_code_constants(v2_manifest) -> None:
    contract = v2_manifest.graph_contract
    assert contract.relationship_type == OWNED_BY_RELATIONSHIP == "OWNED_BY"
    assert contract.traversal.max_hops == MAX_OWNER_HOPS_V2 == MAX_OWNER_HOPS == 3
    assert tuple(contract.traversal.evaluate_owner_at_hops) == (1, 2, 3)
    assert "outgoing" in contract.traversal.direction
    assert "s {id:$id}" in contract.traversal.cypher_shape


def test_label_policy_constants_match_the_manifest(v2_manifest) -> None:
    constants = label_policy_constants()
    rules = v2_manifest.label_policy_rules

    assert constants["default"] == rules.default == "APPROVE"
    assert rules.R_OWNER.flag_if == (
        "any owner reachable within <=3 OWNED_BY hops has risk_status FLAGGED"
    )
    assert rules.R_OWNER.ignores_ownership_percentage is True
    assert constants["R_OWNER"]["max_hops"] == MAX_OWNER_HOPS

    metric = constants["R_METRIC"]
    assert isinstance(metric, dict)
    assert metric["thresholds"] == {
        "max_defect_rate": rules.R_METRIC.thresholds.max_defect_rate,
        "min_on_time_delivery_rate": rules.R_METRIC.thresholds.min_on_time_delivery_rate,
    }
    assert rules.R_METRIC.thresholds.max_defect_rate == MAX_DEFECT_RATE == 0.02
    assert rules.R_METRIC.thresholds.min_on_time_delivery_rate == MIN_ON_TIME_DELIVERY_RATE
    assert rules.R_METRIC.flag_if == "defect_rate > 0.02 OR on_time_delivery_rate < 0.85"

    complaint = constants["R_COMPLAINT"]
    assert isinstance(complaint, dict)
    assert complaint["thresholds"] == {
        "min_high_complaints_to_flag": rules.R_COMPLAINT.thresholds.min_high_complaints_to_flag
    }
    assert rules.R_COMPLAINT.thresholds.min_high_complaints_to_flag == (
        MIN_HIGH_COMPLAINTS_TO_FLAG
    )
    assert rules.R_COMPLAINT.flag_if == "count(complaints with severity HIGH) >= 2"


def test_risk_reason_vocabulary_and_status_rules(v2_manifest) -> None:
    assert set(v2_manifest.risk_reason_vocabulary) == set(RISK_REASON_VOCABULARY)
    for supplier in v2_manifest.suppliers:
        for node in supplier.graph.nodes:
            if node.risk_status == "CLEAR":
                assert node.risk_reason == NONE_RISK_REASON
            else:
                assert node.risk_status == "FLAGGED"
                assert node.risk_reason in RISK_REASON_VOCABULARY
                assert node.risk_reason != NONE_RISK_REASON


def test_graph_integrity_on_the_canonical_data(v2_manifest) -> None:
    supplier_ids = {supplier.id for supplier in v2_manifest.suppliers}
    owner_ids: set[str] = set()
    for supplier in v2_manifest.suppliers:
        local_nodes = {node.id for node in supplier.graph.nodes}
        for node in supplier.graph.nodes:
            assert node.id.startswith("ORG-")
            assert node.id not in owner_ids, "owner ids must be unique across the graph"
            owner_ids.add(node.id)
            assert node.id not in supplier_ids
        for edge in supplier.graph.edges:
            assert edge.relationship_type == OWNED_BY_RELATIONSHIP
            assert edge.to_id in local_nodes
            assert edge.from_id == supplier.id or edge.from_id in local_nodes
            assert edge.to_id.startswith("ORG-")
            assert 0.0 < edge.ownership_percentage <= 100.0

    depths = {}
    for supplier in v2_manifest.suppliers:
        outgoing = {edge.from_id: edge.to_id for edge in supplier.graph.edges}
        depth = 0
        current = supplier.id
        seen = {supplier.id}
        while current in outgoing:
            current = outgoing[current]
            depth += 1
            assert current not in seen, "ownership chains must be acyclic"
            seen.add(current)
        depths[supplier.id] = depth
        assert depth <= MAX_OWNER_HOPS_V2
    assert max(depths.values()) == 2


def test_manifest_rejects_changed_version(v2_manifest) -> None:
    payload = v2_manifest.model_dump(mode="json")
    payload["manifest_version"] = "module7.manifest.v1"
    with pytest.raises(ManifestError):
        parse_manifest(payload)


def test_manifest_rejects_gold_label_drift(v2_manifest) -> None:
    payload = v2_manifest.model_dump(mode="json")
    payload["suppliers"][0]["gold_label"] = "FLAG"
    with pytest.raises(ManifestError):
        parse_manifest(payload)


def test_manifest_rejects_a_wider_traversal_bound(v2_manifest) -> None:
    payload = v2_manifest.model_dump(mode="json")
    payload["graph_contract"]["traversal"]["max_hops"] = 4
    with pytest.raises(ManifestError):
        parse_manifest(payload)


def test_manifest_rejects_a_non_owned_by_relationship(v2_manifest) -> None:
    payload = v2_manifest.model_dump(mode="json")
    payload["graph_contract"]["relationship_type"] = "SUBSIDIARY_OF"
    with pytest.raises(ManifestError):
        parse_manifest(payload)


def test_dspy_contract_prohibits_evaluation_metadata(v2_manifest) -> None:
    contract = v2_manifest.dspy_example_contract
    assert contract.target_field == "gold_label"
    assert {
        "archetype",
        "gold_label",
        "rationale",
        "ablation_expectation",
        "manifest_version",
    } <= set(contract.prohibited_input_fields)
