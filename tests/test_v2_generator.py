"""Deterministic v2 generation, fingerprints, filler purity, and v1 regression."""

from __future__ import annotations

import re

import pytest

from supplier_risk.data.contracts_v2 import (
    RISK_REASON_VOCABULARY,
    DatasetV2ValidationError,
    validate_canonical_dataset,
)
from supplier_risk.data.generate import build_dataset, serialize_dataset
from supplier_risk.data.generate_v2 import (
    DEFAULT_SEED_V2,
    build_v2_dataset,
    dataset_fingerprint_v2,
    load_dataset_v2,
    serialize_dataset_v2,
    validate_against_manifest,
    write_dataset_v2,
)
from supplier_risk.optimization.examples import dataset_fingerprint

# Pinned before the v2 work started. A change here means the v1 generator, the
# v1 contracts, or the v1 serialization changed, which this task forbids.
V1_DATASET_FINGERPRINT = (
    "f48bb5006c19d03ed11386db1591cb07244040b7f68b95b2e91d664cb37781e1"
)
V1_SERIALIZED_BYTES = 55054


def test_v1_dataset_fingerprint_is_unchanged() -> None:
    dataset = build_dataset()
    assert dataset.schema_version == "module2.v1"
    assert len(dataset.suppliers) == 24
    assert dataset_fingerprint(dataset) == V1_DATASET_FINGERPRINT
    assert len(serialize_dataset(dataset)) == V1_SERIALIZED_BYTES


def test_v1_and_v2_fingerprints_are_distinguishable(v2_dataset) -> None:
    v1 = build_dataset()
    assert v1.schema_version == "module2.v1"
    assert v2_dataset.schema_version == "module2.v2"
    assert dataset_fingerprint(v1) != dataset_fingerprint_v2(v2_dataset)


def test_same_seed_is_deterministic(v2_manifest) -> None:
    first = build_v2_dataset(v2_manifest, seed=DEFAULT_SEED_V2)
    second = build_v2_dataset(v2_manifest, seed=DEFAULT_SEED_V2)
    assert dataset_fingerprint_v2(first) == dataset_fingerprint_v2(second)
    assert serialize_dataset_v2(first) == serialize_dataset_v2(second)


def test_a_different_seed_changes_only_filler(v2_manifest) -> None:
    default = build_v2_dataset(v2_manifest, seed=DEFAULT_SEED_V2)
    other = build_v2_dataset(v2_manifest, seed=DEFAULT_SEED_V2 + 1)
    assert dataset_fingerprint_v2(default) != dataset_fingerprint_v2(other)
    for before, after in zip(default.suppliers, other.suppliers, strict=True):
        assert before.supplier_id == after.supplier_id
        assert (
            before.delivery_metrics.on_time_delivery_rate
            == after.delivery_metrics.on_time_delivery_rate
        )
        assert before.delivery_metrics.defect_rate == after.delivery_metrics.defect_rate
        assert before.graph == after.graph
        assert before.high_complaint_count == after.high_complaint_count


def test_a_manifest_change_is_detectable(v2_manifest) -> None:
    baseline = build_v2_dataset(v2_manifest)
    modified = v2_manifest.model_copy(
        update={"required_tests": [*v2_manifest.required_tests, "extra check"]}
    )
    changed = build_v2_dataset(modified)

    assert changed.manifest_fingerprint != baseline.manifest_fingerprint
    assert dataset_fingerprint_v2(changed) != dataset_fingerprint_v2(baseline)
    for before, after in zip(baseline.suppliers, changed.suppliers, strict=True):
        assert before.delivery_metrics == after.delivery_metrics
        assert before.graph == after.graph


def test_planted_facts_equal_the_manifest(v2_dataset, v2_manifest) -> None:
    for supplier in v2_manifest.suppliers:
        record = v2_dataset.record(supplier.id)
        assert record.partition == supplier.partition
        assert record.delivery_metrics.on_time_delivery_rate == supplier.sql.ot
        assert record.delivery_metrics.defect_rate == supplier.sql.dr
        assert record.high_complaint_count == supplier.faiss.high
        assert [node.id for node in record.graph.nodes] == [
            node.id for node in supplier.graph.nodes
        ]
        assert [(edge.from_id, edge.to_id) for edge in record.graph.edges] == [
            (edge.from_id, edge.to_id) for edge in supplier.graph.edges
        ]
    validate_against_manifest(v2_dataset, v2_manifest)


def test_dataset_roundtrips_through_json(tmp_path, v2_dataset) -> None:
    path = write_dataset_v2(v2_dataset, tmp_path / "suppliers.v2.json")
    reloaded = load_dataset_v2(path)
    assert reloaded == v2_dataset
    assert dataset_fingerprint_v2(reloaded) == dataset_fingerprint_v2(v2_dataset)


def test_canonical_validation_rejects_a_subset(v2_dataset) -> None:
    subset = v2_dataset.model_copy(update={"suppliers": v2_dataset.suppliers[:-1]})
    with pytest.raises(DatasetV2ValidationError):
        validate_canonical_dataset(subset)


def test_manifest_mismatch_is_detected(v2_manifest, v2_dataset) -> None:
    record = v2_dataset.record("SUP-001")
    tampered_metrics = record.delivery_metrics.model_copy(update={"defect_rate": 0.5})
    tampered = record.model_copy(update={"delivery_metrics": tampered_metrics})
    suppliers = tuple(
        tampered if item.supplier_id == "SUP-001" else item
        for item in v2_dataset.suppliers
    )
    dataset = v2_dataset.model_copy(update={"suppliers": suppliers})
    with pytest.raises(DatasetV2ValidationError, match="defect_rate"):
        validate_against_manifest(dataset, v2_manifest)


def test_seed_range_is_enforced(v2_manifest) -> None:
    with pytest.raises(ValueError):
        build_v2_dataset(v2_manifest, seed=-1)


def test_filler_text_is_pure(v2_dataset, v2_manifest) -> None:
    owner_names = {
        node.name for supplier in v2_manifest.suppliers for node in supplier.graph.nodes
    }
    forbidden = set(RISK_REASON_VOCABULARY) | set(v2_manifest.archetypes) | owner_names

    texts = [
        complaint.complaint_text
        for record in v2_dataset.suppliers
        for complaint in record.complaints
    ] + [
        contract.contract_text
        for record in v2_dataset.suppliers
        for contract in record.contracts
    ]
    for text in texts:
        for token in forbidden:
            assert token not in text
        for severity in ("HIGH", "MEDIUM", "LOW"):
            assert severity not in text
        assert re.search(r"\d+\.\d+", text) is None, text


def test_cli_offline_commands(tmp_path) -> None:
    from supplier_risk.optimization import cli_v2

    output = tmp_path / "suppliers.v2.json"
    assert cli_v2.main(["validate-manifest"]) == 0
    assert cli_v2.main(["generate", "--output", str(output)]) == 0
    assert output.exists()
    assert cli_v2.main(["validate-labels", "--dataset", str(output)]) == 0
