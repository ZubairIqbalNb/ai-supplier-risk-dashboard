"""Deterministic training-demonstration selection and split-metadata isolation.

These tests never invoke the optimizer or a model. They assert the order the CLI
will hand to ``BootstrapFewShot``, that only training suppliers are offered, and
that no split identity leaks into a model-facing context.
"""

from __future__ import annotations

import re
from types import SimpleNamespace

import pytest

from supplier_risk.optimization.errors import OptimizationError
from supplier_risk.optimization.examples_v2 import (
    SIGNATURE_INPUTS_V2,
    TRAINING_SELECTION_ORDER,
    build_v2_example_set,
    build_v2_partition_examples,
    validate_training_selection_order,
)
from supplier_risk.optimization.optimizer import OptimizerSettings

SPLIT_TOKEN = re.compile(r"\b(train|dev|held_out)\b")


def test_training_partition_starts_with_the_deterministic_selection(
    v2_dataset, v2_manifest
) -> None:
    example_sets = build_v2_partition_examples(v2_dataset, v2_manifest)
    train_ids = example_sets["train"].supplier_ids

    assert train_ids[:6] == TRAINING_SELECTION_ORDER
    # The rest of the training partition still follows, so the optimizer can use
    # it if a bootstrap is skipped.
    assert len(train_ids) == 14
    assert set(train_ids) == set(v2_manifest.supplier_ids_for("train"))


def test_selection_is_deterministic(v2_dataset, v2_manifest) -> None:
    first = build_v2_partition_examples(v2_dataset, v2_manifest)["train"].supplier_ids
    second = build_v2_partition_examples(v2_dataset, v2_manifest)["train"].supplier_ids

    assert first == second
    assert first[:6] == TRAINING_SELECTION_ORDER


def test_selection_covers_both_labels_and_multiple_archetypes(v2_manifest) -> None:
    suppliers = [v2_manifest.supplier(supplier_id) for supplier_id in TRAINING_SELECTION_ORDER]
    labels = {supplier.gold_label for supplier in suppliers}
    archetypes = {supplier.archetype for supplier in suppliers}

    assert labels == {"APPROVE", "FLAG"}
    assert archetypes == {
        "ARCH_CLEAN",
        "ARCH_CLEAR_PARENT_2HOP",
        "ARCH_CONFLICTED_MITIGATED",
        "ARCH_HIDDEN_PARENT",
        "ARCH_COMPLAINT_HEAVY",
        "ARCH_BAD_NUMBERS",
    }
    assert len(archetypes) == 6


def test_selection_contains_only_training_suppliers(v2_manifest) -> None:
    train_ids = set(v2_manifest.supplier_ids_for("train"))
    dev_ids = set(v2_manifest.supplier_ids_for("dev"))
    held_out_ids = set(v2_manifest.supplier_ids_for("held_out"))

    assert set(TRAINING_SELECTION_ORDER) <= train_ids
    assert not set(TRAINING_SELECTION_ORDER) & dev_ids
    assert not set(TRAINING_SELECTION_ORDER) & held_out_ids


def test_validate_training_selection_rejects_a_dev_only_manifest() -> None:
    stub = SimpleNamespace(
        supplier_ids_for=lambda partition: ("SUP-015",) if partition == "train" else ()
    )

    with pytest.raises(OptimizationError, match="non-training suppliers"):
        validate_training_selection_order(stub)  # type: ignore[arg-type]


def test_build_rejects_a_selection_outside_the_partition(v2_dataset, v2_manifest) -> None:
    with pytest.raises(OptimizationError, match="not in partition"):
        build_v2_example_set(
            v2_dataset, v2_manifest, "train", order=("SUP-015",)
        )


def test_build_rejects_a_duplicated_selection(v2_dataset, v2_manifest) -> None:
    with pytest.raises(OptimizationError, match="duplicates"):
        build_v2_example_set(
            v2_dataset, v2_manifest, "train", order=("SUP-001", "SUP-001")
        )


def test_explicit_order_is_applied_before_the_limit(v2_dataset, v2_manifest) -> None:
    example_set = build_v2_example_set(
        v2_dataset,
        v2_manifest,
        "train",
        order=TRAINING_SELECTION_ORDER,
        limit=3,
    )

    assert example_set.supplier_ids == TRAINING_SELECTION_ORDER[:3]


def test_every_partition_exposes_only_the_three_source_inputs(
    v2_dataset, v2_manifest
) -> None:
    prohibited = set(v2_manifest.dspy_example_contract.prohibited_input_fields)
    for partition in ("train", "dev", "held_out"):
        example_set = build_v2_example_set(v2_dataset, v2_manifest, partition)
        for example in example_set.dspy_examples():
            inputs = example.inputs()
            assert set(inputs) == set(SIGNATURE_INPUTS_V2)
            assert "expected_verdict" not in inputs
            assert "supplier_id" not in inputs
            for value in inputs.values():
                assert isinstance(value, str)
                for token in prohibited:
                    assert token not in value


@pytest.mark.parametrize("partition", ["train", "dev", "held_out"])
def test_no_split_identity_reaches_a_model_context(
    v2_dataset, v2_manifest, partition: str
) -> None:
    example_set = build_v2_example_set(v2_dataset, v2_manifest, partition)

    for example in example_set.dspy_examples():
        for field, value in example.inputs().items():
            assert "partition=" not in value, f"partition field leaked into {field}"
            match = SPLIT_TOKEN.search(value)
            assert match is None, f"split token {match.group(0)!r} leaked into {field}"


def test_default_optimizer_requests_six_bootstrapped_demos() -> None:
    settings = OptimizerSettings()

    assert settings.max_bootstrapped_demos == 6
    assert settings.max_labeled_demos == 0
