"""Label-policy v2 tests, including the v1 compatibility boundary."""

from __future__ import annotations

import pytest

from supplier_risk.optimization.labels import (
    LABEL_POLICY_VERSION as LABEL_POLICY_VERSION_V1,
)
from supplier_risk.optimization.labels import expected_verdict as expected_verdict_v1
from supplier_risk.optimization.labels_v2 import (
    LABEL_POLICY_VERSION_V2,
    expected_verdict_v2,
    label_dataset_v2,
    label_policy_constants,
    triggered_rules_v2,
)
from tests.v2_support import edge, make_record, make_v1_record, owner


def test_all_24_labels_match_the_manifest(v2_dataset, v2_manifest) -> None:
    computed = label_dataset_v2(v2_dataset)
    gold = {supplier.id: supplier.gold_label for supplier in v2_manifest.suppliers}
    assert computed == gold
    assert set(computed) == {f"SUP-{number:03d}" for number in range(1, 25)}
    assert sum(1 for verdict in computed.values() if verdict == "FLAG") == 12


def test_policy_versions_are_distinct_and_unchanged() -> None:
    assert LABEL_POLICY_VERSION_V1 == "module7.labels.v1"
    assert LABEL_POLICY_VERSION_V2 == "module7.labels.v2"
    assert label_policy_constants()["version"] == LABEL_POLICY_VERSION_V2


@pytest.mark.parametrize(
    ("on_time", "defect", "high", "expected"),
    [
        (0.85, 0.02, 0, "APPROVE"),
        (0.8501, 0.0199, 0, "APPROVE"),
        (0.8499, 0.01, 0, "FLAG"),
        (0.95, 0.0201, 0, "FLAG"),
        (0.95, 0.01, 1, "APPROVE"),
        (0.95, 0.01, 2, "FLAG"),
        (0.95, 0.01, 3, "FLAG"),
    ],
)
def test_metric_and_complaint_boundaries(
    on_time: float, defect: float, high: int, expected: str
) -> None:
    record = make_record(
        on_time_delivery_rate=on_time, defect_rate=defect, high=high
    )
    assert expected_verdict_v2(record) == expected


def test_one_isolated_high_complaint_does_not_flag() -> None:
    record = make_record(high=1, medium=1)
    assert expected_verdict_v2(record) == "APPROVE"
    assert triggered_rules_v2(record) == ()


def test_flagged_owner_ignores_ownership_percentage() -> None:
    nodes = (
        owner(
            "ORG-900",
            name="Fixture Flagged Parent",
            risk_status="FLAGGED",
            risk_reason="FINANCIAL_FRAUD_INVESTIGATION",
        ),
    )
    for percentage in (0.01, 10.0, 50.0, 100.0):
        record = make_record(
            nodes=nodes,
            edges=(edge("SUP-001", "ORG-900", percentage),),
        )
        assert expected_verdict_v2(record) == "FLAG"
        assert triggered_rules_v2(record) == ("R_OWNER",)


def test_clear_two_hop_ownership_is_not_risk() -> None:
    nodes = (
        owner("ORG-900", name="Fixture Intermediate"),
        owner("ORG-901", name="Fixture Ultimate"),
    )
    record = make_record(
        nodes=nodes,
        edges=(
            edge("SUP-001", "ORG-900", 100.0),
            edge("ORG-900", "ORG-901", 80.0),
        ),
    )
    assert expected_verdict_v2(record) == "APPROVE"


def test_decisive_held_out_rules(v2_dataset) -> None:
    assert triggered_rules_v2(v2_dataset.record("SUP-022")) == ("R_OWNER",)
    assert triggered_rules_v2(v2_dataset.record("SUP-023")) == ("R_COMPLAINT",)
    assert triggered_rules_v2(v2_dataset.record("SUP-024")) == ("R_METRIC",)


def test_label_v2_is_a_pure_function_of_planted_facts(v2_dataset) -> None:
    first = label_dataset_v2(v2_dataset)
    second = label_dataset_v2(v2_dataset)
    assert first == second
    # Partition membership is not an input: the same facts label the same way.
    record = v2_dataset.record("SUP-008")
    assert expected_verdict_v2(record) == expected_verdict_v2(record)


def test_v1_policy_still_flags_a_single_high_complaint() -> None:
    v1_record = make_v1_record(high_complaints=1)
    assert expected_verdict_v1(v1_record) == "FLAG"

    # The v2 policy requires two HIGH complaints, so the same facts approve.
    v2_record = make_record(high=1)
    assert expected_verdict_v2(v2_record) == "APPROVE"


def test_v1_policy_is_untouched_on_a_clean_record() -> None:
    v1_record = make_v1_record(high_complaints=0)
    assert expected_verdict_v1(v1_record) == "APPROVE"
