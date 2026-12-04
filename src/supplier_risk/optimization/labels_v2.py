"""Deterministic v2 label policy (``module7.labels.v2``).

This is an additive policy. ``module7.labels.v1`` is untouched and keeps flagging
on a single HIGH complaint.

The v2 policy is a pure function of one supplier's planted source facts:

- ``R_OWNER``: FLAG when any owner reachable within three outgoing ``OWNED_BY``
  hops has ``risk_status == FLAGGED``. Ownership percentage never matters.
- ``R_METRIC``: FLAG when ``defect_rate > 0.02`` or
  ``on_time_delivery_rate < 0.85``. Both boundaries are strict.
- ``R_COMPLAINT``: FLAG when at least two HIGH-severity complaints exist.
- Default: ``APPROVE``.

It never reads a DSPy prediction, an LLM response, a retrieval ranking, an
archetype code, an existing gold label, or any evaluation metadata.
"""

from __future__ import annotations

from typing import Final

from supplier_risk.data.contracts_v2 import (
    MAX_OWNER_HOPS_V2,
    SupplierDatasetV2,
    SupplierRecordV2,
)
from supplier_risk.decision.verdict import Verdict
from supplier_risk.graph.schema_v2 import owner_chain

LABEL_POLICY_VERSION_V2: Final = "module7.labels.v2"

MAX_OWNER_HOPS: Final = MAX_OWNER_HOPS_V2
MAX_DEFECT_RATE: Final = 0.02
MIN_ON_TIME_DELIVERY_RATE: Final = 0.85
MIN_HIGH_COMPLAINTS_TO_FLAG: Final = 2

RULE_OWNER: Final = "R_OWNER"
RULE_METRIC: Final = "R_METRIC"
RULE_COMPLAINT: Final = "R_COMPLAINT"

DEFAULT_VERDICT_V2: Final = "APPROVE"


def triggered_rules_v2(record: SupplierRecordV2) -> tuple[str, ...]:
    """Return the v2 rules that fire for one supplier record, in rule order.

    Firing every rule (rather than stopping at the first) keeps ablated rule
    explanations auditable. Order is deterministic.
    """
    rules: list[str] = []
    if owner_chain(record).has_flagged_owner:
        rules.append(RULE_OWNER)
    metrics = record.delivery_metrics
    if (
        metrics.defect_rate > MAX_DEFECT_RATE
        or metrics.on_time_delivery_rate < MIN_ON_TIME_DELIVERY_RATE
    ):
        rules.append(RULE_METRIC)
    if record.high_complaint_count >= MIN_HIGH_COMPLAINTS_TO_FLAG:
        rules.append(RULE_COMPLAINT)
    return tuple(rules)


def expected_verdict_v2(record: SupplierRecordV2) -> Verdict:
    """Return the deterministic v2 expected verdict for one supplier record.

    Args:
        record: A validated v2 supplier record. Partition membership and the
            manifest gold label are not read.
    """
    return "FLAG" if triggered_rules_v2(record) else DEFAULT_VERDICT_V2


def label_dataset_v2(dataset: SupplierDatasetV2) -> dict[str, Verdict]:
    """Return ``{supplier_id: computed verdict}`` for every supplier, in order."""
    return {
        record.supplier_id: expected_verdict_v2(record) for record in dataset.suppliers
    }


def label_policy_constants() -> dict[str, object]:
    """Return the v2 rule constants in the manifest's ``label_policy_rules`` shape.

    A test asserts this mapping equals the manifest block, so the code and the
    manifest cannot drift apart.
    """
    return {
        "version": LABEL_POLICY_VERSION_V2,
        "R_OWNER": {
            "flag_if": (
                "any owner reachable within <=3 OWNED_BY hops has risk_status FLAGGED"
            ),
            "ignores_ownership_percentage": True,
            "max_hops": MAX_OWNER_HOPS,
        },
        "R_METRIC": {
            "flag_if": "defect_rate > 0.02 OR on_time_delivery_rate < 0.85",
            "thresholds": {
                "max_defect_rate": MAX_DEFECT_RATE,
                "min_on_time_delivery_rate": MIN_ON_TIME_DELIVERY_RATE,
            },
        },
        "R_COMPLAINT": {
            "flag_if": "count(complaints with severity HIGH) >= 2",
            "thresholds": {"min_high_complaints_to_flag": MIN_HIGH_COMPLAINTS_TO_FLAG},
        },
        "default": DEFAULT_VERDICT_V2,
    }


def label_policy_description_v2() -> dict[str, object]:
    """Return serializable label-policy metadata for reporting and artifacts."""
    return {
        "policy_version": LABEL_POLICY_VERSION_V2,
        "max_owner_hops": MAX_OWNER_HOPS,
        "max_defect_rate": MAX_DEFECT_RATE,
        "min_on_time_delivery_rate": MIN_ON_TIME_DELIVERY_RATE,
        "min_high_complaints_to_flag": MIN_HIGH_COMPLAINTS_TO_FLAG,
        "rules": [RULE_OWNER, RULE_METRIC, RULE_COMPLAINT],
        "default": DEFAULT_VERDICT_V2,
    }
