"""Shared builders for the Module 7 v2 tests.

Importing this module builds no dataset, reads no manifest, and touches no
service; each helper constructs one small, explicit fixture object.
"""

from __future__ import annotations

from datetime import date
from typing import Literal

from supplier_risk.contracts import (
    Complaint,
    Contract,
    DeliveryMetrics,
    OwnershipLink,
    Partition,
    SupplierProfile,
    SupplierRecord,
    partition_for_supplier_id,
)
from supplier_risk.data.contracts_v2 import (
    ComplaintV2,
    ContractV2,
    DeliveryMetricsV2,
    OwnerNodeV2,
    OwnershipEdgeV2,
    OwnershipGraphV2,
    SupplierProfileV2,
    SupplierRecordV2,
)

Severity = Literal["HIGH", "MEDIUM", "LOW"]


def supplier_number(supplier_id: str) -> int:
    return int(supplier_id.rsplit("-", maxsplit=1)[1])


def owner(
    node_id: str = "ORG-900",
    *,
    name: str = "Fixture Owner",
    risk_status: Literal["CLEAR", "FLAGGED"] = "CLEAR",
    risk_reason: str = "NONE",
) -> OwnerNodeV2:
    """Build one validated owner node."""
    return OwnerNodeV2(
        id=node_id,
        name=name,
        risk_status=risk_status,
        risk_reason=risk_reason,
    )


def edge(
    from_id: str, to_id: str, percentage: float = 100.0
) -> OwnershipEdgeV2:
    """Build one validated ``OWNED_BY`` edge."""
    return OwnershipEdgeV2.model_validate(
        {
            "from": from_id,
            "to": to_id,
            "relationship_type": "OWNED_BY",
            "ownership_percentage": percentage,
        }
    )


def make_record(
    supplier_id: str = "SUP-001",
    *,
    partition: Partition | None = None,
    on_time_delivery_rate: float = 0.95,
    defect_rate: float = 0.01,
    high: int = 0,
    medium: int = 0,
    low: int = 0,
    nodes: tuple[OwnerNodeV2, ...] = (),
    edges: tuple[OwnershipEdgeV2, ...] = (),
    theme: str = "ROUTINE_DELAY_NOTES",
) -> SupplierRecordV2:
    """Build one v2 supplier record with explicit planted facts."""
    number = supplier_number(supplier_id)
    severities: list[Severity] = ["HIGH"] * high + ["MEDIUM"] * medium + ["LOW"] * low
    complaints = tuple(
        ComplaintV2(
            complaint_id=f"CMP-{number:03d}-{index:02d}",
            supplier_id=supplier_id,
            received_date=date(2024, 1, 1),
            severity=severity,
            category="QUALITY",
            theme=theme,
            complaint_text=(
                "A neutral fixture note was recorded for this supplier after a "
                "routine review of the delivery paperwork."
            ),
        )
        for index, severity in enumerate(severities, start=1)
    )
    return SupplierRecordV2(
        profile=SupplierProfileV2(
            supplier_id=supplier_id,
            legal_name=f"Fixture Supplier {number:03d}",
            country_code="GB",
            sector="electronics",
            founded_year=1990,
            employee_count=250,
        ),
        partition=(
            partition_for_supplier_id(supplier_id) if partition is None else partition
        ),
        delivery_metrics=DeliveryMetricsV2(
            supplier_id=supplier_id,
            reporting_period="FY2025",
            on_time_delivery_rate=on_time_delivery_rate,
            defect_rate=defect_rate,
            average_lead_time_days=21.5,
            orders_fulfilled=900,
        ),
        contracts=(
            ContractV2(
                contract_id=f"CON-{number:03d}-01",
                supplier_id=supplier_id,
                contract_type="MASTER_SUPPLY",
                effective_date=date(2023, 1, 1),
                expiry_date=date(2026, 1, 1),
                annual_value_usd=1_000_000,
                contract_text=(
                    "Neutral fixture master supply agreement text used only by the "
                    "v2 contract tests."
                ),
            ),
        ),
        complaints=complaints,
        graph=OwnershipGraphV2(nodes=nodes, edges=edges),
    )


def make_v1_record(*, high_complaints: int = 0) -> SupplierRecord:
    """Build one v1 record, used to prove the v1 label policy is unchanged."""
    complaints = tuple(
        Complaint(
            complaint_id=f"CMP-001-{index:02d}",
            supplier_id="SUP-001",
            received_date=date(2024, 1, 1),
            severity="HIGH",
            category="QUALITY",
            complaint_text=(
                "A neutral fixture complaint used only by the v1 regression test."
            ),
        )
        for index in range(1, high_complaints + 1)
    )
    return SupplierRecord(
        profile=SupplierProfile(
            supplier_id="SUP-001",
            legal_name="Fixture Supplier Ltd",
            country_code="GB",
            sector="electronics",
            founded_year=1990,
            employee_count=250,
        ),
        partition="train",
        delivery_metrics=DeliveryMetrics(
            supplier_id="SUP-001",
            reporting_period="FY2025",
            on_time_delivery_rate=0.95,
            defect_rate=0.01,
            average_lead_time_days=21.5,
            orders_fulfilled=900,
        ),
        contracts=(
            Contract(
                contract_id="CON-001-01",
                supplier_id="SUP-001",
                contract_type="MASTER_SUPPLY",
                effective_date=date(2023, 1, 1),
                expiry_date=date(2026, 1, 1),
                annual_value_usd=1_000_000,
                contract_text=(
                    "Neutral fixture master supply agreement text used only by the "
                    "v1 regression test."
                ),
            ),
        ),
        complaints=complaints,
        ownership=OwnershipLink(
            parent_company_id="ORG-900",
            parent_company_name="Fixture Parent Holdings",
            child_supplier_id="SUP-001",
            ownership_percentage=100.0,
            relationship_type="SUBSIDIARY_OF",
        ),
    )
