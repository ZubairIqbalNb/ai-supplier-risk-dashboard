"""Ownership graph representation, traversal, and rejection tests for v2."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from supplier_risk.data.contracts_v2 import OwnershipGraphV2
from supplier_risk.graph.errors import GraphDataIntegrityError
from supplier_risk.graph.schema_v2 import (
    GraphEdgeRowV2,
    GraphNodeRowV2,
    GraphPlanV2,
    build_graph_plan_v2,
    owner_chain,
    traverse_chain,
    validate_graph_plan_v2,
)
from tests.v2_support import edge, owner


def _node_row(
    node_id: str, status: str = "CLEAR", reason: str = "NONE"
) -> GraphNodeRowV2:
    return GraphNodeRowV2(
        id=node_id,
        name="Fixture Owner",
        risk_status=status,
        risk_reason=reason,
    )


def _edge_row(from_id: str, to_id: str, percentage: float = 100.0) -> GraphEdgeRowV2:
    return GraphEdgeRowV2(
        from_id=from_id,
        to_id=to_id,
        relationship_type="OWNED_BY",
        ownership_percentage=percentage,
    )


def test_direct_owner_risk(v2_dataset) -> None:
    chain = owner_chain(v2_dataset.record("SUP-008"))
    assert chain.depth == 1
    assert chain.has_flagged_owner
    assert chain.flagged_owners[0].owner_id == "ORG-007"
    assert chain.flagged_owners[0].risk_reason == "SANCTIONS_ADJACENT"
    assert chain.flagged_owners[0].hops == 1


def test_two_hop_owner_risk(v2_dataset) -> None:
    chain = owner_chain(v2_dataset.record("SUP-009"))
    assert chain.depth == 2
    assert [hop.owner_id for hop in chain.hops] == ["ORG-008", "ORG-009"]
    assert chain.flagged_owners[0].owner_id == "ORG-009"
    assert chain.flagged_owners[0].hops == 2
    assert chain.flagged_owners[0].risk_reason == "EXPORT_CONTROL_VIOLATION"


def test_clear_two_hop_ownership_is_not_risk(v2_dataset) -> None:
    chain = owner_chain(v2_dataset.record("SUP-020"))
    assert chain.depth == 2
    assert not chain.has_flagged_owner
    assert [hop.risk_status for hop in chain.hops] == ["CLEAR", "CLEAR"]


def test_supplier_022_chain_shape(v2_dataset) -> None:
    chain = owner_chain(v2_dataset.record("SUP-022"))
    assert [hop.owner_id for hop in chain.hops] == ["ORG-019", "ORG-020"]
    assert [hop.ownership_percentage for hop in chain.hops] == [100.0, 90.0]
    assert chain.flagged_owners[0].owner_id == "ORG-020"


def test_missing_owner_endpoint_rejected() -> None:
    plan = GraphPlanV2(
        supplier_ids=("SUP-001",),
        nodes=(_node_row("ORG-001"),),
        edges=(_edge_row("SUP-001", "ORG-001"), _edge_row("ORG-001", "ORG-999")),
    )
    with pytest.raises(GraphDataIntegrityError, match="unknown owner endpoint"):
        validate_graph_plan_v2(plan)


def test_duplicate_owner_id_rejected() -> None:
    plan = GraphPlanV2(
        supplier_ids=("SUP-001",),
        nodes=(_node_row("ORG-001"), _node_row("ORG-001")),
        edges=(_edge_row("SUP-001", "ORG-001"),),
    )
    with pytest.raises(GraphDataIntegrityError, match="owner ids must be unique"):
        validate_graph_plan_v2(plan)


def test_cyclic_ownership_rejected() -> None:
    plan = GraphPlanV2(
        supplier_ids=("SUP-001",),
        nodes=(_node_row("ORG-001"), _node_row("ORG-002")),
        edges=(
            _edge_row("SUP-001", "ORG-001"),
            _edge_row("ORG-001", "ORG-002"),
            _edge_row("ORG-002", "ORG-001"),
        ),
    )
    with pytest.raises(GraphDataIntegrityError, match="cyclic ownership chain"):
        validate_graph_plan_v2(plan)


def test_invalid_relationship_direction_rejected() -> None:
    # The edge must point from the owned entity up to an ORG owner, so an edge
    # whose target is a supplier has no resolvable owner endpoint.
    with pytest.raises(ValidationError, match="unknown owner endpoint"):
        OwnershipGraphV2(
            nodes=(owner("ORG-001"),),
            edges=(edge("ORG-001", "SUP-001"),),
        )


@pytest.mark.parametrize("percentage", [0.0, -5.0, 100.5, 250.0])
def test_invalid_ownership_percentage_rejected(percentage: float) -> None:
    with pytest.raises(ValidationError):
        edge("SUP-001", "ORG-001", percentage)


@pytest.mark.parametrize("percentage", [0.01, 0.5, 50.0, 99.99, 100.0])
def test_valid_ownership_percentage_boundaries(percentage: float) -> None:
    built = edge("SUP-001", "ORG-001", percentage)
    assert built.ownership_percentage == percentage


def test_self_referential_edge_rejected() -> None:
    with pytest.raises(ValidationError, match="cannot point at its own source"):
        edge("ORG-001", "ORG-001", 100.0)


def test_three_hop_fixture_is_traversed() -> None:
    """A standalone fixture, not one of the 24 benchmark suppliers."""
    nodes = (
        owner("ORG-901", name="Fixture Hop One"),
        owner("ORG-902", name="Fixture Hop Two"),
        owner(
            "ORG-903",
            name="Fixture Hop Three",
            risk_status="FLAGGED",
            risk_reason="FORCED_LABOR_EXPOSURE",
        ),
    )
    edges = (
        edge("SUP-099", "ORG-901", 100.0),
        edge("ORG-901", "ORG-902", 75.0),
        edge("ORG-902", "ORG-903", 51.0),
    )
    chain = traverse_chain("SUP-099", nodes, edges)
    assert chain.depth == 3
    assert [hop.hops for hop in chain.hops] == [1, 2, 3]
    assert chain.has_flagged_owner
    assert chain.flagged_owners[0].owner_id == "ORG-903"
    assert chain.flagged_owners[0].hops == 3
    assert chain.flagged_owners[0].risk_reason == "FORCED_LABOR_EXPOSURE"


def test_four_hop_chain_is_rejected() -> None:
    plan = GraphPlanV2(
        supplier_ids=("SUP-001",),
        nodes=(
            _node_row("ORG-001"),
            _node_row("ORG-002"),
            _node_row("ORG-003"),
            _node_row("ORG-004"),
        ),
        edges=(
            _edge_row("SUP-001", "ORG-001"),
            _edge_row("ORG-001", "ORG-002"),
            _edge_row("ORG-002", "ORG-003"),
            _edge_row("ORG-003", "ORG-004"),
        ),
    )
    with pytest.raises(GraphDataIntegrityError, match="exceeds 3 hops"):
        validate_graph_plan_v2(plan)


def test_traversal_is_bounded_at_three_hops() -> None:
    nodes = (
        owner("ORG-911"),
        owner("ORG-912"),
        owner("ORG-913"),
        owner(
            "ORG-914",
            risk_status="FLAGGED",
            risk_reason="SANCTIONS_ADJACENT",
        ),
    )
    edges = (
        edge("SUP-098", "ORG-911"),
        edge("ORG-911", "ORG-912"),
        edge("ORG-912", "ORG-913"),
        edge("ORG-913", "ORG-914"),
    )
    chain = traverse_chain("SUP-098", nodes, edges)
    assert chain.depth == 3
    assert not chain.has_flagged_owner


def test_canonical_plan_has_unique_owners_and_valid_endpoints(v2_dataset) -> None:
    plan = build_graph_plan_v2(v2_dataset)
    assert len(plan.owner_ids) == len(set(plan.owner_ids))
    assert set(plan.supplier_ids) == {f"SUP-{number:03d}" for number in range(1, 25)}
    assert len(plan.edges) == sum(
        len(record.graph.edges) for record in v2_dataset.suppliers
    )
