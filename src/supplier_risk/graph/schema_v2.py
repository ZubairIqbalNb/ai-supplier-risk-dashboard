"""Ownership graph representation, validation, and traversal for Module 7 v2.

The v2 manifest uses the relationship convention::

    (owned)-[:OWNED_BY {ownership_percentage}]->(owner)

so an edge starts at the owned entity (a supplier or an intermediate owner) and
points at its owner. Traversal therefore follows *outgoing* ``OWNED_BY`` edges
from the supplier, at most :data:`supplier_risk.data.contracts_v2.MAX_OWNER_HOPS_V2`
times, and evaluates owner risk at hops 1, 2, and 3.

Traversal is a pure, deterministic function of the validated graph facts. It never
creates risk from ownership *structure*: a deep chain of CLEAR owners is not
evidence of risk, and the ownership percentage never affects the owner-risk rule.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

from supplier_risk.data.contracts_v2 import (
    MAX_OWNER_HOPS_V2,
    OwnerNodeV2,
    OwnershipEdgeV2,
    SupplierDatasetV2,
    SupplierRecordV2,
)
from supplier_risk.graph.errors import GraphDataIntegrityError

OWNED_BY_RELATIONSHIP: Final = "OWNED_BY"


@dataclass(frozen=True, slots=True)
class OwnerRiskHop:
    """One reachable owner on a supplier's ownership chain."""

    owner_id: str
    owner_name: str
    risk_status: str
    risk_reason: str
    hops: int
    ownership_percentage: float

    @property
    def flagged(self) -> bool:
        """True when this owner is FLAGGED in the planted graph data."""
        return self.risk_status == "FLAGGED"


@dataclass(frozen=True, slots=True)
class OwnershipChainV2:
    """The bounded, ordered ownership chain for one supplier."""

    supplier_id: str
    hops: tuple[OwnerRiskHop, ...]

    @property
    def flagged_owners(self) -> tuple[OwnerRiskHop, ...]:
        """Every reachable owner with a FLAGGED risk status."""
        return tuple(hop for hop in self.hops if hop.flagged)

    @property
    def has_flagged_owner(self) -> bool:
        """True when any owner within the bounded traversal is FLAGGED."""
        return bool(self.flagged_owners)

    @property
    def depth(self) -> int:
        """The number of owner hops followed from the supplier."""
        return len(self.hops)


@dataclass(frozen=True, slots=True)
class GraphNodeRowV2:
    """One owner node ready for ingestion."""

    id: str
    name: str
    risk_status: str
    risk_reason: str


@dataclass(frozen=True, slots=True)
class GraphEdgeRowV2:
    """One ownership edge ready for ingestion, owned -> owner."""

    from_id: str
    to_id: str
    relationship_type: str
    ownership_percentage: float


@dataclass(frozen=True, slots=True)
class GraphPlanV2:
    """Everything one v2 graph ingestion run writes, in deterministic order."""

    supplier_ids: tuple[str, ...]
    nodes: tuple[GraphNodeRowV2, ...]
    edges: tuple[GraphEdgeRowV2, ...]

    @property
    def owner_ids(self) -> tuple[str, ...]:
        return tuple(node.id for node in self.nodes)


def build_graph_plan_v2(dataset: SupplierDatasetV2) -> GraphPlanV2:
    """Build and validate the deterministic v2 graph write plan.

    Raises:
        GraphDataIntegrityError: if owner ids repeat with different facts, an
            endpoint does not resolve, a chain is cyclic, or a chain exceeds the
            three-hop bound.
    """
    nodes: dict[str, GraphNodeRowV2] = {}
    edges: list[GraphEdgeRowV2] = []
    supplier_ids = tuple(sorted(record.supplier_id for record in dataset.suppliers))

    for record in sorted(dataset.suppliers, key=lambda item: item.supplier_id):
        for node in record.graph.nodes:
            candidate = GraphNodeRowV2(
                id=node.id,
                name=node.name,
                risk_status=node.risk_status,
                risk_reason=node.risk_reason,
            )
            known = nodes.get(node.id)
            if known is None:
                nodes[node.id] = candidate
            elif known != candidate:
                raise GraphDataIntegrityError(
                    f"owner node {node.id} has conflicting planted facts"
                )
        for edge in record.graph.edges:
            edges.append(
                GraphEdgeRowV2(
                    from_id=edge.from_id,
                    to_id=edge.to_id,
                    relationship_type=edge.relationship_type,
                    ownership_percentage=edge.ownership_percentage,
                )
            )

    plan = GraphPlanV2(
        supplier_ids=supplier_ids,
        nodes=tuple(nodes[node_id] for node_id in sorted(nodes)),
        edges=tuple(
            sorted(edges, key=lambda row: (row.from_id, row.to_id, row.relationship_type))
        ),
    )
    validate_graph_plan_v2(plan)
    return plan


def validate_graph_plan_v2(plan: GraphPlanV2) -> None:
    """Validate unique owners, resolvable endpoints, acyclicity, and depth.

    Raises:
        GraphDataIntegrityError: with every problem found, joined into one message.
    """
    issues: list[str] = []
    supplier_ids = set(plan.supplier_ids)
    owner_ids = {node.id for node in plan.nodes}
    if not plan.supplier_ids:
        issues.append("graph plan contains no suppliers")
    if len(owner_ids) != len(plan.nodes):
        issues.append("owner ids must be unique across the complete graph")

    adjacency: dict[str, list[str]] = {}
    for edge in plan.edges:
        if edge.relationship_type != OWNED_BY_RELATIONSHIP:
            issues.append(f"unsupported relationship type: {edge.relationship_type!r}")
        if edge.from_id not in supplier_ids and edge.from_id not in owner_ids:
            issues.append(f"unknown owned endpoint: {edge.from_id}")
        if edge.to_id not in owner_ids:
            issues.append(f"unknown owner endpoint: {edge.to_id}")
        if edge.from_id == edge.to_id:
            issues.append(f"self-referential ownership edge: {edge.from_id}")
        if not 0.0 < edge.ownership_percentage <= 100.0:
            issues.append(
                f"ownership percentage for {edge.from_id} -> {edge.to_id} must be "
                "in (0, 100]"
            )
        adjacency.setdefault(edge.from_id, []).append(edge.to_id)

    for source, targets in adjacency.items():
        if len(targets) > 1:
            issues.append(f"entity {source} has more than one owner edge")

    for supplier_id in sorted(supplier_ids):
        seen: set[str] = set()
        current = supplier_id
        hops = 0
        while True:
            targets = adjacency.get(current) or []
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
            current = target

    if issues:
        raise GraphDataIntegrityError("; ".join(issues))


def traverse_chain(
    supplier_id: str,
    nodes: Sequence[OwnerNodeV2],
    edges: Sequence[OwnershipEdgeV2],
    *,
    max_hops: int = MAX_OWNER_HOPS_V2,
) -> OwnershipChainV2:
    """Follow outgoing ``OWNED_BY`` edges from ``supplier_id``.

    Args:
        supplier_id: The supplier (or, for a fixture, entity) to start from.
        nodes: The owner nodes declared for this graph.
        edges: The ownership edges declared for this graph.
        max_hops: Maximum number of owner hops to follow.

    Raises:
        GraphDataIntegrityError: if an endpoint does not resolve, an entity has
            more than one owner edge, or the chain is cyclic.
    """
    if max_hops < 1:
        raise ValueError("max_hops must be a positive integer")

    by_id: dict[str, OwnerNodeV2] = {node.id: node for node in nodes}
    outgoing: dict[str, OwnershipEdgeV2] = {}
    for candidate in edges:
        if candidate.from_id in outgoing:
            raise GraphDataIntegrityError(
                f"entity {candidate.from_id} has more than one owner edge"
            )
        outgoing[candidate.from_id] = candidate

    hops: list[OwnerRiskHop] = []
    seen: set[str] = {supplier_id}
    current = supplier_id
    while len(hops) < max_hops:
        edge = outgoing.get(current)
        if edge is None:
            break
        node = by_id.get(edge.to_id)
        if node is None:
            raise GraphDataIntegrityError(
                f"ownership endpoint {edge.to_id} does not resolve for {supplier_id}"
            )
        if node.id in seen:
            raise GraphDataIntegrityError(f"cyclic ownership chain from {supplier_id}")
        seen.add(node.id)
        hops.append(
            OwnerRiskHop(
                owner_id=node.id,
                owner_name=node.name,
                risk_status=node.risk_status,
                risk_reason=node.risk_reason,
                hops=len(hops) + 1,
                ownership_percentage=edge.ownership_percentage,
            )
        )
        current = node.id
    return OwnershipChainV2(supplier_id=supplier_id, hops=tuple(hops))


def owner_chain(
    record: SupplierRecordV2,
    *,
    max_hops: int = MAX_OWNER_HOPS_V2,
) -> OwnershipChainV2:
    """Return the bounded ownership chain for one supplier record."""
    return traverse_chain(
        record.supplier_id,
        record.graph.nodes,
        record.graph.edges,
        max_hops=max_hops,
    )


def owner_chain_for_id(
    dataset: SupplierDatasetV2, supplier_id: str
) -> OwnershipChainV2:
    """Return the bounded ownership chain for one supplier id in ``dataset``."""
    return owner_chain(dataset.record(supplier_id))


def chain_has_flagged_owner(chain: OwnershipChainV2) -> bool:
    """Return True when any owner within the bounded chain is FLAGGED."""
    return chain.has_flagged_owner


def format_owner_chain(chain: OwnershipChainV2) -> str:
    """Format a chain deterministically, preserving edge direction."""
    lines = [
        (
            f"[GRAPH] supplier={chain.supplier_id} scope=ownership-chain "
            f"direction=owned->owner max_hops={MAX_OWNER_HOPS_V2} "
            f"depth={chain.depth}"
        )
    ]
    if not chain.hops:
        lines.append("No ownership relationships were found within 3 hops.")
        return "\n".join(lines)
    previous = chain.supplier_id
    for hop in chain.hops:
        lines.append(
            f"{hop.hops}. hop={hop.hops} {previous} "
            f"-[OWNED_BY {hop.ownership_percentage:.1f}%]-> "
            f'{hop.owner_id} "{hop.owner_name}" '
            f"risk_status={hop.risk_status} risk_reason={hop.risk_reason}"
        )
        previous = hop.owner_id
    return "\n".join(lines)
