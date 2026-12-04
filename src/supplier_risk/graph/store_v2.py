"""Neo4j-backed v2 ownership graph store.

This is the additive v2 path. The Module 4 store in
:mod:`supplier_risk.graph.store` and its ``SUBSIDIARY_OF`` /
``JOINT_VENTURE_WITH`` model are untouched.

The v2 graph uses one relationship type, ``OWNED_BY``, stored as
``(owned)-[:OWNED_BY {ownership_percentage}]->(owner)``. Ingestion is
idempotent: nodes are merged on their stable key, edges are merged on their
endpoints, and only the percentage is updated. Supplier ids and owner ids are
always passed as query parameters; only the fixed, code-owned hop bound is part
of the query text.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any, Final, Self, TypeVar, cast

from neo4j import Driver, GraphDatabase, Transaction
from neo4j.exceptions import (
    AuthError,
    ConfigurationError,
    DriverError,
    Neo4jError,
    ServiceUnavailable,
    SessionExpired,
)

from supplier_risk.config import Neo4jSettings
from supplier_risk.data.contracts_v2 import MAX_OWNER_HOPS_V2, OWNED_BY_RELATIONSHIP
from supplier_risk.graph.errors import (
    GraphConfigError,
    GraphConnectionError,
    GraphDataIntegrityError,
    GraphError,
    GraphQueryError,
)
from supplier_risk.graph.schema_v2 import GraphPlanV2

SUPPLIER_LABEL: Final = "Supplier"
OWNER_LABEL: Final = "Owner"

DEFAULT_QUERY_TIMEOUT_SECONDS: Final = 10.0
DEFAULT_CONNECTION_TIMEOUT_SECONDS: Final = 5.0
DEFAULT_MAX_RETRY_TIME_SECONDS: Final = 5.0
DEFAULT_CONNECTION_ACQUISITION_TIMEOUT_SECONDS: Final = 10.0

_T = TypeVar("_T")

_CONSTRAINT_STATEMENTS: Final[tuple[tuple[str, str, str], ...]] = (
    (
        SUPPLIER_LABEL,
        "supplier_id",
        (
            "CREATE CONSTRAINT supplier_id_unique IF NOT EXISTS "
            f"FOR (s:{SUPPLIER_LABEL}) REQUIRE s.supplier_id IS UNIQUE"
        ),
    ),
    (
        OWNER_LABEL,
        "id",
        (
            "CREATE CONSTRAINT owner_id_unique IF NOT EXISTS "
            f"FOR (o:{OWNER_LABEL}) REQUIRE o.id IS UNIQUE"
        ),
    ),
)

_CONSTRAINT_DEFINITIONS_QUERY: Final = """
SHOW CONSTRAINTS YIELD type, labelsOrTypes, properties
WHERE type = 'UNIQUENESS'
RETURN labelsOrTypes AS labels, properties AS properties
"""

_SUPPLIER_UPSERT_QUERY: Final = f"""
UNWIND $rows AS row
MERGE (s:{SUPPLIER_LABEL} {{supplier_id: row.supplier_id}})
"""

_OWNER_UPSERT_QUERY: Final = f"""
UNWIND $rows AS row
MERGE (o:{OWNER_LABEL} {{id: row.id}})
SET o.name = row.name,
    o.risk_status = row.risk_status,
    o.risk_reason = row.risk_reason
"""

_SUPPLIER_EDGE_UPSERT_QUERY: Final = f"""
UNWIND $rows AS row
MATCH (s:{SUPPLIER_LABEL} {{supplier_id: row.from_id}})
MATCH (o:{OWNER_LABEL} {{id: row.to_id}})
MERGE (s)-[r:{OWNED_BY_RELATIONSHIP}]->(o)
SET r.ownership_percentage = row.ownership_percentage
RETURN count(r) AS merged
"""

_OWNER_EDGE_UPSERT_QUERY: Final = f"""
UNWIND $rows AS row
MATCH (owned:{OWNER_LABEL} {{id: row.from_id}})
MATCH (owner:{OWNER_LABEL} {{id: row.to_id}})
MERGE (owned)-[r:{OWNED_BY_RELATIONSHIP}]->(owner)
SET r.ownership_percentage = row.ownership_percentage
RETURN count(r) AS merged
"""

# Only the code-owned integer hop bound is interpolated. The supplier id is
# always a parameter, and the traversal follows outgoing OWNED_BY edges.
_OWNER_CHAIN_QUERY: Final = f"""
MATCH path = (s:{SUPPLIER_LABEL} {{supplier_id: $supplier_id}})
             -[:{OWNED_BY_RELATIONSHIP}*1..{MAX_OWNER_HOPS_V2}]->(o:{OWNER_LABEL})
WITH o, relationships(path) AS rels
WITH o, rels, size(rels) AS hops
RETURN o.id AS owner_id,
       o.name AS owner_name,
       o.risk_status AS risk_status,
       o.risk_reason AS risk_reason,
       hops AS hops,
       rels[hops - 1].ownership_percentage AS ownership_percentage
ORDER BY hops, owner_id
"""

_CANONICAL_COUNTS_QUERY: Final = f"""
CALL () {{
    MATCH (s:{SUPPLIER_LABEL})
    WHERE s.supplier_id IN $supplier_ids
    RETURN count(s) AS suppliers
}}
CALL () {{
    MATCH (o:{OWNER_LABEL})
    WHERE o.id IN $owner_ids
    RETURN count(o) AS owners
}}
CALL () {{
    MATCH (s:{SUPPLIER_LABEL})-[r:{OWNED_BY_RELATIONSHIP}]->(:{OWNER_LABEL})
    WHERE s.supplier_id IN $supplier_ids
    RETURN count(r) AS supplier_edges
}}
CALL () {{
    MATCH (owned:{OWNER_LABEL})-[r:{OWNED_BY_RELATIONSHIP}]->(:{OWNER_LABEL})
    WHERE owned.id IN $owner_ids
    RETURN count(r) AS owner_edges
}}
RETURN suppliers, owners, supplier_edges, owner_edges
"""

_CONSTRAINT_NAMES_QUERY: Final = f"""
SHOW CONSTRAINTS YIELD name, type, labelsOrTypes, properties
WHERE type = 'UNIQUENESS'
  AND ((labelsOrTypes = ['{SUPPLIER_LABEL}'] AND properties = ['supplier_id'])
    OR (labelsOrTypes = ['{OWNER_LABEL}'] AND properties = ['id']))
RETURN name
ORDER BY name
"""


@dataclass(frozen=True, slots=True)
class WriteStatsV2:
    """Counts reported by one v2 ingestion transaction."""

    suppliers_created: int
    owners_created: int
    relationships_created: int


@dataclass(frozen=True, slots=True)
class GraphCountsV2:
    """Canonical v2 graph counts for one ingestion plan."""

    suppliers: int
    owners: int
    relationships: int


@dataclass(frozen=True, slots=True)
class OwnerChainRowV2:
    """One owner returned by the parameterized bounded traversal."""

    owner_id: str
    owner_name: str
    risk_status: str
    risk_reason: str
    hops: int
    ownership_percentage: float


class Neo4jGraphStoreV2:
    """Thin, testable owner of one Neo4j driver for the v2 graph."""

    def __init__(self, driver: Driver, *, query_timeout: float = DEFAULT_QUERY_TIMEOUT_SECONDS) -> None:
        if query_timeout <= 0:
            raise GraphConfigError("Neo4j query timeout must be positive")
        self._driver = driver
        self._query_timeout = query_timeout
        self._closed = False

    @classmethod
    def from_settings(
        cls,
        settings: Neo4jSettings,
        *,
        query_timeout: float = DEFAULT_QUERY_TIMEOUT_SECONDS,
        connection_timeout: float = DEFAULT_CONNECTION_TIMEOUT_SECONDS,
        max_retry_time: float = DEFAULT_MAX_RETRY_TIME_SECONDS,
        connection_acquisition_timeout: float = (
            DEFAULT_CONNECTION_ACQUISITION_TIMEOUT_SECONDS
        ),
    ) -> Neo4jGraphStoreV2:
        """Create a driver from validated settings without opening a connection."""
        try:
            driver = GraphDatabase.driver(
                settings.uri,
                auth=(settings.user, settings.password.get_secret_value()),
                connection_timeout=connection_timeout,
                max_transaction_retry_time=max_retry_time,
                connection_acquisition_timeout=connection_acquisition_timeout,
            )
        except (ConfigurationError, DriverError, ValueError):
            raise GraphConfigError(
                "could not create a Neo4j driver from the configured URI"
            ) from None
        return cls(driver, query_timeout=query_timeout)

    def __enter__(self) -> Self:
        self._ensure_open()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def close(self) -> None:
        """Close the driver; safe to call more than once."""
        if self._closed:
            return
        self._closed = True
        self._driver.close()

    def verify_connectivity(self) -> None:
        """Raise a typed error when Neo4j cannot be reached or authentication fails."""
        self._ensure_open()
        try:
            self._driver.verify_connectivity()
        except GraphError:
            raise
        except Exception as error:  # noqa: BLE001 - driver boundary
            raise _translate_driver_error("checking connectivity", error) from None

    def constraint_definitions(self) -> set[tuple[str, str]]:
        """Return the uniqueness-constrained ``(label, property)`` pairs."""
        rows = self._read("reading constraints", _CONSTRAINT_DEFINITIONS_QUERY, {})
        definitions: set[tuple[str, str]] = set()
        for row in rows:
            labels = row.get("labels") or []
            properties = row.get("properties") or []
            for label in labels:
                for property_name in properties:
                    definitions.add((str(label), str(property_name)))
        return definitions

    def ensure_constraints(self) -> None:
        """Create each v2 uniqueness constraint only when it is not already present."""
        existing = self.constraint_definitions()
        for label, property_name, statement in _CONSTRAINT_STATEMENTS:
            if (label, property_name) in existing:
                continue

            def apply_constraint(tx: Transaction, query: str = statement) -> None:
                tx.run(query).consume()

            self._write_transaction("creating constraints", apply_constraint)

    def constraint_names(self) -> tuple[str, ...]:
        """Return the names of the v2 uniqueness constraints present."""
        rows = self._read("reading constraints", _CONSTRAINT_NAMES_QUERY, {})
        return tuple(str(row["name"]) for row in rows)

    def upsert_plan(self, plan: GraphPlanV2) -> WriteStatsV2:
        """Write all supplier nodes, owner nodes, and OWNED_BY edges in one transaction."""

        def work(tx: Transaction) -> WriteStatsV2:
            supplier_summary = tx.run(
                _SUPPLIER_UPSERT_QUERY,
                {"rows": [{"supplier_id": supplier_id} for supplier_id in plan.supplier_ids]},
            ).consume()
            owner_summary = tx.run(
                _OWNER_UPSERT_QUERY, {"rows": [asdict(node) for node in plan.nodes]}
            ).consume()

            supplier_edges = [
                asdict(edge) for edge in plan.edges if edge.from_id in plan.supplier_ids
            ]
            owner_edges = [
                asdict(edge) for edge in plan.edges if edge.from_id not in plan.supplier_ids
            ]

            relationships_created = 0
            for query, rows in (
                (_SUPPLIER_EDGE_UPSERT_QUERY, supplier_edges),
                (_OWNER_EDGE_UPSERT_QUERY, owner_edges),
            ):
                if not rows:
                    continue
                result = tx.run(query, {"rows": rows})
                records = [dict(record) for record in result]
                summary = result.consume()
                merged = int(records[0]["merged"]) if records else 0
                if merged != len(rows):
                    raise GraphDataIntegrityError(
                        "ownership endpoints disappeared during ingestion; "
                        "the transaction was rolled back"
                    )
                relationships_created += summary.counters.relationships_created

            return WriteStatsV2(
                suppliers_created=supplier_summary.counters.nodes_created,
                owners_created=owner_summary.counters.nodes_created,
                relationships_created=relationships_created,
            )

        return self._write_transaction("writing the v2 ownership graph", work)

    def canonical_counts(self, plan: GraphPlanV2) -> GraphCountsV2:
        """Return stored counts restricted to this plan's identifiers."""
        rows = self._read(
            "reading graph counts",
            _CANONICAL_COUNTS_QUERY,
            {
                "supplier_ids": list(plan.supplier_ids),
                "owner_ids": list(plan.owner_ids),
            },
        )
        row = rows[0]
        return GraphCountsV2(
            suppliers=int(row["suppliers"]),
            owners=int(row["owners"]),
            relationships=int(row["supplier_edges"]) + int(row["owner_edges"]),
        )

    def fetch_owner_chain(self, supplier_id: str) -> tuple[OwnerChainRowV2, ...]:
        """Return the bounded owner chain for one supplier id."""
        rows = self._read(
            "reading the ownership chain",
            _OWNER_CHAIN_QUERY,
            {"supplier_id": supplier_id},
        )
        return tuple(_owner_row_from_record(row) for row in rows)

    def _ensure_open(self) -> None:
        if self._closed:
            raise GraphConnectionError("the Neo4j graph store is already closed")

    def _read(
        self, operation: str, query: str, parameters: dict[str, Any]
    ) -> list[dict[str, Any]]:
        self._ensure_open()
        try:
            with self._driver.session() as session:
                tx = session.begin_transaction(timeout=self._query_timeout)
                try:
                    result = tx.run(query, parameters)
                    rows = [dict(record) for record in result]
                    tx.commit()
                except BaseException:
                    try:
                        tx.rollback()
                    except Exception:  # noqa: BLE001, S110 - best-effort rollback
                        pass
                    raise
        except GraphError:
            raise
        except Exception as error:  # noqa: BLE001 - driver boundary
            raise _translate_driver_error(operation, error) from None
        return rows

    def _write_transaction(self, operation: str, work: Callable[[Transaction], _T]) -> _T:
        self._ensure_open()
        try:
            with self._driver.session() as session:
                tx = session.begin_transaction(timeout=self._query_timeout)
                try:
                    value = work(tx)
                    tx.commit()
                except BaseException:
                    try:
                        tx.rollback()
                    except Exception:  # noqa: BLE001, S110 - best-effort rollback
                        pass
                    raise
        except GraphError:
            raise
        except Exception as error:  # noqa: BLE001 - driver boundary
            raise _translate_driver_error(operation, error) from None
        return value


def _owner_row_from_record(record: dict[str, Any]) -> OwnerChainRowV2:
    percentage = record["ownership_percentage"]
    hops = record["hops"]
    if not isinstance(percentage, (int, float)) or isinstance(percentage, bool):
        raise GraphDataIntegrityError("graph ownership edge has no valid percentage")
    if isinstance(hops, bool) or not isinstance(hops, int) or not (
        1 <= hops <= MAX_OWNER_HOPS_V2
    ):
        raise GraphDataIntegrityError("graph ownership evidence has an invalid hop count")
    return OwnerChainRowV2(
        owner_id=str(record["owner_id"]),
        owner_name=str(record["owner_name"]),
        risk_status=str(record["risk_status"]),
        risk_reason=str(record["risk_reason"]),
        hops=hops,
        ownership_percentage=float(percentage),
    )


def _translate_driver_error(operation: str, error: Exception) -> GraphError:
    """Map a driver exception to a project error without exposing credentials."""
    if isinstance(error, AuthError):
        return GraphConfigError(
            "Neo4j authentication failed; check NEO4J_USER and NEO4J_PASSWORD."
        )
    if isinstance(error, (ServiceUnavailable, SessionExpired)):
        return GraphConnectionError(
            f"Neo4j is unavailable at the configured URI while {operation}."
        )
    if isinstance(error, Neo4jError):
        code = error.code or ""
        if "TimedOut" in code or "Timeout" in code:
            return GraphQueryError(f"Neo4j timed out while {operation}.")
        return GraphQueryError(
            f"Neo4j rejected the request while {operation} ({type(error).__name__})."
        )
    if isinstance(error, ConfigurationError):
        return GraphConfigError("the configured Neo4j URI or driver options are invalid")
    if isinstance(error, DriverError):
        return GraphConnectionError(f"could not communicate with Neo4j while {operation}.")
    return GraphQueryError(
        f"unexpected Neo4j failure while {operation} ({type(error).__name__})."
    )


def evidence_from_rows(rows: tuple[OwnerChainRowV2, ...]) -> tuple[OwnerChainRowV2, ...]:
    """Return traversal rows ordered by hop then owner id, deduplicated by owner."""
    ordered: dict[str, OwnerChainRowV2] = {}
    for row in rows:
        existing = ordered.get(row.owner_id)
        if existing is None or row.hops < existing.hops:
            ordered[row.owner_id] = row
    return tuple(
        cast(OwnerChainRowV2, ordered[key])
        for key in sorted(ordered, key=lambda key: (ordered[key].hops, key))
    )
