"""Live Neo4j integration tests for the Module 7 v2 ownership graph.

These tests require the local Compose service and are skipped unless
``SUPPLIER_RISK_NEO4J_TESTS=1``. They use a test-only ``SUP-9xx`` / ``ORG-99x``
namespace and clean it up, so the canonical development graph is never wiped.
The v2 graph is additive: it adds ``:Owner`` nodes and ``OWNED_BY`` edges and
does not modify the Module 4 ``SUBSIDIARY_OF`` / ``JOINT_VENTURE_WITH`` model.
"""

from __future__ import annotations

import os
from collections.abc import Iterator

import pytest
from neo4j import Driver, GraphDatabase

from supplier_risk.config import Neo4jSettings, load_neo4j_settings
from supplier_risk.data.generate_v2 import build_v2_dataset
from supplier_risk.graph.ingest_v2 import IngestSummaryV2, ingest_v2
from supplier_risk.graph.schema_v2 import build_graph_plan_v2
from supplier_risk.graph.store_v2 import Neo4jGraphStoreV2

TEST_SUPPLIER_PREFIX = "SUP-9"
TEST_OWNER_PREFIX = "ORG-99"

pytestmark = [
    pytest.mark.neo4j,
    pytest.mark.skipif(
        os.environ.get("SUPPLIER_RISK_NEO4J_TESTS") != "1",
        reason="set SUPPLIER_RISK_NEO4J_TESTS=1 to run against the local Neo4j service",
    ),
]


@pytest.fixture(scope="module")
def settings() -> Neo4jSettings:
    return load_neo4j_settings()


@pytest.fixture(scope="module")
def raw_driver(settings: Neo4jSettings) -> Iterator[Driver]:
    driver = GraphDatabase.driver(
        settings.uri,
        auth=(settings.user, settings.password.get_secret_value()),
    )
    try:
        yield driver
    finally:
        driver.close()


def _clean_test_namespace(driver: Driver) -> None:
    with driver.session() as session:
        session.run(
            "MATCH (n) WHERE n.supplier_id STARTS WITH $supplier_prefix "
            "OR n.id STARTS WITH $owner_prefix "
            "DETACH DELETE n",
            supplier_prefix=TEST_SUPPLIER_PREFIX,
            owner_prefix=TEST_OWNER_PREFIX,
        ).consume()


@pytest.fixture(scope="module", autouse=True)
def clean_test_namespace(raw_driver: Driver) -> Iterator[None]:
    _clean_test_namespace(raw_driver)
    yield
    _clean_test_namespace(raw_driver)


@pytest.fixture(scope="module")
def store(settings: Neo4jSettings) -> Iterator[Neo4jGraphStoreV2]:
    with Neo4jGraphStoreV2.from_settings(settings) as graph_store:
        graph_store.verify_connectivity()
        yield graph_store


@pytest.fixture(scope="module")
def summary(store: Neo4jGraphStoreV2) -> IngestSummaryV2:
    return ingest_v2(store, build_v2_dataset())


def test_live_connection_constraints_and_counts(summary: IngestSummaryV2) -> None:
    assert {"supplier_id_unique", "owner_id_unique"} <= set(summary.constraints)
    plan = build_graph_plan_v2(build_v2_dataset())
    assert summary.supplier_count == len(plan.supplier_ids) == 24
    assert summary.owner_count == len(plan.nodes)
    assert summary.edge_count == len(plan.edges)
    assert summary.graph_counts.suppliers == 24
    assert summary.graph_counts.owners == len(plan.nodes)
    assert summary.graph_counts.relationships == len(plan.edges)


def test_repeated_ingestion_is_idempotent(
    store: Neo4jGraphStoreV2, summary: IngestSummaryV2
) -> None:
    second = ingest_v2(store, build_v2_dataset())
    assert second.suppliers_created == 0
    assert second.owners_created == 0
    assert second.relationships_created == 0
    assert second.graph_counts == summary.graph_counts


def test_two_hop_owner_risk_is_stored(store: Neo4jGraphStoreV2) -> None:
    rows = store.fetch_owner_chain("SUP-022")
    assert [row.owner_id for row in rows] == ["ORG-019", "ORG-020"]
    assert [row.hops for row in rows] == [1, 2]
    assert [row.ownership_percentage for row in rows] == [100.0, 90.0]
    flagged = [row for row in rows if row.risk_status == "FLAGGED"]
    assert len(flagged) == 1
    assert flagged[0].risk_reason == "SANCTIONS_ADJACENT"


def test_clear_two_hop_chain_is_stored(store: Neo4jGraphStoreV2) -> None:
    rows = store.fetch_owner_chain("SUP-020")
    assert [row.owner_id for row in rows] == ["ORG-017", "ORG-018"]
    assert all(row.risk_status == "CLEAR" for row in rows)
    assert all(row.risk_reason == "NONE" for row in rows)


def test_traversal_is_parameterized(store: Neo4jGraphStoreV2) -> None:
    assert store.fetch_owner_chain("SUP-999' OR 1=1 //") == ()


def test_three_hop_traversal_is_bounded(store: Neo4jGraphStoreV2) -> None:
    rows = store.fetch_owner_chain("SUP-008")
    assert len(rows) == 1
    assert rows[0].owner_id == "ORG-007"
