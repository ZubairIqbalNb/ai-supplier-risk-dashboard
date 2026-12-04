"""Source isolation and evaluation-metadata leakage tests for the v2 benchmark."""

from __future__ import annotations

from supplier_risk.data.contracts_v2 import RISK_REASON_VOCABULARY
from supplier_risk.optimization.examples_v2 import (
    SIGNATURE_INPUTS_V2,
    build_retrieval_v2,
    build_v2_example_set,
    faiss_context_v2,
    graph_context_v2,
    sql_context_v2,
)


def _contexts(record) -> dict[str, str]:
    return {
        "sql": sql_context_v2(record),
        "faiss": faiss_context_v2(record),
        "graph": graph_context_v2(record),
    }


def test_owner_risk_facts_are_graph_only(v2_dataset) -> None:
    for record in v2_dataset.suppliers:
        contexts = _contexts(record)
        for node in record.graph.nodes:
            assert node.name in contexts["graph"]
            assert node.name not in contexts["sql"]
            assert node.name not in contexts["faiss"]
            if node.risk_status == "FLAGGED":
                assert node.risk_reason in contexts["graph"]
                assert node.risk_reason not in contexts["sql"]
                assert node.risk_reason not in contexts["faiss"]


def test_complaint_theme_and_severity_counts_are_faiss_only(v2_dataset) -> None:
    for record in v2_dataset.suppliers:
        contexts = _contexts(record)
        assert "complaint_severity_counts" in contexts["faiss"]
        assert "complaint_severity_counts" not in contexts["sql"]
        assert "complaint_severity_counts" not in contexts["graph"]
        for complaint in record.complaints:
            assert complaint.theme in contexts["faiss"]
            assert complaint.theme not in contexts["sql"]
            assert complaint.theme not in contexts["graph"]
            assert complaint.complaint_text in contexts["faiss"]
            assert complaint.complaint_text not in contexts["sql"]
            assert complaint.complaint_text not in contexts["graph"]


def test_metric_values_are_sql_only(v2_dataset) -> None:
    for record in v2_dataset.suppliers:
        metrics = record.delivery_metrics
        contexts = _contexts(record)
        defect = f"{metrics.defect_rate:.3f}"
        on_time = f"{metrics.on_time_delivery_rate:.3f}"
        assert f"defect_rate={defect}" in contexts["sql"]
        assert defect not in contexts["faiss"]
        assert defect not in contexts["graph"]
        assert f"on_time_delivery_rate={on_time}" in contexts["sql"]
        assert on_time not in contexts["faiss"]
        assert on_time not in contexts["graph"]


def test_evaluation_metadata_never_reaches_a_context(v2_dataset, v2_manifest) -> None:
    tokens = set(v2_manifest.archetypes)
    tokens.update(
        {
            v2_manifest.manifest_version,
            v2_manifest.schema_version,
            v2_manifest.label_policy,
            "gold_label",
            "expected_verdict",
            "ablation_expectation",
        }
    )
    for supplier in v2_manifest.suppliers:
        tokens.add(supplier.archetype)
        tokens.add(supplier.rationale)
    for record in v2_dataset.suppliers:
        for context in _contexts(record).values():
            for token in tokens:
                assert token not in context, f"{token!r} leaked into a retrieval context"


def test_dspy_inputs_contain_only_the_three_contexts(v2_dataset, v2_manifest) -> None:
    example_set = build_v2_example_set(v2_dataset, v2_manifest, "held_out")
    prohibited = set(v2_manifest.dspy_example_contract.prohibited_input_fields)
    for example in example_set.dspy_examples():
        inputs = example.inputs()
        assert set(inputs) == set(SIGNATURE_INPUTS_V2)
        for value in inputs.values():
            assert isinstance(value, str)
            assert value.strip()
            for token in prohibited:
                assert token not in value
        assert example.expected_verdict == v2_manifest.supplier(example.supplier_id).gold_label
        assert not hasattr(example, "archetype")
        assert not hasattr(example, "gold_label")
        assert not hasattr(example, "rationale")
        assert not hasattr(example, "ablation_expectation")
        assert not hasattr(example, "manifest_version")


def test_ablation_markers_are_explicit_and_consistent(v2_dataset) -> None:
    record = v2_dataset.record("SUP-022")
    partial = build_retrieval_v2(record, sources=("sql",), scenario="sql")
    assert partial.sql.status == "ok"
    assert partial.faiss.status == "error"
    assert partial.graph.status == "error"
    assert partial.faiss.context.startswith("[FAISS ERROR]")
    assert partial.graph.context.startswith("[GRAPH ERROR]")
    for source in partial.sources:
        assert source.context.strip()

    full = build_retrieval_v2(record)
    assert full.complete
    assert full.sql.context.startswith("[SQL]")
    assert full.faiss.context.startswith("[FAISS]")
    assert full.graph.context.startswith("[GRAPH]")


def test_filler_text_carries_no_risk_facts(v2_dataset, v2_manifest) -> None:
    owner_names = {
        node.name for supplier in v2_manifest.suppliers for node in supplier.graph.nodes
    }
    forbidden = set(RISK_REASON_VOCABULARY) | set(v2_manifest.archetypes) | owner_names
    for record in v2_dataset.suppliers:
        for complaint in record.complaints:
            for token in forbidden:
                assert token not in complaint.complaint_text
            for severity in ("HIGH", "MEDIUM", "LOW"):
                assert severity not in complaint.complaint_text
        for contract in record.contracts:
            for token in forbidden:
                assert token not in contract.contract_text
