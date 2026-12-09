"""Source-provenance and evaluation-metadata tests for Module 7.

The provenance module records identifiers, versions, and hashes only. These tests
assert its deterministic pure builder, its safe fallback when git is unavailable,
and that evaluation metadata keeps the manifest schema, dataset schema, policy
version, and paths distinct without recording a secret.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from supplier_risk.decision.lm import RoleLanguageModels
from supplier_risk.optimization.cli_v2 import RunConfig, _metadata
from supplier_risk.optimization.optimizer import OptimizerSettings
from supplier_risk.optimization.provenance import (
    build_source_provenance,
    collect_source_provenance,
    fingerprint_working_tree,
)


def _provenance(**overrides: object):
    fields: dict[str, object] = {
        "head_sha": "abc123",
        "status_text": "",
        "diff_text": "",
        "python_version": "3.12.0",
        "dspy_version": "3.4.1",
        "package_versions": (("dspy", "3.4.1"), ("pydantic", "2.11.0")),
    }
    fields.update(overrides)
    return build_source_provenance(**fields)  # type: ignore[arg-type]


def test_fingerprint_is_stable_for_the_same_tree_state() -> None:
    first = fingerprint_working_tree(" M a.py\n", "diff --git a/a.py b/a.py\n+x\n")
    second = fingerprint_working_tree(" M a.py\n", "diff --git a/a.py b/a.py\n+x\n")

    assert first == second
    assert len(first) == 64


def test_fingerprint_changes_when_the_tree_changes() -> None:
    clean = fingerprint_working_tree("", "")
    dirty = fingerprint_working_tree(" M a.py\n", "")

    assert clean != dirty


def test_clean_tree_is_reported_clean() -> None:
    provenance = _provenance()

    assert provenance.git_head_sha == "abc123"
    assert provenance.git_working_tree_dirty is False
    assert provenance.working_tree_fingerprint == fingerprint_working_tree("", "")


def test_dirty_tree_is_reported_dirty_with_a_fingerprint() -> None:
    provenance = _provenance(status_text=" M src/a.py\n", diff_text="+change")

    assert provenance.git_working_tree_dirty is True
    assert provenance.working_tree_fingerprint is not None


def test_unavailable_git_is_recorded_as_unavailable() -> None:
    provenance = _provenance(head_sha=None)

    assert provenance.git_head_sha is None
    assert provenance.git_working_tree_dirty is None
    assert provenance.working_tree_fingerprint is None


def test_to_dict_is_deterministic_and_sorted() -> None:
    payload = _provenance(status_text="?? new.py\n").to_dict()

    assert payload == _provenance(status_text="?? new.py\n").to_dict()
    assert set(payload) == {
        "git_head_sha",
        "git_working_tree_dirty",
        "working_tree_fingerprint",
        "python_version",
        "dspy_version",
        "package_versions",
    }
    assert payload["git_working_tree_dirty"] is True
    assert payload["package_versions"] == {"dspy": "3.4.1", "pydantic": "2.11.0"}


def test_collect_falls_back_outside_a_repository(tmp_path: Path) -> None:
    provenance = collect_source_provenance(tmp_path)

    assert provenance.git_head_sha is None
    assert provenance.git_working_tree_dirty is None
    assert provenance.working_tree_fingerprint is None


def _lms() -> RoleLanguageModels:
    return RoleLanguageModels(
        teacher=SimpleNamespace(model="gemini/teacher"),
        student=SimpleNamespace(model="gemini/student"),
    )


def test_evaluation_metadata_keeps_manifest_and_dataset_schema_independent(
    v2_dataset, monkeypatch
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "sk-sentinel-should-not-be-recorded")
    manifest = SimpleNamespace(
        manifest_version="module7.manifest.v2",
        schema_version="manifest.schema.sentinel",
        label_policy="module7.labels.v2",
    )
    config = RunConfig(
        mode="compiled", stability_runs=3, settings=OptimizerSettings()
    )

    payload = _metadata(
        dataset=v2_dataset,
        manifest=manifest,  # type: ignore[arg-type]
        lms=_lms(),
        config=config,
        dataset_path=Path("data/generated/suppliers.v2.json"),
        manifest_path=Path("src/supplier_risk/data/manifest/archetypes.v2.yaml"),
        provenance=_provenance(),
    )

    assert payload["manifest_schema_version"] == "manifest.schema.sentinel"
    assert payload["dataset_schema_version"] == "module2.v2"
    assert payload["artifact_version"] == "module7.v2"
    assert payload["judge_policy_version"] == "module7.metrics.v2"
    assert payload["dataset_path"].endswith("suppliers.v2.json")
    assert payload["manifest_path"].endswith("archetypes.v2.yaml")
    assert payload["evaluation_partitions"] == ["held_out", "dev"]
    assert payload["provenance"]["git_head_sha"] == "abc123"
    assert payload["provenance"]["git_working_tree_dirty"] is False
    serialized = json.dumps(payload).lower()
    assert "sk-sentinel-should-not-be-recorded" not in serialized
    assert "api_key" not in serialized


def test_metadata_records_the_optimizer_configuration(v2_dataset) -> None:
    manifest = SimpleNamespace(
        manifest_version="module7.manifest.v2",
        schema_version="module2.v2",
        label_policy="module7.labels.v2",
    )
    config = RunConfig(
        mode="compiled",
        stability_runs=3,
        settings=OptimizerSettings(max_bootstrapped_demos=6),
    )

    payload = _metadata(
        dataset=v2_dataset,
        manifest=manifest,  # type: ignore[arg-type]
        lms=_lms(),
        config=config,
        provenance=_provenance(),
    )

    assert payload["run"]["optimizer"]["name"] == "BootstrapFewShot"
    assert payload["run"]["optimizer"]["settings"]["max_bootstrapped_demos"] == 6
    assert payload["run"]["prompt"]["inputs"] == [
        "sql_context",
        "faiss_context",
        "graph_context",
    ]
