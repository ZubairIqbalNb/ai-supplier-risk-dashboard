"""Tests for the Module 8 application-service boundary.

These exercise :class:`~supplier_risk.ui.service.LiveAssessmentService` offline:
the real Module 5 orchestrator call is replaced by a deterministic retrieval
result, and the DSPy program is the real Module 6 ``VerdictGenerator`` with a
recording fake predictor. No provider credential, network call, Docker service,
or real dataset file is required.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import pytest
from dspy.utils.dummies import DummyLM

from supplier_risk.config import LanguageModelSettings
from supplier_risk.contracts import SupplierDataset
from supplier_risk.data.generate import build_dataset
from supplier_risk.data.generate_v2 import build_v2_dataset, dataset_fingerprint_v2
from supplier_risk.data.manifest_v2 import load_default_manifest, manifest_fingerprint
from supplier_risk.decision.lm import RoleLanguageModels
from supplier_risk.decision.module import VerdictGenerator
from supplier_risk.optimization.errors import ArtifactError
from supplier_risk.optimization.labels_v2 import label_policy_description_v2
from supplier_risk.optimization.optimizer import OptimizerSettings
from supplier_risk.optimization.persistence import (
    ARTIFACT_VERSION_V2,
    DEFAULT_ARTIFACT_DIR,
    METADATA_FILENAME,
    PROGRAM_FILENAME,
    V2_METADATA_FILENAME,
    V2_PROGRAM_FILENAME,
    build_artifact_metadata,
    read_artifact_metadata,
    save_compiled_student,
)
from supplier_risk.ui.service import (
    UI_ARTIFACT_DIR_ENV,
    UI_METADATA_FILENAME_ENV,
    UI_PROGRAM_FILENAME_ENV,
    LiveAssessmentService,
    UiServiceError,
    load_assessment_service,
)
from tests.decision_support import RecordingPredictor, make_retrieval, prediction

LANGUAGE_ENV = {
    "GEMINI_API_KEY": "test-only-key",
    "GEMINI_TEACHER_MODEL": "teacher-model",
    "GEMINI_STUDENT_MODEL": "student-model",
}

APPROVE_RATIONALE = (
    "SQL metrics are stable, FAISS reports no adverse contract or complaint wording, "
    "and the graph confirms a majority-owned subsidiary."
)

# DummyLM answers are keyed by a substring of the prompt, so the loaded v2-shaped
# program resolves exactly one structured verdict offline.
V2_ANSWER = {
    "SUP-001": {
        "reasoning": "the three source contexts were reviewed",
        "supplier_id": "SUP-001",
        "verdict": "FLAG",
        "rationale": (
            "The SQL defect rate is above the v2 boundary and the ownership chain "
            "reaches a flagged owner, so continued sourcing is flagged."
        ),
        "findings": ["[SQL] defect_rate is above the v2 boundary"],
        "missing_evidence": [],
    }
}


@pytest.fixture(scope="module")
def dataset() -> SupplierDataset:
    return build_dataset()


def _service(
    dataset: SupplierDataset,
    *,
    artifact_dir: Path,
    environ: dict[str, str] | None = None,
    statuses: dict[str, str] | None = None,
    predictor: RecordingPredictor | None = None,
    program_loader: Callable[[Path], VerdictGenerator] | None = None,
) -> LiveAssessmentService:
    """Build the live service with deterministic retrieval and model boundaries."""
    selected = statuses or {}
    active_predictor = predictor or RecordingPredictor(prediction())
    return LiveAssessmentService(
        dataset=dataset,
        artifact_dir=artifact_dir,
        environ=LANGUAGE_ENV if environ is None else environ,
        retrieve=lambda supplier_id: make_retrieval(supplier_id, selected),
        generator_factory=lambda: VerdictGenerator(predictor=active_predictor),
        program_loader=program_loader,
        lm_builder=lambda settings: DummyLM([]),
    )


def test_suppliers_come_from_the_canonical_dataset(dataset: SupplierDataset) -> None:
    suppliers = LiveAssessmentService(dataset=dataset).suppliers()

    assert len(suppliers) == 24
    assert suppliers[0].supplier_id == "SUP-001"
    assert suppliers[0].legal_name == "Norvend Components Ltd"
    assert suppliers[0].sector_label == "Electronics"
    assert suppliers[0].country_code == "GB"
    assert [supplier.partition for supplier in suppliers].count("held_out") == 6
    assert [supplier.supplier_id for supplier in suppliers] == sorted(
        supplier.supplier_id for supplier in suppliers
    )


def test_assessment_reuses_the_existing_pipeline_and_returns_a_typed_decision(
    dataset: SupplierDataset, tmp_path: Path
) -> None:
    predictor = RecordingPredictor(prediction())
    seen_settings: list[LanguageModelSettings] = []
    service = LiveAssessmentService(
        dataset=dataset,
        artifact_dir=tmp_path / "artifacts",
        environ=LANGUAGE_ENV,
        retrieve=lambda supplier_id: make_retrieval(supplier_id),
        generator_factory=lambda: VerdictGenerator(predictor=predictor),
        lm_builder=lambda settings: seen_settings.append(settings) or DummyLM([]),
    )

    outcome = service.assess("sup-001")

    assert outcome.supplier.supplier_id == "SUP-001"
    assert outcome.retrieval.entity == "SUP-001"
    assert predictor.call_count == 1
    assert predictor.calls[0] == {
        "sql_context": outcome.retrieval.sql.context,
        "faiss_context": outcome.retrieval.faiss.context,
        "graph_context": outcome.retrieval.graph.context,
    }
    assert outcome.decision is not None
    assert outcome.decision.retrieval is outcome.retrieval
    assert outcome.decision.final_verdict == "FLAG"
    assert outcome.decision.accepted is True
    assert outcome.status == "complete"
    assert seen_settings[0].student_model == "student-model"
    assert outcome.assessed_at.endswith("+00:00")

    # No credential, and no configuration object, is carried on the outcome.
    assert "test-only-key" not in repr(outcome)


def test_missing_compiled_artifact_is_reported_and_the_module6_student_is_used(
    dataset: SupplierDataset, tmp_path: Path
) -> None:
    outcome = _service(dataset, artifact_dir=tmp_path / "empty").assess("SUP-001")

    assert outcome.model.program_source == "uncompiled"
    assert outcome.decision is not None
    assert outcome.error is None
    assert any("unoptimized Module 6 student module" in item for item in outcome.warnings)
    assert any("make optimize" in item for item in outcome.warnings)


def test_compiled_artifact_is_loaded_when_present(
    dataset: SupplierDataset, tmp_path: Path
) -> None:
    artifact_dir = tmp_path / "artifacts"
    artifact_dir.mkdir()
    program_path = artifact_dir / PROGRAM_FILENAME
    program_path.write_text("{}", encoding="utf-8")
    loaded: list[Path] = []

    def loader(path: Path) -> VerdictGenerator:
        loaded.append(path)
        return VerdictGenerator(predictor=RecordingPredictor(prediction()))

    outcome = _service(dataset, artifact_dir=artifact_dir, program_loader=loader).assess(
        "SUP-001"
    )

    assert loaded == [program_path]
    assert outcome.model.program_source == "compiled"
    assert outcome.decision is not None
    assert not any("unoptimized" in item for item in outcome.warnings)


def test_unloadable_artifact_prevents_a_decision_and_keeps_the_evidence(
    dataset: SupplierDataset, tmp_path: Path
) -> None:
    artifact_dir = tmp_path / "artifacts"
    artifact_dir.mkdir()
    (artifact_dir / PROGRAM_FILENAME).write_text("{}", encoding="utf-8")

    def loader(path: Path) -> VerdictGenerator:
        raise ArtifactError("compiled student artifact is corrupt")

    outcome = _service(dataset, artifact_dir=artifact_dir, program_loader=loader).assess(
        "SUP-001"
    )

    assert outcome.model.program_source == "unavailable"
    assert outcome.decision is None
    assert outcome.error is not None and "unusable" in outcome.error
    assert outcome.retrieval.sql.status == "ok"
    assert any("No decision was produced" in item for item in outcome.warnings)


def test_missing_language_model_configuration_keeps_retrieval_visible(
    dataset: SupplierDataset, tmp_path: Path
) -> None:
    outcome = _service(
        dataset, artifact_dir=tmp_path / "empty", environ={}
    ).assess("SUP-001")

    assert outcome.decision is None
    assert outcome.status == "decision_unavailable"
    assert outcome.error is not None
    assert "GEMINI_API_KEY" in outcome.error
    assert outcome.retrieval.sql.status == "ok"
    assert any("No decision was produced" in item for item in outcome.warnings)


def test_partial_retrieval_and_judge_rejection_are_reported(
    dataset: SupplierDataset, tmp_path: Path
) -> None:
    predictor = RecordingPredictor(
        prediction(verdict="APPROVE", rationale=APPROVE_RATIONALE)
    )
    outcome = _service(
        dataset,
        artifact_dir=tmp_path / "empty",
        statuses={"graph": "error"},
        predictor=predictor,
    ).assess("SUP-001")

    assert outcome.retrieval.outcome == "partial"
    assert outcome.decision is not None
    assert outcome.decision.judgment.model_verdict == "APPROVE"
    assert outcome.decision.final_verdict == "FLAG"
    assert "unacknowledged_failed_source" in outcome.decision.judgment.triggered_rules

    joined = "\n".join(outcome.warnings)
    assert "GRAPH retrieval failed" in joined
    assert "Partial assessment" in joined
    assert "rejected the generated verdict" in joined
    assert "APPROVE -> FLAG" in joined


def test_unknown_supplier_is_rejected_before_retrieval(
    dataset: SupplierDataset, tmp_path: Path
) -> None:
    calls: list[str] = []
    service = LiveAssessmentService(
        dataset=dataset,
        artifact_dir=tmp_path / "empty",
        retrieve=lambda supplier_id: calls.append(supplier_id) or make_retrieval(supplier_id),
    )

    with pytest.raises(UiServiceError, match="unknown supplier id"):
        service.assess("SUP-999")

    assert calls == []


def test_mismatched_retrieval_result_is_rejected(
    dataset: SupplierDataset, tmp_path: Path
) -> None:
    service = LiveAssessmentService(
        dataset=dataset,
        artifact_dir=tmp_path / "empty",
        retrieve=lambda supplier_id: make_retrieval("SUP-002"),
    )

    with pytest.raises(UiServiceError, match="was requested"):
        service.assess("SUP-001")


def test_invalid_dataset_file_is_reported_safely(tmp_path: Path) -> None:
    path = tmp_path / "suppliers.json"
    path.write_text("not valid json", encoding="utf-8")
    service = LiveAssessmentService(dataset_path=path)

    with pytest.raises(UiServiceError, match="supplier dataset is unavailable"):
        service.suppliers()


def test_empty_supplier_id_is_rejected(dataset: SupplierDataset, tmp_path: Path) -> None:
    service = LiveAssessmentService(dataset=dataset, artifact_dir=tmp_path / "empty")

    with pytest.raises(UiServiceError, match="must not be empty"):
        service.assess("  ")


def test_versioned_v2_artifact_set_loads_and_reports_its_identity(
    dataset: SupplierDataset, tmp_path: Path
) -> None:
    """A versioned v2 artifact set loads through the real loader, not a v1 fallback."""
    manifest = load_default_manifest()
    v2_dataset = build_v2_dataset(manifest)
    artifact_dir = tmp_path / "optimization_v2"
    metadata = build_artifact_metadata(
        lms=RoleLanguageModels(
            teacher=SimpleNamespace(model="gemini/teacher"),
            student=SimpleNamespace(model="gemini/student"),
        ),
        settings=OptimizerSettings(),
        dataset=v2_dataset,
        dataset_fingerprint=dataset_fingerprint_v2(v2_dataset),
        partitions={"train": ["SUP-001"], "dev": ["SUP-015"], "held_out": ["SUP-019"]},
        program_filename=V2_PROGRAM_FILENAME,
        artifact_version=ARTIFACT_VERSION_V2,
        label_policy=label_policy_description_v2(),
        manifest_version=manifest.manifest_version,
        manifest_fingerprint=manifest_fingerprint(manifest),
        compiled_at="2026-12-06T00:00:00+00:00",
    )
    saved = save_compiled_student(
        VerdictGenerator(),
        metadata,
        directory=artifact_dir,
        metadata_filename=V2_METADATA_FILENAME,
    )

    outcome = LiveAssessmentService(
        dataset=dataset,
        artifact_dir=artifact_dir,
        program_filename=V2_PROGRAM_FILENAME,
        metadata_filename=V2_METADATA_FILENAME,
        environ=LANGUAGE_ENV,
        retrieve=lambda supplier_id: make_retrieval(supplier_id),
        lm_builder=lambda settings: DummyLM(V2_ANSWER),
    ).assess("SUP-001")

    assert outcome.model.program_source == "compiled"
    assert outcome.model.artifact_version == "module7.v2"
    assert outcome.model.compiled_at == "2026-12-06T00:00:00+00:00"
    assert outcome.decision is not None
    assert outcome.decision.verdict.supplier_id == "SUP-001"

    stored = read_artifact_metadata(saved.metadata_path)
    assert stored.manifest_version == "module7.manifest.v2"
    assert stored.manifest_fingerprint == manifest_fingerprint(manifest)
    assert stored.partitions["held_out"] == ["SUP-019"]


def test_a_missing_v2_artifact_is_reported_instead_of_using_v1(
    dataset: SupplierDataset, tmp_path: Path
) -> None:
    outcome = LiveAssessmentService(
        dataset=dataset,
        artifact_dir=tmp_path / "empty",
        program_filename=V2_PROGRAM_FILENAME,
        metadata_filename=V2_METADATA_FILENAME,
        environ=LANGUAGE_ENV,
        retrieve=lambda supplier_id: make_retrieval(supplier_id),
        generator_factory=lambda: VerdictGenerator(predictor=RecordingPredictor(prediction())),
        lm_builder=lambda settings: DummyLM([]),
    ).assess("SUP-001")

    assert outcome.model.program_source == "uncompiled"
    assert outcome.model.artifact_version is None
    assert any(V2_PROGRAM_FILENAME in item for item in outcome.warnings)


def test_default_artifact_location_is_the_v1_artifact(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name in (
        UI_ARTIFACT_DIR_ENV,
        UI_PROGRAM_FILENAME_ENV,
        UI_METADATA_FILENAME_ENV,
    ):
        monkeypatch.delenv(name, raising=False)

    service = load_assessment_service()

    assert isinstance(service, LiveAssessmentService)
    assert service._artifact_dir == DEFAULT_ARTIFACT_DIR
    assert service._program_filename == PROGRAM_FILENAME
    assert service._metadata_filename == METADATA_FILENAME


def test_a_broken_v2_artifact_is_reported_and_never_replaced_by_v1(
    dataset: SupplierDataset, tmp_path: Path
) -> None:
    artifact_dir = tmp_path / "optimization_v2"
    artifact_dir.mkdir()
    (artifact_dir / V2_PROGRAM_FILENAME).write_text("{ not valid json", encoding="utf-8")
    (artifact_dir / V2_METADATA_FILENAME).write_text("{}", encoding="utf-8")

    outcome = LiveAssessmentService(
        dataset=dataset,
        artifact_dir=artifact_dir,
        program_filename=V2_PROGRAM_FILENAME,
        metadata_filename=V2_METADATA_FILENAME,
        environ=LANGUAGE_ENV,
        retrieve=lambda supplier_id: make_retrieval(supplier_id),
        generator_factory=lambda: VerdictGenerator(predictor=RecordingPredictor(prediction())),
        lm_builder=lambda settings: DummyLM([]),
    ).assess("SUP-001")

    assert outcome.model.program_source == "unavailable"
    assert outcome.model.artifact_version is None
    assert outcome.decision is None
    assert outcome.error is not None and "unusable" in outcome.error
    assert outcome.retrieval.sql.status == "ok"
    joined = "\n".join(outcome.warnings)
    assert "metadata is unavailable" in joined
    assert "unoptimized" not in joined


def test_artifact_location_can_be_selected_from_the_environment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv(UI_ARTIFACT_DIR_ENV, str(tmp_path))
    monkeypatch.setenv(UI_PROGRAM_FILENAME_ENV, V2_PROGRAM_FILENAME)
    monkeypatch.setenv(UI_METADATA_FILENAME_ENV, V2_METADATA_FILENAME)

    service = load_assessment_service()

    assert isinstance(service, LiveAssessmentService)
    assert service._artifact_dir == tmp_path
    assert service._program_filename == V2_PROGRAM_FILENAME
    assert service._metadata_filename == V2_METADATA_FILENAME
