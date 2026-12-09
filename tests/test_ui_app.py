"""Streamlit ``AppTest`` coverage for the Module 8 transparency page.

Every test replaces the application-service boundary with
:class:`tests.ui_support.FakeAssessmentService`, so the page is exercised
unchanged while no store, model, or credential is touched.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from dspy.utils.dummies import DummyLM
from streamlit.testing.v1 import AppTest

from supplier_risk.data.generate import build_dataset
from supplier_risk.decision.module import VerdictGenerator
from supplier_risk.ui.app import APP_TITLE
from supplier_risk.ui.service import LiveAssessmentService, UiServiceError
from tests.decision_support import RecordingPredictor, make_retrieval, prediction
from tests.ui_support import (
    MODEL_INFO,
    OPTION_ONE,
    OPTION_TWO,
    FakeAssessmentService,
    make_outcome,
    make_verdict,
)

APP_PATH = Path(__file__).resolve().parents[1] / "src" / "supplier_risk" / "ui" / "app.py"

APPROVE_RATIONALE = (
    "SQL metrics are stable, FAISS reports no adverse contract or complaint wording, "
    "and the graph confirms a majority-owned subsidiary."
)

TEXT_ELEMENTS = (
    "title",
    "header",
    "subheader",
    "markdown",
    "caption",
    "code",
    "info",
    "warning",
    "error",
    "success",
    "text",
)


def _visible_text(at: AppTest) -> str:
    parts: list[str] = []
    for element_type in TEXT_ELEMENTS:
        for element in at.get(element_type):
            value = getattr(element, "value", None)
            if isinstance(value, str):
                parts.append(value)
    for metric in at.metric:
        parts.extend(item for item in (metric.label, metric.value) if isinstance(item, str))
    return "\n".join(parts)


def _labels(at: AppTest) -> list[str]:
    return [metric.label for metric in at.metric]


def _status_caption(at: AppTest) -> str:
    """Return the single header status caption this page rendered."""
    statuses = [
        item.value
        for item in at.caption
        if isinstance(item.value, str) and item.value.startswith("Assessment status:")
    ]
    assert len(statuses) == 1, statuses
    return statuses[0]


def _values(at: AppTest) -> list[str]:
    return [metric.value for metric in at.metric]


def _run(fake: FakeAssessmentService) -> AppTest:
    return AppTest.from_file(str(APP_PATH), default_timeout=60).run()


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> FakeAssessmentService:
    service = FakeAssessmentService(
        suppliers=(OPTION_ONE, OPTION_TWO),
        outcomes={
            "SUP-001": make_outcome(supplier=OPTION_ONE),
            "SUP-002": make_outcome(supplier=OPTION_TWO),
        },
    )
    monkeypatch.setattr(
        "supplier_risk.ui.service.load_assessment_service", lambda: service
    )
    return service


def test_dashboard_renders_and_populates_the_supplier_selector(
    fake: FakeAssessmentService,
) -> None:
    at = _run(fake)

    assert not at.exception
    assert at.title[0].value == APP_TITLE
    assert len(at.selectbox) == 1
    assert at.selectbox[0].value == "SUP-001"
    assert list(at.selectbox[0].options) == [
        "SUP-001 — Norvend Components Ltd",
        "SUP-002 — Halcyon Circuitry GmbH",
    ]
    assert "Norvend Components Ltd" in _visible_text(at)
    assert "Electronics" in _visible_text(at)

    buttons = [button.label for button in at.button]
    assert "Run supplier risk assessment" in buttons

    # Opening the page alone never runs an assessment.
    assert fake.assess_calls == []
    assert "Final accepted verdict" not in _labels(at)


def test_assessment_displays_all_sources_decisions_and_metadata(
    fake: FakeAssessmentService,
) -> None:
    at = _run(fake)
    at.button[0].click().run()

    assert not at.exception
    assert fake.assess_calls == ["SUP-001"]

    text = _visible_text(at)
    # Raw contexts from all three engines are inspectable and unmodified.
    assert "on_time_delivery_rate=0.809" in text
    assert "document_id=complaint:CMP-001-01" in text
    assert "SUBSIDIARY_OF 70.0%" in text

    statuses = at.dataframe[0].value
    assert list(statuses["Source"]) == ["SQL", "FAISS", "GRAPH"]
    assert list(statuses["Status"]) == ["Success", "Success", "Success"]
    assert list(statuses["Raw status"]) == ["ok", "ok", "ok"]

    labels = _labels(at)
    assert "DSPy-generated verdict" in labels
    assert "Rule-based judge" in labels
    assert "Final accepted verdict" in labels
    values = dict(zip(labels, _values(at), strict=True))
    assert values["DSPy-generated verdict"] == "FLAG"
    assert values["Rule-based judge"] == "Accepted"
    assert values["Final accepted verdict"] == "FLAG"

    assert "The Module 6 verdict contract has no citation field" in text
    assert any("No warnings were raised" in item.value for item in at.success)

    metadata = at.dataframe[1].value
    fields = dict(zip(metadata["Field"], metadata["Value"], strict=True))
    assert fields["Student program"] == "compiled"
    assert fields["Student model"] == MODEL_INFO.student_model
    assert fields["Artifact version"] == "module7.v1"

    # An ordinary rerun must not repeat retrieval or the model call.
    at.run()
    assert fake.assess_calls == ["SUP-001"]
    assert "DSPy-generated verdict" in _labels(at)


def test_selected_supplier_is_passed_to_the_service(
    fake: FakeAssessmentService,
) -> None:
    at = _run(fake)
    at.selectbox[0].select("SUP-002").run()

    assert at.selectbox[0].value == "SUP-002"
    at.button[0].click().run()

    assert fake.assess_calls == ["SUP-002"]
    assert "Halcyon Circuitry GmbH" in _visible_text(at)

    assert at.session_state.get("supplier_risk_assessment") is not None


def test_changing_supplier_clears_the_previous_assessment(
    fake: FakeAssessmentService,
) -> None:
    at = _run(fake)
    at.button[0].click().run()
    assert "DSPy-generated verdict" in _labels(at)

    at.selectbox[0].select("SUP-002").run()

    assert "Final accepted verdict" not in _labels(at)
    assert any(
        "No assessment has been run for this supplier" in item.value for item in at.info
    )
    assert fake.assess_calls == ["SUP-001"]


def test_partial_retrieval_and_judge_rejection_are_shown(
    fake: FakeAssessmentService, monkeypatch: pytest.MonkeyPatch
) -> None:
    rejected = make_outcome(
        supplier=OPTION_ONE,
        statuses={"graph": "error"},
        verdict=make_verdict(verdict="APPROVE"),
    )
    service = FakeAssessmentService(
        suppliers=(OPTION_ONE,), default_outcome=rejected
    )
    monkeypatch.setattr(
        "supplier_risk.ui.service.load_assessment_service", lambda: service
    )

    at = _run(service)
    at.button[0].click().run()

    text = _visible_text(at)
    assert "[GRAPH ERROR]" in text
    assert "GRAPH retrieval failed" in text
    assert "Partial assessment" in text
    assert "unacknowledged_failed_source" in text
    assert "rejected the generated verdict" in text

    values = dict(zip(_labels(at), _values(at), strict=True))
    assert values["DSPy-generated verdict"] == "APPROVE"
    assert values["Rule-based judge"] == "Rejected"
    assert values["Final accepted verdict"] == "FLAG"

    statuses = at.dataframe[0].value
    assert list(statuses["Status"]) == ["Success", "Success", "Error"]


def test_empty_evidence_is_represented_as_empty(
    fake: FakeAssessmentService, monkeypatch: pytest.MonkeyPatch
) -> None:
    empty = make_outcome(
        supplier=OPTION_ONE,
        statuses={"sql": "empty", "faiss": "empty", "graph": "empty"},
    )
    service = FakeAssessmentService(suppliers=(OPTION_ONE,), default_outcome=empty)
    monkeypatch.setattr(
        "supplier_risk.ui.service.load_assessment_service", lambda: service
    )

    at = _run(service)
    at.button[0].click().run()

    statuses = at.dataframe[0].value
    assert list(statuses["Status"]) == ["Empty", "Empty", "Empty"]
    assert list(statuses["Evidence returned"]) == ["no", "no", "no"]
    assert any(
        "completed but returned no evidence" in item.value for item in at.info
    )
    assert any(
        "returned no evidence for this supplier" in item.value for item in at.warning
    )


def test_missing_decision_keeps_evidence_and_explains_the_failure(
    fake: FakeAssessmentService, monkeypatch: pytest.MonkeyPatch
) -> None:
    unavailable = make_outcome(
        supplier=OPTION_ONE,
        with_decision=False,
        error=(
            "language-model configuration is unavailable: Missing or blank required "
            "environment variable(s): GEMINI_API_KEY"
        ),
    )
    service = FakeAssessmentService(
        suppliers=(OPTION_ONE,), default_outcome=unavailable
    )
    monkeypatch.setattr(
        "supplier_risk.ui.service.load_assessment_service", lambda: service
    )

    at = _run(service)
    at.button[0].click().run()

    assert not at.exception
    text = _visible_text(at)
    assert "on_time_delivery_rate=0.809" in text
    assert "document_id=complaint:CMP-001-01" in text
    assert "GEMINI_API_KEY" in text
    assert any(
        "No decision was produced for this assessment" in item.value for item in at.error
    )
    assert "DSPy-generated verdict" not in _labels(at)
    assert any("No decision was produced" in item.value for item in at.warning)


def test_service_failures_are_shown_without_secrets_or_tracebacks(
    fake: FakeAssessmentService, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = FakeAssessmentService(
        suppliers=(OPTION_ONE,),
        failure=RuntimeError(
            "provider rejected GEMINI_API_KEY=super-secret-key and "
            "bolt://neo4j:hunter2@localhost:7687"
        ),
    )
    monkeypatch.setattr(
        "supplier_risk.ui.service.load_assessment_service", lambda: service
    )

    at = _run(service)
    at.button[0].click().run()

    assert not at.exception
    text = _visible_text(at)
    assert "super-secret-key" not in text
    assert "hunter2" not in text
    assert "***" in text
    assert "RuntimeError" in text
    assert "No decision was produced" not in text
    assert "Final accepted verdict" not in _labels(at)


def test_service_error_messages_are_rendered_verbatim(
    fake: FakeAssessmentService, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = FakeAssessmentService(
        suppliers=(OPTION_ONE,),
        failure=UiServiceError("unknown supplier id: 'SUP-999'"),
    )
    monkeypatch.setattr(
        "supplier_risk.ui.service.load_assessment_service", lambda: service
    )

    at = _run(service)
    at.button[0].click().run()

    assert not at.exception
    assert any("unknown supplier id" in item.value for item in at.error)


def test_supplier_loading_failure_renders_safely(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = FakeAssessmentService(failure=None)
    service.suppliers = lambda: (_ for _ in ()).throw(  # type: ignore[method-assign]
        UiServiceError("supplier dataset is unavailable: invalid document")
    )
    monkeypatch.setattr(
        "supplier_risk.ui.service.load_assessment_service", lambda: service
    )

    at = _run(service)

    assert not at.exception
    assert any("invalid document" in item.value for item in at.error)
    assert not at.selectbox


def test_live_service_partial_failure_shows_the_real_error_and_surviving_evidence(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """One failing source: the page shows its real error and the other two raw contexts."""
    service = LiveAssessmentService(
        dataset=build_dataset(),
        artifact_dir=tmp_path / "empty",
        environ={
            "GEMINI_API_KEY": "test-only-key",
            "GEMINI_TEACHER_MODEL": "teacher-model",
            "GEMINI_STUDENT_MODEL": "student-model",
        },
        retrieve=lambda supplier_id: make_retrieval(supplier_id, {"graph": "error"}),
        generator_factory=lambda: VerdictGenerator(
            predictor=RecordingPredictor(
                prediction(verdict="APPROVE", rationale=APPROVE_RATIONALE)
            )
        ),
        lm_builder=lambda settings: DummyLM([]),
    )
    monkeypatch.setattr(
        "supplier_risk.ui.service.load_assessment_service", lambda: service
    )

    at = _run(service)
    at.button[0].click().run()

    text = _visible_text(at)
    # The failed source keeps its genuine error; nothing is invented for it.
    assert "[GRAPH ERROR] RuntimeError: store unavailable" in text
    assert "GRAPH retrieval failed: [GRAPH ERROR] RuntimeError: store unavailable" in text
    # The two successful sources keep their complete raw contexts.
    assert "on_time_delivery_rate=0.809 defect_rate=0.0291" in text
    assert "document_id=complaint:CMP-001-01 severity=HIGH category=QUALITY" in text

    statuses = at.dataframe[0].value
    assert list(statuses["Source"]) == ["SQL", "FAISS", "GRAPH"]
    assert list(statuses["Status"]) == ["Success", "Success", "Error"]
    assert list(statuses["Evidence returned"]) == ["yes", "yes", "no"]

    # The existing failure policy applies: a rejected APPROVE becomes FLAG.
    values = dict(zip(_labels(at), _values(at), strict=True))
    assert values["DSPy-generated verdict"] == "APPROVE"
    assert values["Rule-based judge"] == "Rejected"
    assert values["Final accepted verdict"] == "FLAG"
    assert "Partial assessment" in text
    assert "unacknowledged_failed_source" in text


def test_header_caption_reports_no_assessment_before_any_run(
    fake: FakeAssessmentService,
) -> None:
    at = _run(fake)

    assert _status_caption(at) == (
        "Assessment status: no assessment has been run in this session."
    )


def test_header_caption_reflects_the_assessment_in_the_same_run(
    fake: FakeAssessmentService,
) -> None:
    at = _run(fake)
    at.button[0].click().run()

    caption = _status_caption(at)
    assert "complete" in caption
    assert "supplier SUP-001" in caption
    assert "assessed 2026-12-04T10:00:00+00:00 (UTC)" in caption
    assert "no assessment has been run" not in caption
    assert fake.assess_calls == ["SUP-001"]


def test_header_caption_names_the_assessed_supplier(fake: FakeAssessmentService) -> None:
    at = _run(fake)
    at.selectbox[0].select("SUP-002").run()
    at.button[0].click().run()

    caption = _status_caption(at)
    assert "supplier SUP-002" in caption
    assert "SUP-001" not in caption
    assert fake.assess_calls == ["SUP-002"]


def test_header_caption_resets_when_the_supplier_changes(
    fake: FakeAssessmentService,
) -> None:
    at = _run(fake)
    at.button[0].click().run()
    assert "supplier SUP-001" in _status_caption(at)

    at.selectbox[0].select("SUP-002").run()

    assert _status_caption(at) == (
        "Assessment status: no assessment has been run in this session."
    )
    assert fake.assess_calls == ["SUP-001"]


def test_reruns_keep_the_caption_and_never_repeat_the_assessment(
    fake: FakeAssessmentService,
) -> None:
    at = _run(fake)
    at.button[0].click().run()

    at.run()
    at.run()

    assert fake.assess_calls == ["SUP-001"]
    assert "supplier SUP-001" in _status_caption(at)
    assert "DSPy-generated verdict" in _labels(at)
