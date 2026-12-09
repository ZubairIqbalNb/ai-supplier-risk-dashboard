"""Module 8 transparency UI: an application-service boundary plus Streamlit page.

The service (:mod:`supplier_risk.ui.service`) composes the existing Module 3-6
interfaces and holds no retrieval or decision logic of its own. The page
(:mod:`supplier_risk.ui.app`) renders the returned evidence, verdicts, and
warnings without re-querying anything.
"""

from __future__ import annotations

from supplier_risk.ui.service import (
    AssessmentOutcome,
    AssessmentService,
    AssessmentStatus,
    LiveAssessmentService,
    ModelInfo,
    SupplierOption,
    UiServiceError,
    load_assessment_service,
)

__all__ = [
    "AssessmentOutcome",
    "AssessmentService",
    "AssessmentStatus",
    "LiveAssessmentService",
    "ModelInfo",
    "SupplierOption",
    "UiServiceError",
    "load_assessment_service",
]
