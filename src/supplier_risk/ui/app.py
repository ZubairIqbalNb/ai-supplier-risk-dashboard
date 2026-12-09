"""Streamlit entry point for the Module 8 transparency interface.

Run it with::

    make ui
    # or
    uv run --locked streamlit run src/supplier_risk/ui/app.py

The page holds no database queries, DSPy signatures, model loading, or judge
rules. Supplier resolution and each assessment go through
:mod:`supplier_risk.ui.service`, which composes the existing Module 3-6
interfaces. Rendering only reads the typed result structures, so a rerun never
re-runs retrieval or a model call unless the user presses the assessment button.
"""

from __future__ import annotations

import streamlit as st
from streamlit.delta_generator import DeltaGenerator

from supplier_risk.decision.errors import sanitize_error_message
from supplier_risk.orchestration.result import SOURCE_LABELS, SourceEvidence
from supplier_risk.ui import service as service_module
from supplier_risk.ui.service import (
    AssessmentOutcome,
    AssessmentService,
    ModelInfo,
    SupplierOption,
    UiServiceError,
    source_status_label,
)

APP_TITLE = "Supplier Risk Intelligence Dashboard"
DESCRIPTION = (
    "Evidence-grounded supplier risk assessment. One assessment retrieves from three "
    "independent sources, passes the unchanged raw contexts to the DSPy decision module, "
    "and applies the deterministic rule-based judge. Every source status, raw context, "
    "and judge rule stays visible so the verdict can be checked against its evidence."
)
SOURCES_CAPTION = (
    "SQL: delivery and defect metrics  ·  FAISS + BM25: contract and complaint documents  ·  "
    "Neo4j: ownership and parent-company graph"
)

STATE_KEY = "supplier_risk_assessment"
ERROR_KEY = "supplier_risk_assessment_error"
SELECTOR_KEY = "supplier_risk_supplier_selector"


def main() -> None:
    """Render the dashboard using the live application service."""
    render_dashboard(service_module.load_assessment_service())


def render_dashboard(service: AssessmentService) -> None:
    """Render the whole page for one assessment service."""
    st.set_page_config(page_title=APP_TITLE, layout="wide")
    status_slot = _render_header()

    try:
        suppliers = service.suppliers()
    except UiServiceError as error:
        st.error(str(error))
        return
    except Exception as error:  # noqa: BLE001 - never expose a traceback
        st.error(
            f"supplier loading failed ({type(error).__name__}): "
            f"{sanitize_error_message(str(error))}"
        )
        return

    if not suppliers:
        st.warning("The supplier dataset is empty; no assessment can be run.")
        return

    selected = _render_supplier_selection(suppliers)

    outcome = _stored_outcome()
    if outcome is not None and outcome.supplier.supplier_id != selected.supplier_id:
        # Defensive: a stored result must never be shown for another supplier.
        _clear_assessment()
        outcome = None

    if st.button("Run supplier risk assessment", type="primary"):
        _run_assessment(service, selected.supplier_id)

    outcome = _stored_outcome()
    # Rendered only now: the caption describes the outcome this run actually has.
    _render_assessment_status(status_slot, outcome)

    stored_error = _stored_error()
    if stored_error is not None:
        st.error(stored_error)

    if outcome is None:
        st.info(
            "No assessment has been run for this supplier. Select a supplier and use "
            "**Run supplier risk assessment** to retrieve evidence and produce a verdict."
        )
        return

    _render_verdict(outcome)
    st.divider()
    _render_source_overview(outcome)
    _render_source_section(
        "SQL — Delivery and defect metrics", "SQL", outcome.retrieval.sql
    )
    _render_source_section(
        "FAISS — Contract and complaint evidence", "FAISS", outcome.retrieval.faiss
    )
    _render_source_section(
        "Neo4j — Ownership and parent-company graph", "GRAPH", outcome.retrieval.graph
    )
    st.divider()
    _render_explanation(outcome)
    _render_warnings(outcome)
    _render_metadata(outcome)


def _render_header() -> DeltaGenerator:
    """Render the static header and reserve the live status caption's slot.

    Streamlit executes the page top to bottom, so a caption written here would
    still describe the state from *before* the assessment button handler ran.
    The placeholder keeps the caption in its original header position and is
    filled once this run's outcome is known, which needs no extra retrieval or
    model call.
    """
    st.title(APP_TITLE)
    st.markdown(DESCRIPTION)
    st.caption(SOURCES_CAPTION)
    return st.empty()


def _render_assessment_status(
    slot: DeltaGenerator, outcome: AssessmentOutcome | None
) -> None:
    """Write the header status caption for the outcome this run produced."""
    if outcome is None:
        slot.caption("Assessment status: no assessment has been run in this session.")
        return
    slot.caption(
        f"Assessment status: **{outcome.status.replace('_', ' ')}** · "
        f"supplier {outcome.supplier.supplier_id} · "
        f"assessed {outcome.assessed_at} (UTC)"
    )


def _render_supplier_selection(suppliers: tuple[SupplierOption, ...]) -> SupplierOption:
    """Render the selector and the selected supplier's real record metadata."""
    by_id = {supplier.supplier_id: supplier for supplier in suppliers}
    options = tuple(by_id)

    if st.session_state.get(SELECTOR_KEY) not in options:
        st.session_state[SELECTOR_KEY] = options[0]

    st.subheader("Supplier selection")
    selected_id = st.selectbox(
        "Supplier",
        options=options,
        key=SELECTOR_KEY,
        on_change=_on_supplier_change,
        format_func=lambda value: f"{value} — {by_id[value].legal_name}",
    )
    selected = by_id[selected_id]

    st.markdown(f"**{selected.legal_name}**")
    columns = st.columns(4)
    columns[0].metric("Supplier ID", selected.supplier_id)
    columns[1].metric("Sector", selected.sector_label)
    columns[2].metric("Country", selected.country_code)
    columns[3].metric("Employees", f"{selected.employee_count:,}")
    st.caption(
        f"Founded {selected.founded_year} · dataset partition {selected.partition} · "
        "source: validated Module 2 supplier record"
    )
    st.caption(
        "An assessment runs the existing parallel retrieval pipeline and exactly one "
        "decision-model call."
    )
    return selected


def _on_supplier_change() -> None:
    """Drop a previous assessment as soon as the selection changes."""
    _clear_assessment()


def _clear_assessment() -> None:
    st.session_state.pop(STATE_KEY, None)
    st.session_state.pop(ERROR_KEY, None)


def _stored_outcome() -> AssessmentOutcome | None:
    stored = st.session_state.get(STATE_KEY)
    return stored if isinstance(stored, AssessmentOutcome) else None


def _stored_error() -> str | None:
    stored = st.session_state.get(ERROR_KEY)
    return stored if isinstance(stored, str) and stored else None


def _run_assessment(service: AssessmentService, supplier_id: str) -> None:
    """Run one assessment and store it; a rerun never re-triggers it."""
    with st.spinner("Running retrieval and the decision pipeline…"):
        try:
            outcome = service.assess(supplier_id)
        except UiServiceError as error:
            _clear_assessment()
            st.session_state[ERROR_KEY] = str(error)
            return
        except Exception as error:  # noqa: BLE001 - surface safely, never a traceback
            _clear_assessment()
            st.session_state[ERROR_KEY] = (
                f"assessment failed ({type(error).__name__}): "
                f"{sanitize_error_message(str(error))}"
            )
            return
    st.session_state[ERROR_KEY] = None
    st.session_state[STATE_KEY] = outcome


def _render_verdict(outcome: AssessmentOutcome) -> None:
    st.header("Final verdict and judge outcome")
    decision = outcome.decision
    if decision is None:
        st.error("No decision was produced for this assessment.")
        if outcome.error is not None:
            st.markdown(f"**Reason:** {outcome.error}")
        st.caption("The retrieval evidence below is still the actual result of the pipeline.")
        return

    judgment = decision.judgment
    columns = st.columns(3)
    columns[0].metric("DSPy-generated verdict", decision.verdict.verdict)
    columns[1].metric(
        "Rule-based judge", "Accepted" if judgment.passed else "Rejected"
    )
    columns[2].metric("Final accepted verdict", decision.final_verdict)

    if decision.accepted and decision.final_verdict == "APPROVE":
        st.success("Final verdict: APPROVE — the judge accepted the generated verdict.")
    elif decision.accepted:
        st.warning("Final verdict: FLAG — the judge accepted the generated verdict.")
    else:
        rules = ", ".join(judgment.triggered_rules) or "no rule named"
        st.error(
            "Final verdict: FLAG — the rule-based judge rejected the generated verdict "
            f"({rules})."
        )

    st.subheader("Rule-based judge detail")
    st.markdown(
        f"**Generated verdict:** {judgment.model_verdict or 'invalid or unavailable'} · "
        f"**Judge verdict:** {judgment.judge_verdict} · "
        f"**Accepted:** {'yes' if judgment.passed else 'no'}"
    )
    if judgment.triggered_rules:
        st.markdown("**Triggered rules:** " + ", ".join(judgment.triggered_rules))
    else:
        st.caption("No judge rule was triggered.")
    if judgment.reasons:
        st.markdown("**Judge reasons**")
        for reason in judgment.reasons:
            st.markdown(f"- {reason}")


def _render_source_overview(outcome: AssessmentOutcome) -> None:
    retrieval = outcome.retrieval
    st.header("Retrieval source status")
    st.markdown(
        f"**Retrieval outcome:** {retrieval.outcome} · "
        f"**requested entity:** {retrieval.entity} · "
        f"**total elapsed:** {retrieval.elapsed_seconds:.3f}s"
    )
    rows = [
        {
            "Source": SOURCE_LABELS[source.name],
            "Status": source_status_label(source.status),
            "Raw status": source.status,
            "Evidence returned": "yes" if source.has_evidence else "no",
            "Elapsed (s)": round(source.elapsed_seconds, 4),
            "Error": source.error or "",
        }
        for source in retrieval.sources
    ]
    st.dataframe(rows, hide_index=True)
    if retrieval.outcome != "complete":
        st.caption(
            "This is not a complete three-source assessment; the statuses and warnings "
            "record exactly which sources are missing."
        )


def _render_source_section(title: str, label: str, source: SourceEvidence) -> None:
    st.header(title)
    st.markdown(
        f"Status: **{source_status_label(source.status)}** (`{source.status}`) · "
        f"{source.elapsed_seconds:.3f}s"
    )
    if source.status == "error":
        st.error(source.error or "The source failed and returned no error detail.")
    elif source.status == "empty":
        st.info("This source completed but returned no evidence for the supplier.")

    with st.expander(f"Raw {label} context", expanded=source.status != "ok"):
        # The complete, unmodified context string from the existing engine.
        st.code(source.context, language="text")


def _render_explanation(outcome: AssessmentOutcome) -> None:
    st.header("Decision explanation and evidence references")
    decision = outcome.decision
    if decision is None:
        st.info("No decision explanation is available because no decision was produced.")
        return

    st.markdown("**Rationale**")
    st.markdown(decision.verdict.rationale)

    st.markdown("**Findings**")
    for index, finding in enumerate(decision.verdict.findings, start=1):
        st.markdown(f"{index}. {finding}")

    st.markdown("**Missing evidence listed by the decision module**")
    if decision.verdict.missing_evidence:
        for item in decision.verdict.missing_evidence:
            st.markdown(f"- {item}")
    else:
        st.caption("The decision module listed no missing evidence.")

    st.markdown("**Evidence references**")
    st.markdown(
        "The Module 6 verdict contract has no citation field, so the decision layer returns "
        "no per-finding citation identifiers; the raw contexts above are the evidence behind "
        "this verdict. References that each source actually returns:"
    )
    for source in outcome.retrieval.sources:
        name = SOURCE_LABELS[source.name]
        if source.status == "error":
            st.markdown(f"- **{name}**: retrieval failed — no evidence reference is available.")
        elif source.status == "empty":
            st.markdown(f"- **{name}**: no evidence was returned — no reference is available.")
        elif source.name == "faiss":
            st.markdown(
                "- **FAISS**: document identifiers (`document=...`) and source record "
                "identifiers (`source=contract:...` or `source=complaint:...`) appear in the "
                "raw FAISS context. The synthetic corpus carries no page-number metadata, so "
                "no page references are available."
            )
        elif source.name == "sql":
            st.markdown(
                "- **SQL**: metric names and stored values (`on_time_delivery_rate`, "
                "`defect_rate`, `average_lead_time_days`, `orders_fulfilled`) appear in the "
                "raw SQL context."
            )
        else:
            st.markdown(
                "- **GRAPH**: owner identities, relationship type, hop count, and ownership "
                "percentage appear in the raw graph context."
            )


def _render_warnings(outcome: AssessmentOutcome) -> None:
    st.header("Warnings")
    if not outcome.warnings:
        st.success("No warnings were raised for this assessment.")
        return
    st.markdown(f"{len(outcome.warnings)} condition(s) apply to this assessment:")
    for warning in outcome.warnings:
        st.warning(warning)


def _render_metadata(outcome: AssessmentOutcome) -> None:
    model = outcome.model
    st.header("Assessment metadata")
    st.dataframe(
        _metadata_rows(outcome, model),
        hide_index=True,
    )


def _metadata_rows(outcome: AssessmentOutcome, model: ModelInfo) -> list[dict[str, str]]:
    retrieval = outcome.retrieval
    return [
        {"Field": "Supplier", "Value": outcome.supplier.supplier_id},
        {"Field": "Supplier name", "Value": outcome.supplier.legal_name},
        {"Field": "Assessed at (UTC)", "Value": outcome.assessed_at},
        {"Field": "Assessment status", "Value": outcome.status.replace("_", " ")},
        {"Field": "Retrieval outcome", "Value": retrieval.outcome},
        {"Field": "Retrieval elapsed (s)", "Value": f"{retrieval.elapsed_seconds:.4f}"},
        {"Field": "Student program", "Value": model.program_source},
        {"Field": "Student model", "Value": model.student_model or "not configured"},
        {"Field": "Artifact version", "Value": model.artifact_version or "unavailable"},
        {"Field": "Compiled at", "Value": model.compiled_at or "unavailable"},
    ]


if __name__ == "__main__":
    main()
