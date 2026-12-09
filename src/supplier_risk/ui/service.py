"""Application-service boundary for the Module 8 Streamlit interface.

The UI never queries a store, builds a DSPy program, or applies a judge rule. It
resolves suppliers and assessments through this module, which composes the
existing interfaces unchanged::

    query_all_sources(supplier_id)                     # Module 5 retrieval
      -> decide_supplier(retrieval_result=..., generator=...)   # Module 6
      -> DecisionResult(retrieval, verdict, judgment)

Only presentation-facing decisions live here: which student module to load from
the persisted artifact, how a missing artifact or language-model configuration
is reported, and which warnings describe the actual result. Nothing is
fabricated: when a decision cannot be produced, the retrieval evidence is still
returned and the reason is carried in :attr:`AssessmentOutcome.error`.

Secrets
-------
No configuration object is stored on an outcome. Error text passes through
:func:`supplier_risk.decision.errors.sanitize_error_message`, and only the
configured student model identifier and the secret-free artifact metadata reach
the UI.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Final, Literal, Protocol, cast

import dspy

from supplier_risk.config import (
    ConfigError,
    LanguageModelSettings,
    load_language_model_settings,
)
from supplier_risk.contracts import (
    Partition,
    Sector,
    SupplierDataset,
    SupplierRecord,
)
from supplier_risk.data.generate import DEFAULT_OUTPUT, DEFAULT_SEED, build_dataset, load_dataset
from supplier_risk.decision.errors import DecisionError, sanitize_error_message
from supplier_risk.decision.lm import build_role_language_models
from supplier_risk.decision.module import VerdictGenerator
from supplier_risk.decision.pipeline import decide_supplier
from supplier_risk.decision.result import DecisionResult
from supplier_risk.optimization.errors import ArtifactError
from supplier_risk.optimization.persistence import (
    DEFAULT_ARTIFACT_DIR,
    METADATA_FILENAME,
    PROGRAM_FILENAME,
    ArtifactMetadata,
    load_compiled_student,
    read_artifact_metadata,
)
from supplier_risk.orchestration.pipeline import query_all_sources
from supplier_risk.orchestration.result import (
    SOURCE_LABELS,
    OrchestrationResult,
    SourceStatus,
)

DEFAULT_DATASET_PATH: Final = DEFAULT_OUTPUT
"""The generated dataset the UI prefers; the deterministic build is the fallback."""

DEFAULT_PROGRAM_FILENAME: Final = PROGRAM_FILENAME
DEFAULT_METADATA_FILENAME: Final = METADATA_FILENAME

# Optional overrides so the page can be pointed at a versioned artifact set (for
# example the Module 7 v2 student) without code changes. Unset means the v1
# artifact the UI has always loaded.
UI_ARTIFACT_DIR_ENV: Final = "SUPPLIER_RISK_UI_ARTIFACT_DIR"
UI_PROGRAM_FILENAME_ENV: Final = "SUPPLIER_RISK_UI_PROGRAM_FILENAME"
UI_METADATA_FILENAME_ENV: Final = "SUPPLIER_RISK_UI_METADATA_FILENAME"

ProgramSource = Literal["compiled", "uncompiled", "unavailable"]
AssessmentStatus = Literal["complete", "partial", "failed", "decision_unavailable"]

ProgramLoader = Callable[[Path], VerdictGenerator]


class UiServiceError(Exception):
    """Raised when the UI cannot obtain suppliers or run an assessment.

    Messages are safe to render: they never contain credentials, ``.env``
    contents, or a traceback.
    """


@dataclass(frozen=True, slots=True)
class SupplierOption:
    """One selectable supplier, built from a validated Module 2 record."""

    supplier_id: str
    legal_name: str
    sector: Sector
    country_code: str
    founded_year: int
    employee_count: int
    partition: Partition

    @classmethod
    def from_record(cls, record: SupplierRecord) -> SupplierOption:
        """Return the selector option for one canonical supplier record."""
        profile = record.profile
        return cls(
            supplier_id=profile.supplier_id,
            legal_name=profile.legal_name,
            sector=profile.sector,
            country_code=profile.country_code,
            founded_year=profile.founded_year,
            employee_count=profile.employee_count,
            partition=record.partition,
        )

    @property
    def sector_label(self) -> str:
        """A display form of the canonical sector value."""
        return self.sector.replace("_", " ").title()


@dataclass(frozen=True, slots=True)
class ModelInfo:
    """Which decision program answered, and its safe configuration facts.

    ``program_source`` is ``"compiled"`` when the persisted Module 7 student was
    loaded, ``"uncompiled"`` when no artifact exists and the Module 6 module is
    used, and ``"unavailable"`` when an artifact exists but cannot be loaded.
    """

    program_source: ProgramSource
    student_model: str | None = None
    artifact_version: str | None = None
    compiled_at: str | None = None
    detail: str | None = None


@dataclass(frozen=True, slots=True)
class AssessmentOutcome:
    """One rendered assessment: evidence, optional decision, and warnings.

    ``retrieval`` is always present, including partial and fully failed results,
    so the UI can show surviving evidence next to the failure. ``decision`` is
    ``None`` exactly when the pipeline could not produce one, and ``error`` then
    explains why in safe terms.
    """

    supplier: SupplierOption
    retrieval: OrchestrationResult
    model: ModelInfo
    decision: DecisionResult | None
    warnings: tuple[str, ...]
    error: str | None
    assessed_at: str

    @property
    def status(self) -> AssessmentStatus:
        """The retrieval outcome, or ``decision_unavailable`` without a decision."""
        if self.decision is None:
            return "decision_unavailable"
        return self.retrieval.outcome


class AssessmentService(Protocol):
    """The surface the Streamlit page depends on.

    Tests replace this boundary with a deterministic double; the page itself is
    exercised unchanged.
    """

    def suppliers(self) -> tuple[SupplierOption, ...]: ...

    def assess(self, supplier_id: str) -> AssessmentOutcome: ...


@dataclass(frozen=True, slots=True)
class _PreparedModel:
    """Internal result of loading the student program and its language model."""

    info: ModelInfo
    program: VerdictGenerator | None
    lm: object | None
    error: str | None
    warnings: tuple[str, ...]


def _default_program_loader(program_path: Path) -> VerdictGenerator:
    """Load the compiled Module 7 student; it is always a ``VerdictGenerator``."""
    return cast(VerdictGenerator, load_compiled_student(program_path))


def _default_lm_builder(settings: LanguageModelSettings) -> object:
    """Return the student-role language model; the teacher is never used here."""
    return build_role_language_models(settings).student


class LiveAssessmentService:
    """The production assessment service composed from the existing pipeline.

    Every collaborator is injectable so tests can exercise this class offline
    while the real Module 5 orchestrator, Module 6 decision path, and judge stay
    in place.
    """

    def __init__(
        self,
        *,
        dataset: SupplierDataset | None = None,
        dataset_path: Path | str = DEFAULT_DATASET_PATH,
        artifact_dir: Path | str = DEFAULT_ARTIFACT_DIR,
        program_filename: str = DEFAULT_PROGRAM_FILENAME,
        metadata_filename: str = DEFAULT_METADATA_FILENAME,
        env_file: Path | str = Path(".env"),
        environ: Mapping[str, str] | None = None,
        retrieve: Callable[[str], OrchestrationResult] | None = None,
        generator_factory: Callable[[], VerdictGenerator] | None = None,
        program_loader: ProgramLoader | None = None,
        lm_builder: Callable[[LanguageModelSettings], object] | None = None,
        clock: Callable[[], datetime] | None = None,
        seed: int = DEFAULT_SEED,
    ) -> None:
        self._dataset = dataset
        self._dataset_path = Path(dataset_path)
        self._artifact_dir = Path(artifact_dir)
        self._program_filename = program_filename
        self._metadata_filename = metadata_filename
        self._env_file = env_file
        self._environ = environ
        self._retrieve = query_all_sources if retrieve is None else retrieve
        self._generator_factory = (
            VerdictGenerator if generator_factory is None else generator_factory
        )
        self._program_loader = (
            _default_program_loader if program_loader is None else program_loader
        )
        self._lm_builder = _default_lm_builder if lm_builder is None else lm_builder
        self._clock = (lambda: datetime.now(UTC)) if clock is None else clock
        self._seed = seed

    def suppliers(self) -> tuple[SupplierOption, ...]:
        """Return every supplier in the canonical dataset, in id order.

        Raises:
            UiServiceError: if the dataset cannot be read or validated.
        """
        records = sorted(self._load_dataset().suppliers, key=lambda item: item.profile.supplier_id)
        return tuple(SupplierOption.from_record(record) for record in records)

    def assess(self, supplier_id: str) -> AssessmentOutcome:
        """Run one complete assessment through the existing pipeline.

        Retrieval always runs first, so its evidence survives a later model or
        configuration failure. The decision path is exactly
        :func:`~supplier_risk.decision.pipeline.decide_supplier` with the real
        orchestration result supplied, one model call, and the deterministic
        judge.

        Raises:
            UiServiceError: if the supplier is unknown, the dataset is unusable,
                or the orchestrator itself fails instead of returning a result.
        """
        supplier = SupplierOption.from_record(self._record(supplier_id))
        retrieval = self._retrieve_evidence(supplier.supplier_id)
        prepared = self._prepare_model()

        decision: DecisionResult | None = None
        error = prepared.error
        if prepared.program is not None and prepared.lm is not None and error is None:
            try:
                with dspy.context(lm=prepared.lm):
                    decision = decide_supplier(
                        supplier.supplier_id,
                        retrieval_result=retrieval,
                        generator=prepared.program,
                    )
            except DecisionError as failure:
                error = f"{type(failure).__name__}: {sanitize_error_message(str(failure))}"
            except Exception as failure:  # noqa: BLE001 - surfaced, never fatal to the page
                error = (
                    f"assessment failed ({type(failure).__name__}): "
                    f"{sanitize_error_message(str(failure))}"
                )

        warnings = build_assessment_warnings(
            retrieval,
            decision,
            model_warnings=prepared.warnings,
            error=error,
        )
        return AssessmentOutcome(
            supplier=supplier,
            retrieval=retrieval,
            model=prepared.info,
            decision=decision,
            warnings=warnings,
            error=error,
            assessed_at=self._clock().isoformat(timespec="seconds"),
        )

    def _load_dataset(self) -> SupplierDataset:
        """Read the generated dataset, falling back to the deterministic build."""
        if self._dataset is not None:
            return self._dataset
        path = self._dataset_path
        try:
            self._dataset = load_dataset(path) if path.is_file() else build_dataset(self._seed)
        except (OSError, ValueError) as failure:
            raise UiServiceError(
                "supplier dataset is unavailable "
                f"({type(failure).__name__}): {sanitize_error_message(str(failure))}"
            ) from None
        return self._dataset

    def _record(self, supplier_id: str) -> SupplierRecord:
        if not isinstance(supplier_id, str) or not supplier_id.strip():
            raise UiServiceError("supplier id must not be empty")
        canonical = supplier_id.strip().upper()
        for record in self._load_dataset().suppliers:
            if record.profile.supplier_id == canonical:
                return record
        raise UiServiceError(f"unknown supplier id: {supplier_id!r}")

    def _retrieve_evidence(self, supplier_id: str) -> OrchestrationResult:
        try:
            result = self._retrieve(supplier_id)
        except Exception as failure:  # noqa: BLE001 - orchestration contract violation
            raise UiServiceError(
                f"retrieval failed ({type(failure).__name__}): "
                f"{sanitize_error_message(str(failure))}"
            ) from None
        if not isinstance(result, OrchestrationResult):
            raise UiServiceError(
                f"retrieval returned {type(result).__name__}, expected an OrchestrationResult"
            )
        if result.entity.strip().upper() != supplier_id:
            raise UiServiceError(
                f"retrieval result is for {result.entity!r}, but {supplier_id} was requested"
            )
        return result

    def _prepare_model(self) -> _PreparedModel:
        """Load the student program and LM, recording safe failure reasons."""
        notes: list[str] = []
        program_path = self._artifact_dir / self._program_filename
        metadata_path = self._artifact_dir / self._metadata_filename

        source: ProgramSource = "uncompiled"
        program: VerdictGenerator | None = None
        error: str | None = None

        if program_path.is_file():
            try:
                program = self._program_loader(program_path)
                source = "compiled"
            except Exception as failure:  # noqa: BLE001 - a corrupt artifact must fail clearly
                source = "unavailable"
                error = (
                    "compiled student artifact is unusable: "
                    f"{sanitize_error_message(str(failure))}"
                )
        else:
            notes.append(
                f"Compiled student artifact not found at {program_path}; the unoptimized "
                "Module 6 student module is used. Run `make optimize` to compile it."
            )
            try:
                program = self._generator_factory()
            except Exception as failure:  # noqa: BLE001
                source = "unavailable"
                error = (
                    "the Module 6 student module could not be created: "
                    f"{sanitize_error_message(str(failure))}"
                )

        metadata = self._read_metadata(metadata_path, notes)

        student_model: str | None = None
        lm: object | None = None
        try:
            settings = load_language_model_settings(
                env_file=self._env_file, environ=self._environ
            )
        except ConfigError as failure:
            if error is None:
                error = (
                    "language-model configuration is unavailable: "
                    f"{sanitize_error_message(str(failure))}"
                )
        else:
            student_model = settings.student_model
            try:
                lm = self._lm_builder(settings)
            except Exception as failure:  # noqa: BLE001
                if error is None:
                    error = (
                        f"language-model setup failed ({type(failure).__name__}): "
                        f"{sanitize_error_message(str(failure))}"
                    )

        info = ModelInfo(
            program_source=source,
            student_model=student_model,
            artifact_version=None if metadata is None else metadata.artifact_version,
            compiled_at=None if metadata is None else metadata.compiled_at,
            detail=" ".join(notes) if notes else None,
        )
        return _PreparedModel(
            info=info,
            program=program,
            lm=lm,
            error=error,
            warnings=tuple(notes),
        )

    def _read_metadata(
        self, metadata_path: Path, notes: list[str]
    ) -> ArtifactMetadata | None:
        if not metadata_path.is_file():
            return None
        try:
            return read_artifact_metadata(metadata_path)
        except ArtifactError as failure:
            notes.append(
                "Compiled student metadata is unavailable: "
                f"{sanitize_error_message(str(failure))}"
            )
            return None


def build_assessment_warnings(
    retrieval: OrchestrationResult,
    decision: DecisionResult | None,
    *,
    model_warnings: tuple[str, ...] = (),
    error: str | None = None,
) -> tuple[str, ...]:
    """Describe the actual conditions of this assessment, in a stable order.

    Every entry states a condition present in the result: a failed or empty
    source, a partial or failed retrieval, a rejected or overridden verdict, or
    an unavailable decision program. Returns an empty tuple when none applies.
    """
    notes: list[str] = list(model_warnings)

    for source in retrieval.sources:
        label = SOURCE_LABELS[source.name]
        if source.status == "error":
            notes.append(
                f"{label} retrieval failed: {source.error or 'no error detail was returned'}"
            )
        elif source.status == "empty":
            notes.append(f"{label} returned no evidence for this supplier.")

    if retrieval.outcome == "partial":
        failed = ", ".join(retrieval.failed_sources)
        notes.append(
            f"Partial assessment: {len(retrieval.failed_sources)} of "
            f"{len(retrieval.sources)} retrieval sources failed ({failed})."
        )
    elif retrieval.outcome == "failed":
        notes.append("All three retrieval sources failed; no evidence was available.")

    if error is not None:
        notes.append(
            "No decision was produced for this assessment; see the decision section for the reason."
        )

    if decision is not None:
        judgment = decision.judgment
        if not judgment.passed:
            rules = ", ".join(judgment.triggered_rules) or "unspecified"
            notes.append(
                "The rule-based judge rejected the generated verdict "
                f"(rules: {rules}). The final verdict is {judgment.judge_verdict}."
            )
        if (
            judgment.model_verdict is not None
            and judgment.model_verdict != judgment.judge_verdict
        ):
            notes.append(
                "The judge overrode the generated verdict: "
                f"{judgment.model_verdict} -> {judgment.judge_verdict}."
            )
        if decision.verdict.missing_evidence:
            notes.append(
                "The generated verdict reports missing evidence: "
                + "; ".join(decision.verdict.missing_evidence)
            )

    return tuple(notes)


def source_status_label(status: SourceStatus) -> str:
    """Return the display label for an orchestration status, without inventing one."""
    return {"ok": "Success", "empty": "Empty", "error": "Error"}[status]


def load_assessment_service() -> AssessmentService:
    """Build the live service for the Streamlit page.

    This is the single seam the page uses; AppTest suites replace it with a
    deterministic double. The artifact location is configurable through
    :data:`UI_ARTIFACT_DIR_ENV`, :data:`UI_PROGRAM_FILENAME_ENV`, and
    :data:`UI_METADATA_FILENAME_ENV`; when they are unset the v1 artifact the
    page has always loaded is used. A configured-but-missing artifact is reported
    as missing rather than silently replaced by v1.
    """
    artifact_dir = (os.environ.get(UI_ARTIFACT_DIR_ENV) or "").strip()
    program_filename = (os.environ.get(UI_PROGRAM_FILENAME_ENV) or "").strip()
    metadata_filename = (os.environ.get(UI_METADATA_FILENAME_ENV) or "").strip()
    return LiveAssessmentService(
        artifact_dir=Path(artifact_dir) if artifact_dir else DEFAULT_ARTIFACT_DIR,
        program_filename=program_filename or DEFAULT_PROGRAM_FILENAME,
        metadata_filename=metadata_filename or DEFAULT_METADATA_FILENAME,
    )
