"""Reproducible source provenance for Module 7 evaluation runs.

This module records identifiers, versions, and hashes only. It never reads
``.env``, never records environment values, never imports a provider SDK, and has
no access to an API key. Git reads are read-only subprocess calls; when git is
unavailable the git fields are ``None`` rather than guessed.

A dirty working tree is reported as dirty. ``git_head_sha`` is the committed
revision and ``working_tree_fingerprint`` is a SHA-256 of the uncommitted status
and diff text, so an independent reviewer can tell a clean revision from a local
modification without mistaking one for the other.
"""

from __future__ import annotations

import hashlib
import platform
import subprocess
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Final

import dspy

PROJECT_ROOT: Final = Path(__file__).resolve().parents[3]
GIT_TIMEOUT_SECONDS: Final = 10
_TRACKED_PACKAGES: Final[tuple[str, ...]] = ("cloudpickle", "dspy", "pydantic")


@dataclass(frozen=True, slots=True)
class SourceProvenance:
    """Non-secret identity of the code that produced a run.

    ``git_working_tree_dirty`` and ``working_tree_fingerprint`` are ``None`` when
    git could not be read; ``False``/a hash means the tree state is known.
    """

    git_head_sha: str | None
    git_working_tree_dirty: bool | None
    working_tree_fingerprint: str | None
    python_version: str
    dspy_version: str
    package_versions: tuple[tuple[str, str], ...]

    def to_dict(self) -> dict[str, object]:
        """Return a deterministic, JSON-compatible mapping."""
        return {
            "git_head_sha": self.git_head_sha,
            "git_working_tree_dirty": self.git_working_tree_dirty,
            "working_tree_fingerprint": self.working_tree_fingerprint,
            "python_version": self.python_version,
            "dspy_version": self.dspy_version,
            "package_versions": dict(self.package_versions),
        }


def fingerprint_working_tree(status_text: str, diff_text: str) -> str:
    """Return a stable SHA-256 over the status and diff text.

    The inputs are produced by ``git status --porcelain=v1 -uall`` and
    ``git diff``/``git diff --cached``. Nothing else is included, so the same
    working-tree state always produces the same fingerprint.
    """
    canonical = "status\n" + status_text.strip() + "\ndiff\n" + diff_text
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def build_source_provenance(
    *,
    head_sha: str | None,
    status_text: str,
    diff_text: str,
    python_version: str | None = None,
    dspy_version: str | None = None,
    package_versions: tuple[tuple[str, str], ...] | None = None,
) -> SourceProvenance:
    """Build provenance from explicit inputs, without running any process.

    This is the pure constructor used by tests. ``head_sha=None`` means git was
    unavailable, so the dirty flag and fingerprint are also ``None``.
    """
    available = head_sha is not None
    return SourceProvenance(
        git_head_sha=head_sha,
        git_working_tree_dirty=bool(status_text.strip()) if available else None,
        working_tree_fingerprint=(
            fingerprint_working_tree(status_text, diff_text) if available else None
        ),
        python_version=python_version or platform.python_version(),
        dspy_version=dspy_version or str(getattr(dspy, "__version__", "unknown")),
        package_versions=(
            tuple(sorted(package_versions))
            if package_versions is not None
            else _installed_versions()
        ),
    )


def _installed_versions() -> tuple[tuple[str, str], ...]:
    """Return the versions of the packages this project records, sorted by name."""
    versions: dict[str, str] = {}
    for name in _TRACKED_PACKAGES:
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            continue
    versions["dspy"] = str(getattr(dspy, "__version__", "unknown"))
    return tuple(sorted(versions.items()))


def _git(arguments: list[str], working_directory: Path) -> str:
    """Run one read-only git command and return stdout.

    No shell is involved and no credential is passed; git reads the repository
    index/config itself. Failure is handled by the caller.
    """
    completed = subprocess.run(
        ["git", *arguments],
        cwd=working_directory,
        capture_output=True,
        text=True,
        timeout=GIT_TIMEOUT_SECONDS,
        check=True,
    )
    return completed.stdout


def collect_source_provenance(root: Path | None = None) -> SourceProvenance:
    """Collect provenance for the repository containing ``root``.

    Returns a provenance object with ``None`` git fields when git is missing or
    the directory is not a repository. Never raises for that condition.
    """
    working_directory = PROJECT_ROOT if root is None else Path(root)
    try:
        head = _git(["rev-parse", "HEAD"], working_directory).strip()
        if not head:
            raise OSError("git returned no HEAD")
        status_text = _git(
            ["status", "--porcelain=v1", "-uall"], working_directory
        )
        diff_text = _git(["diff", "--no-color"], working_directory) + _git(
            ["diff", "--cached", "--no-color"], working_directory
        )
    except (OSError, subprocess.SubprocessError):
        return build_source_provenance(
            head_sha=None, status_text="", diff_text=""
        )
    return build_source_provenance(
        head_sha=head, status_text=status_text, diff_text=diff_text
    )
