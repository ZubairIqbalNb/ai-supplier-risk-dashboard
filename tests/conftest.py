"""Shared, offline fixtures for the Module 3 retrieval tests.

Only ``tests/test_retrieval_real_model.py`` downloads or loads a real embedding
model; every other retrieval test uses the deterministic doubles from
:mod:`tests.support`.
"""

from __future__ import annotations

import pytest

from supplier_risk.contracts import SupplierDataset
from supplier_risk.data.contracts_v2 import SupplierDatasetV2
from supplier_risk.data.generate import build_dataset
from supplier_risk.data.generate_v2 import build_v2_dataset
from supplier_risk.data.manifest_v2 import ManifestV2, load_default_manifest
from supplier_risk.retrieval.corpus import CorpusDocument, build_corpus
from tests.support import StubEmbedder


@pytest.fixture(scope="session")
def module2_dataset() -> SupplierDataset:
    """The deterministic Module 2 dataset, rebuilt in memory and never written to disk."""
    return build_dataset()


@pytest.fixture(scope="session")
def corpus_documents(module2_dataset: SupplierDataset) -> tuple[CorpusDocument, ...]:
    return build_corpus(module2_dataset)


@pytest.fixture
def stub_embedder() -> StubEmbedder:
    return StubEmbedder()


@pytest.fixture(scope="session")
def v2_manifest() -> ManifestV2:
    """The canonical v2 manifest, parsed and validated once per session."""
    return load_default_manifest()


@pytest.fixture(scope="session")
def v2_dataset(v2_manifest: ManifestV2) -> SupplierDatasetV2:
    """The deterministic v2 dataset, rebuilt in memory and never written to disk."""
    return build_v2_dataset(v2_manifest)
