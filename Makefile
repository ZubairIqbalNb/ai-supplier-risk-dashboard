.PHONY: install lock index graph-ingest sql-build neo4j-up neo4j-down optimize ui ui-v2 test test-graph test-real-model lint typecheck check v2-manifest v2-generate v2-labels v2-graph-ingest v2-evaluate v2-ablate

install:
	uv sync --locked --group dev

lock:
	uv lock

index:
	uv run --locked python -m supplier_risk.retrieval.build

neo4j-up:
	docker compose up -d neo4j

neo4j-down:
	docker compose stop neo4j

graph-ingest:
	uv run --locked python -m supplier_risk.graph.ingest

sql-build:
	uv run --locked python -m supplier_risk.sql.build

# Module 7: compile the DSPy student with BootstrapFewShot and evaluate it.
# This makes real language-model API calls; `make check` does not.
optimize:
	uv run --locked python -m supplier_risk.optimization

# Module 7 v2: the additive manifest-driven benchmark. The first four targets are
# offline; v2-evaluate and v2-ablate make real language-model calls.
v2-manifest:
	uv run --locked python -m supplier_risk.optimization.cli_v2 validate-manifest

v2-generate:
	uv run --locked python -m supplier_risk.data.generate_v2

v2-labels:
	uv run --locked python -m supplier_risk.optimization.cli_v2 validate-labels

v2-graph-ingest:
	uv run --locked python -m supplier_risk.graph.ingest_v2

v2-evaluate:
	uv run --locked python -m supplier_risk.optimization.cli_v2 evaluate --mode both

v2-ablate:
	uv run --locked python -m supplier_risk.optimization.cli_v2 evaluate --mode uncompiled

# Module 8: launch the Streamlit transparency UI through the project environment.
# It loads the v1 compiled student by default and says so when that artifact is
# missing. Set SUPPLIER_RISK_UI_ARTIFACT_DIR / _PROGRAM_FILENAME / _METADATA_FILENAME
# to load a different compiled artifact; a configured-but-missing artifact is
# reported as missing, never replaced silently by v1.
ui:
	uv run --locked streamlit run src/supplier_risk/ui/app.py

# Module 8 with the v2 compiled student. Same page, same loader, same judge; only
# the artifact location differs, so the metadata panel reports module7.v2.
ui-v2:
	SUPPLIER_RISK_UI_ARTIFACT_DIR=$(CURDIR)/artifacts/optimization_v2 \
	SUPPLIER_RISK_UI_PROGRAM_FILENAME=optimized_student_v2.json \
	SUPPLIER_RISK_UI_METADATA_FILENAME=optimized_student_v2.metadata.json \
	uv run --locked streamlit run src/supplier_risk/ui/app.py

test:
	uv run --locked pytest -q

test-graph:
	SUPPLIER_RISK_NEO4J_TESTS=1 uv run --locked pytest -q -m neo4j

test-real-model:
	SUPPLIER_RISK_REAL_MODEL_TESTS=1 uv run --locked pytest -q -m real_model

lint:
	uv run --locked ruff check .

typecheck:
	uv run --locked mypy src/supplier_risk

check: lint typecheck test
