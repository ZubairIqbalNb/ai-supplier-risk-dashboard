# AI Supplier Risk Dashboard

A multi-source supplier risk assessment system that retrieves evidence from three
independent stores, generates a structured verdict with a DSPy module, and
validates that verdict with a deterministic rule-based judge.

Supplier risk decisions are poorly served by a single data source. Delivery and
defect metrics say nothing about contract language or complaint history; contract
text says nothing about ownership; ownership says nothing about on-time delivery.
This project therefore keeps structured facts (SQLite), unstructured evidence
(FAISS dense + BM25 lexical retrieval over contracts and complaints), and
ownership relationships (Neo4j) in separate sources, queries them concurrently,
and preserves each source's provenance all the way to the final verdict.

The decision layer deliberately separates two mechanisms:

- a **DSPy `ChainOfThought` module**, compiled with `BootstrapFewShot`, which
  produces a structured verdict from the three labeled evidence contexts;
- a **deterministic judge**, which is ordinary Python business rules and never
  calls a model.

The model reasons; the rules decide what may be accepted. That separation is what
makes the output auditable and keeps a bad generation from silently becoming an
`APPROVE`.

This is an engineering and research implementation built on a synthetic
benchmark. It is **not** a production-certified compliance, sanctions-screening,
or procurement system, and its measured results are illustrative rather than
statistically generalizable.

---

## Contents

- [Status and scope](#status-and-scope)
- [Key capabilities](#key-capabilities)
- [Architecture](#architecture)
- [Technology stack](#technology-stack)
- [Repository structure](#repository-structure)
- [Data sources and retrieval](#data-sources-and-retrieval)
- [End-to-end execution flow](#end-to-end-execution-flow)
- [Decision logic](#decision-logic)
- [DSPy optimization](#dspy-optimization)
- [Evaluation methodology](#evaluation-methodology)
- [Experimental results](#experimental-results)
- [Streamlit dashboard](#streamlit-dashboard)
- [Installation](#installation)
- [Environment configuration](#environment-configuration)
- [Running the project](#running-the-project)
- [Testing and quality assurance](#testing-and-quality-assurance)
- [Known limitations](#known-limitations)
- [Engineering decisions](#engineering-decisions)
- [Future work](#future-work)
- [Documentation and license](#documentation-and-license)

---

## Status and scope

Implemented and exercised:

- a deterministic synthetic dataset, v1 (`module2.v1`) and v2 (`module2.v2`);
- SQLite structured retrieval, FAISS + BM25 hybrid retrieval, Neo4j graph
  retrieval, and a parallel three-source orchestrator;
- a DSPy verdict signature and module, a strict verdict contract, and a
  deterministic judge;
- `BootstrapFewShot` teacher/student compilation, compiled-artifact persistence,
  evaluation, ablations, stability runs, and a v2 benchmark CLI;
- a Streamlit transparency dashboard.

Not implemented: authentication, authorization, deployment manifests,
monitoring, retention/audit storage, a citation schema inside the verdict
contract, text-to-SQL, and multi-agent or tool-calling orchestration. Nothing in
this repository claims production readiness.

Two generations of the pipeline coexist:

| Generation | Dataset | Retrieval used for decisions | Label policy | Status |
|---|---|---|---|---|
| v1 (Modules 1–8) | `module2.v1`, 24 suppliers | live SQLite + FAISS/BM25 + Neo4j via `query_all_sources` | `module7.labels.v1` | default pipeline and default UI |
| v2 (Module 7 benchmark) | `module2.v2`, 24 suppliers from a YAML manifest | in-memory contexts built from the validated v2 dataset | `module7.labels.v2` | additive benchmark with ablations and stability |

The v1 pipeline is what the dashboard runs. The v2 benchmark builds its three
signature contexts directly from the validated dataset records
(`optimization/examples_v2.py`) rather than querying the live stores, so its
retrieval is deterministic and store-independent. The v2 graph can additionally
be ingested into Neo4j (`ingest_v2`), but that ingestion is not on the evaluation
path. See [Known limitations](#known-limitations).

---

## Key capabilities

- **Multi-source retrieval** — SQL, FAISS/BM25, and Neo4j queried for the same
  supplier, with no source acting as another's fallback.
- **SQL supplier performance** — identity, partition, and annual delivery/defect
  metrics from SQLite.
- **Contract and complaint retrieval** — one document per record, dense
  (`all-MiniLM-L6-v2` + FAISS `IndexFlatIP`) and lexical (`BM25Okapi`) rankings
  fused with Reciprocal Rank Fusion.
- **Ownership and risk propagation** — bounded Neo4j traversal (v1
  `SUBSIDIARY_OF` / `JOINT_VENTURE_WITH`) and a v2 `OWNED_BY` chain with planted
  owner risk status evaluated up to three hops.
- **Parallel orchestration** — three sources submitted to a `ThreadPoolExecutor`
  before any is awaited, then collected independently.
- **Partial-failure tolerance** — `complete` / `partial` / `failed` outcomes with
  per-source `ok` / `empty` / `error` status and tagged error text.
- **Evidence-aware decision generation** — one structured DSPy call over exactly
  three labeled contexts, validated against a frozen verdict contract.
- **`APPROVE` / `FLAG` verdicts** — the only two permitted values; no invented
  risk score or confidence.
- **DSPy teacher/student optimization** — real `dspy.BootstrapFewShot` with the
  teacher LM used only for compilation.
- **Deterministic v2 benchmark** — manifest-driven planted facts, fixed
  partitions, and 12 `APPROVE` / 12 `FLAG` labels.
- **Cumulative and leave-one-out ablations** — six source configurations, each
  keeping all three signature inputs and marking removed sources explicitly.
- **Failure-aware stability evaluation** — repeated runs reporting verdict
  stability and evidence stability separately.
- **Evaluation provenance** — source revision, working-tree fingerprint, and
  dependency versions recorded by the current code (with a caveat for the
  archived runs; see [Experimental results](#experimental-results)).
- **Streamlit transparency UI** — verdict, judge outcome, warnings, per-source
  status, and every raw context visible on one page.

---

## Architecture

The production path is a single retrieval step followed by a single model call.
There is no agent loop, no tool selection, no retry chain, and no LangGraph.

```mermaid
flowchart TB
    A["Supplier identity<br/>SUP-NNN"] --> B["query_all_sources(entity)<br/>ThreadPoolExecutor, 3 workers"]
    B --> C["SQL source<br/>SQLite suppliers + delivery_metrics"]
    B --> D["FAISS + BM25 source<br/>contract and complaint documents"]
    B --> E["Neo4j source<br/>ownership graph"]
    C --> F["OrchestrationResult<br/>3 labeled contexts + status"]
    D --> F
    E --> F
    F --> G["DSPy student, ChainOfThought<br/>SupplierRiskSignature"]
    G --> H["Verdict contract validation<br/>strict, frozen, extra=forbid"]
    H --> I["Deterministic judge<br/>6 rules, no model call"]
    I --> J["Final verdict<br/>APPROVE or FLAG + triggered rules"]
    F --> K["Streamlit dashboard<br/>source statuses, raw contexts, warnings"]
    J --> K
```

Two properties of this diagram matter:

1. The three retrieval paths are independent and concurrent. A failed source is
   reported as failed; it is never replaced by another source's evidence.
2. The judge sits after the model, not beside it. It can reject or downgrade a
   verdict but never upgrades one.

---

## Technology stack

Versions are the ranges declared in `pyproject.toml`; no version is invented
here.

| Technology | Declared requirement | Role in this project |
|---|---|---|
| Python | `>=3.12,<3.13` | Runtime for every component |
| `uv` | Lockfile-driven environment | `uv sync --locked`, all Make targets run through `uv run --locked` |
| DSPy | `>=3,<4` | Signature, `ChainOfThought`, `BootstrapFewShot`, module save/load |
| Gemini | configured via environment | Teacher and student language models (provider prefix `gemini/`) |
| SQLite (`sqlite3`, stdlib) | standard library | Structured supplier and delivery/defect store |
| FAISS (`faiss-cpu`) | `>=1.9,<2` | Dense vector index (`IndexFlatIP` over normalized vectors) |
| `rank-bm25` | `>=0.2.2,<0.3` | Lexical ranking (`BM25Okapi`) |
| `sentence-transformers` | `>=3,<6` | Local CPU embedding model `all-MiniLM-L6-v2` (384-d) |
| PyTorch | `>=2.4,<3`, CPU wheel index | Backend for the embedding model |
| NumPy | `>=1.26,<3` | Vector and matrix handling |
| Neo4j driver | `>=5.15,<6` | Graph ingestion, bounded traversal, typed errors |
| Neo4j (Docker) | `neo4j:5.26-community` | Local graph service from `compose.yaml` |
| Pydantic | `>=2.11,<3` | Strict, frozen, extra-forbidding data contracts |
| `python-dotenv` | `>=1.0,<2` | Reading `.env` without mutating the environment |
| Streamlit | `>=1.36,<2` | Transparency dashboard |
| pytest | `>=8,<10` | Test suite and `AppTest` UI tests |
| Ruff | `>=0.6` | Linting |
| mypy | `>=1.11` | Static type checking (`disallow_untyped_defs`) |

`pyproject.toml` pins `torch` to `https://download.pytorch.org/whl/cpu` with
`explicit = true`, so the lockfile contains no CUDA or `nvidia-*` packages and the
project runs on CPU only.

---

## Repository structure

```text
ai-supplier-risk-dashboard/
├── pyproject.toml              # dependencies, pytest markers, Ruff, mypy
├── uv.lock                     # locked resolution (CPU torch index)
├── Makefile                    # all supported developer commands
├── compose.yaml                # Neo4j 5.26 Community, loopback-only ports
├── .env.example                # variable names only, placeholder values
├── docs/
│   ├── schema.md               # store schemas, artifact layout, contracts
│   └── ASSIGNMENT_TRACEABILITY.md
├── src/supplier_risk/
│   ├── config.py               # Settings, Neo4jSettings, LanguageModelSettings
│   ├── contracts.py            # v1 Pydantic contracts + partition constants
│   ├── data/
│   │   ├── generate.py         # deterministic v1 dataset generator
│   │   ├── generate_v2.py      # manifest-driven v2 generator
│   │   ├── contracts_v2.py     # v2 source-fact contracts
│   │   ├── manifest_v2.py      # manifest loader and structural validation
│   │   └── manifest/archetypes.v2.yaml
│   ├── retrieval/              # corpus, dense, lexical, rrf, pipeline, build
│   ├── sql/                    # schema, store, pipeline, build
│   ├── graph/                  # v1 schema/store/pipeline/ingest, v2 *_v2 modules
│   ├── orchestration/          # parallel retrieval pipeline and result types
│   ├── decision/               # signature, module, verdict, judge, pipeline, lm
│   ├── optimization/           # labels, examples, metric, evaluation, optimizer,
│   │                           # persistence, provenance, ablation_v2, CLIs
│   └── ui/                     # Streamlit page and application service
├── tests/                      # unit, offline integration, opt-in live tests
├── data/generated/             # generated datasets and SQLite store (Git-ignored)
└── artifacts/                  # retrieval indexes and compiled students (Git-ignored)
```

Package responsibilities:

| Package | Responsibility |
|---|---|
| `data/` | Canonical contracts and deterministic dataset generation for both generations |
| `retrieval/` | Document corpus, FAISS index, BM25 index, RRF fusion, artifact validation |
| `sql/` | SQLite schema, atomic build, parameterized `query_sql` |
| `graph/` | Neo4j schemas, conflict-checked ingestion, bounded `query_graph`, v2 graph plans |
| `orchestration/` | Concurrent submission, per-source isolation, typed `OrchestrationResult` |
| `decision/` | DSPy signature/module, verdict contract, deterministic judge, one-call pipeline |
| `optimization/` | Label policies, example construction, metric, evaluation, optimizer, persistence, provenance, v2 ablations |
| `ui/` | Composition boundary and rendering; contains no store query, signature, or judge rule |

---

## Data sources and retrieval

### SQL — structured delivery and defect facts

The SQLite store is built from the validated v1 dataset and contains exactly
`dataset_metadata` (one row), `suppliers` (24 rows), and `delivery_metrics`
(24 rows). Contract text and ownership edges are deliberately **not** duplicated
here.

`query_sql(entity)` accepts a supplier id or exact legal name and returns one
labeled context:

```text
[SQL] supplier=SUP-001 name=Norvend Components Ltd partition=train
scope=delivery+defect-metrics source=sqlite table=delivery_metrics
delivery_metrics=1
1. period=FY2025 on_time_delivery_rate=0.809 defect_rate=0.0291 average_lead_time_days=13.4 orders_fulfilled=3970
```

The metrics that influence an assessment are on-time delivery rate, defect rate,
average lead time, and orders fulfilled, alongside identity and partition. A
known supplier with no stored observation returns `delivery_metrics=0`, which is
empty evidence, not an error. Queries are parameterized SQL; there is no
natural-language-to-SQL layer.

### FAISS and BM25 — unstructured contract and complaint evidence

Every contract and complaint record becomes exactly one document (66 documents
for the default seed: 32 contracts, 34 complaints). Document ids are derived from
the source record (`contract:CON-001-01`, `complaint:CMP-001-01`), so repeated
builds produce identical ids.

| Component | Implementation |
|---|---|
| Embedding model | `sentence-transformers/all-MiniLM-L6-v2`, 384 dimensions, CPU, loaded lazily |
| Vector index | FAISS `IndexFlatIP` over L2-normalized vectors (cosine similarity) |
| Lexical index | `rank_bm25.BM25Okapi`, `k1=1.5`, `b=0.75`, tokenizer `module3.v1` |
| Fusion | `RRF(d) = Σ 1 / (k + rank_i(d))`, one-based ranks, `k = 60` |
| Filters | exact `supplier_id` and `partition` metadata filters applied before fusion |
| Artifacts | `artifacts/retrieval/` (Git-ignored) |

With an active filter both engines search the whole corpus (the corpus is small
and this prevents filtered documents from being missed); without a filter each
engine returns `min(max(top_k × 4, top_k), document_count)` candidates. The `4×`
window is a documented default, not a tuned value.

`query_faiss(entity)` returns a `[FAISS]` context covering contract and complaint
documents only. Unknown suppliers and missing or corrupt artifacts produce
`[FAISS ERROR]` strings. Reload validation checks the manifest, corpus
fingerprint, counts, index type/dimension/alignment, duplicated identity fields,
embedding model, tokenizer version, BM25 parameters, and every persisted token
list; artifacts are JSON + FAISS, never pickle.

The semantic layer never asserts supplier performance; it returns text and
metadata. A semantic match is evidence to read, not a metric.

### Neo4j — ownership and risk propagation

**v1 graph (used by the dashboard).** One optional parent per supplier, stored as
a typed edge from child to parent:

```cypher
(:Supplier)-[:SUBSIDIARY_OF|:JOINT_VENTURE_WITH {ownership_percentage}]->(:Company)
```

`SUBSIDIARY_OF` requires ownership strictly greater than 50%;
`JOINT_VENTURE_WITH` requires at most 50%. The canonical dataset has 24 suppliers,
24 ownership links, and 10 parent companies, so every supplier is depth 1.

`query_graph(entity)` traverses a bounded neighborhood: **at most 3 ownership
hops**, **at most 200 paths read**, and **at most 25 relationships returned**,
deduplicated by `(child, parent, type)` and deterministically ordered. Discovery
is undirected so a supplier's parent and fellow subsidiaries are reachable, but
every returned line keeps its stored direction. Transaction timeout is 10 s and
connection timeout is 5 s; there is no unbounded retry. A supplier with no edges
returns `ownership_relationships=0` — a successful empty result.

The v1 graph never asserts legal control, sanctions, financial risk, or a verdict.

**v2 graph (benchmark).** The v2 manifest defines an explicit owner chain with a
different convention:

```cypher
(owned)-[:OWNED_BY {ownership_percentage}]->(owner)
```

The edge starts at the owned entity and points at its owner, so traversal follows
outgoing `OWNED_BY` edges up to **3 hops**, evaluating owner risk at hops 1, 2,
and 3. Owner nodes carry `risk_status` (`CLEAR` / `FLAGGED`) and a controlled
`risk_reason` from `{NONE, SANCTIONS_ADJACENT, EXPORT_CONTROL_VIOLATION,
FINANCIAL_FRAUD_INVESTIGATION, FORCED_LABOR_EXPOSURE}`. Validation requires unique
owner ids, resolvable endpoints, at most one owner edge per entity, no cycles, and
chains within the hop bound. The v2 dataset contains 21 owner nodes and 21
`OWNED_BY` edges: 9 suppliers have no owner, 9 have one hop, and 6 have two. No
planted chain reaches three hops, so the three-hop bound is enforced by validation
and tests but not exercised by benchmark data. Ownership percentage never affects
the v2 owner-risk rule.

`ingest_v2` writes `Supplier` and `Owner` nodes plus `OWNED_BY` edges in one
transaction and verifies stored counts. It is separate from the evaluation path.

### Source isolation

The three sources are independent evidence sources by design:

- **No duplication.** SQLite stores metrics, FAISS/BM25 stores text, Neo4j stores
  ownership. Contract and complaint tables and ownership tables exist only as
  proposed schemas in `docs/schema.md`; they are not created, so two stores cannot
  disagree about the same fact.
- **No cross-source fallback.** Each source resolves the entity itself and returns
  its own tagged context. The orchestrator joins labeled sections; it does not
  merge, summarize, or repair them.
- **No metadata leakage into model inputs (v2).** Archetype, gold label,
  rationale, ablation expectation, and manifest version are evaluation metadata
  and are excluded from example objects by construction. The supervised target is
  used only by the metric and optimizer, never as a signature input.
- **Failure is explicit.** A failed source reaches the model as `[SQL ERROR]`,
  `[FAISS ERROR]`, or `[GRAPH ERROR]`, and the signature instructions forbid
  treating that as "no risk".

---

## End-to-end execution flow

1. **Supplier selection.** The UI lists suppliers from the validated dataset and
   passes a canonical `SUP-NNN` id.
2. **Retrieval.** `query_all_sources(entity)` submits `query_sql`, `query_faiss`,
   and `query_graph` to a `ThreadPoolExecutor` before awaiting any of them.
3. **Collection.** Each source resolves independently and returns a labeled
   context plus status and elapsed time. Source order is fixed at `SQL`, `FAISS`,
   `GRAPH` regardless of completion order.
4. **Outcome classification.** `complete` means no source failed; `empty` evidence
   still counts as complete. `partial` means at least one succeeded and one failed.
   `failed` means all three failed.
5. **Decision generation.** The three complete contexts are passed unchanged to
   one DSPy `ChainOfThought` prediction (`decide_supplier`). Partial retrieval
   keeps its provenance: the failed source's tagged error string is part of the
   input.
6. **Validation.** The prediction is parsed into a strict `SupplierRiskVerdict`:
   known fields only, `APPROVE`/`FLAG` only, rationale 20–800 characters, 1–8
   findings, and a supplier id equal to the requested one.
7. **Judgment.** `judge_verdict` applies deterministic rules and returns the final
   verdict plus triggered rules and reasons.
8. **Presentation.** The UI shows the generated verdict, the judge outcome, the
   final verdict, rationale, findings, missing evidence, per-source statuses,
   warnings, and every raw context verbatim.

Failure behavior is intentionally asymmetric:

- a **successful empty result** is evidence that the source completed and found
  nothing;
- a **failed source** is unknown evidence and must be acknowledged in
  `missing_evidence`;
- a **model failure or contract violation** raises a project error. No verdict is
  produced, and it never becomes an `APPROVE`;
- all three sources failing makes any verdict unverifiable, and the judge rejects
  it (`retrieval_failed`).

---

## Decision logic

### Signature

`SupplierRiskSignature` has exactly three inputs and five outputs.

| Direction | Field | Meaning |
|---|---|---|
| input | `sql_context` | Labeled `[SQL]` delivery/defect evidence or `[SQL ERROR]` |
| input | `faiss_context` | Labeled `[FAISS]` contract/complaint evidence or `[FAISS ERROR]` |
| input | `graph_context` | Labeled `[GRAPH]` ownership evidence or `[GRAPH ERROR]` |
| output | `supplier_id` | `SUP-NNN` as stated in the contexts |
| output | `verdict` | `APPROVE` or `FLAG` |
| output | `rationale` | Concise explanation (20–800 characters) |
| output | `findings` | 1–8 evidence items, each naming its source |
| output | `missing_evidence` | Failed, absent, or incomplete sources |

The instructions require the model to use only supplied evidence, separate adverse
from favorable and missing evidence, acknowledge conflicts, name failed sources,
stay conservative under uncertainty, and avoid claims the stores cannot establish.

### Deterministic judge

| Rule | Meaning |
|---|---|
| `decision_invalid` | No usable validated verdict (missing, malformed, out of contract) |
| `supplier_identity_mismatch` | The verdict names a different supplier |
| `unacknowledged_failed_source` | A failed source is not named in `missing_evidence` |
| `retrieval_failed` | All three sources failed, so no verdict is verifiable |
| `no_evidence_for_approval` | `APPROVE` although no source returned evidence |
| `banned_content` | A hard content rule: banned terms appear in rationale or findings |

Banned terms (`BANNED_TERMS`): `sanction`, `blacklist`, `guarantee`, `no risk`,
`zero risk`, `legal control`, `clean record`. The v2 graph owns a controlled
`risk_reason` vocabulary, so a term may be exempted only when the **graph** source
succeeded and its controlled code states that term (for example
`SANCTIONS_ADJACENT`). SQL prose, FAISS prose, a failed or empty graph source, and
`[GRAPH ERROR]` text never authorize an exemption. Every other term stays
hard-prohibited.

The judge never upgrades a verdict: a rejected `APPROVE` becomes `FLAG`, and a
rejected `FLAG` remains `FLAG`. It imports no DSPy module, calls no model, and is
repeatable for identical input.

### Three different mechanisms, deliberately kept apart

| Mechanism | Where it applies | What it produces |
|---|---|---|
| Synthetic benchmark gold labels | v2 dataset/manifest only | The supervised target used for training and scoring |
| DSPy-generated prediction | Runtime and evaluation | A structured proposal from the three contexts |
| Runtime judge validation | Runtime and evaluation | Acceptance/rejection of that proposal; never a new rationale |

The v2 label policy is a pure function of a supplier's own planted facts
(`module7.labels.v2`):

- `R_OWNER` — `FLAG` when any owner reachable within **3 outgoing `OWNED_BY`
  hops** has `risk_status == FLAGGED`; ownership percentage is ignored.
- `R_METRIC` — `FLAG` when `defect_rate > 0.02` **or**
  `on_time_delivery_rate < 0.85` (both boundaries strict).
- `R_COMPLAINT` — `FLAG` when at least **2** `HIGH`-severity complaints exist.
- Default — `APPROVE`.

The v1 policy (`module7.labels.v1`) differs: it flags on a **single** `HIGH`
complaint, `defect_rate > 0.02`, or `on_time_delivery_rate < 0.85`. The two label
policies are not interchangeable, and results from the two generations are not
comparable.

Labels are computed from raw records only — never from retrieval output, a model
prediction, or an evaluation result. When a v2 example is built, the computed
label must equal the manifest's gold label, otherwise construction fails. That is
the leak check, not an assumption.

---

## DSPy optimization

The optimizer is the real `dspy.BootstrapFewShot`. Compilation is separate from
inference:

- **Teacher** — the stronger model, supplied through `teacher_settings`; used only
  while bootstrapping demonstrations.
- **Student** — the cheaper model, used for the compilation run itself
  (`dspy.context(lm=student)`) and for all inference. `dspy.configure` is never
  called, so configuration cannot leak between requests or tests.

Configuration (`OptimizerSettings`) is validated before any model call. The
recorded v2 run used:

| Setting | Value |
|---|---|
| `max_bootstrapped_demos` | 4 (recorded artifact; current code default is 6) |
| `max_labeled_demos` | 0 |
| `max_rounds` | 1 |
| `max_errors` | `None` |
| `metric_threshold` | `None` |
| `seed` | 0 |
| `train_limit` / `dev_limit` | `None` |

`max_labeled_demos = 0` is deliberate. The dataset has no gold rationale or
findings, so seeding the prompt with raw labeled examples would only add empty
placeholders. Every demonstration is instead bootstrapped from a teacher trace
that the deterministic metric accepted. The recorded log shows four traces
bootstrapped from the first four offered examples.

The v2 training order is deterministic and interleaved so the demonstration
prefix is not all one label:

```text
SUP-001 ARCH_CLEAN                APPROVE
SUP-003 ARCH_CLEAR_PARENT_2HOP    APPROVE
SUP-005 ARCH_CONFLICTED_MITIGATED APPROVE
SUP-008 ARCH_HIDDEN_PARENT        FLAG (graph)
SUP-011 ARCH_COMPLAINT_HEAVY      FLAG (FAISS)
SUP-013 ARCH_BAD_NUMBERS          FLAG (SQL)
```

The remaining training suppliers follow in id order. Every id in that order is
validated to belong to the training partition; dev and held-out ids are rejected.

The metric is the only signal the optimizer sees. It scores `1.0` only when the
prediction parses, the judge accepts it, and the validated verdict equals the
label; everything else scores `0.0`. Binary scoring means a malformed or
rule-breaking payload cannot earn credit by claiming the right verdict.

Compilation is persisted with DSPy's own state API:

| File | Contents |
|---|---|
| `artifacts/optimization_v2/optimized_student_v2.json` | Compiled program state (demonstrations + signature) |
| `artifacts/optimization_v2/optimized_student_v2.metadata.json` | Artifact version, DSPy version, model identifiers, optimizer settings, label policy, dataset/manifest fingerprints, seed, partitions, timestamp, metrics |

No API key, authorization header, or environment value is written. The state file
excludes LM keys by construction, and metadata records model identifiers only.
`load_compiled_student` restores the program without recompiling; the artifact is
portable only within a compatible DSPy and provider environment.

No claim is made that compilation improved performance. In the recorded run it
did not (see below).

---

## Evaluation methodology

### v2 benchmark composition

| Partition | Suppliers | `APPROVE` | `FLAG` |
|---|---:|---:|---:|
| train | 14 | 7 | 7 |
| dev | 4 | 2 | 2 |
| held_out | 6 | 3 | 3 |
| total | 24 | 12 | 12 |

The manifest declares nine archetypes, each with an expected verdict and a
decisive source. Every archetype appears in training at least once, and the
two-hop patterns have at least two training examples.

| Archetype | Expected | Decisive source | Suppliers |
|---|---|---|---|
| `ARCH_CLEAN` | APPROVE | none | SUP-001, 002, 015, 019 |
| `ARCH_CLEAR_PARENT` | APPROVE | none | SUP-007 |
| `ARCH_CLEAR_PARENT_2HOP` | APPROVE | none | SUP-003, 004, 020 |
| `ARCH_CONFLICTED_MITIGATED` | APPROVE | faiss+sql | SUP-005, 016, 021 |
| `ARCH_HIDDEN_PARENT` | FLAG | graph | SUP-008, 017 |
| `ARCH_HIDDEN_PARENT_2HOP` | FLAG | graph | SUP-009, 010, 022 |
| `ARCH_COMPLAINT_HEAVY` | FLAG | faiss | SUP-011, 012, 018, 023 |
| `ARCH_BAD_NUMBERS` | FLAG | sql | SUP-013, 014, 024 |
| `ARCH_NEAR_THRESHOLD` | APPROVE | sql | SUP-006 |

The generated v2 dataset contains 24 suppliers, 24 contracts, 55 complaints
(14 `HIGH`, 18 `MEDIUM`, 23 `LOW`), and the 21-node / 21-edge ownership graph
described earlier. Identities:

- manifest: `module7.manifest.v2`, schema `module2.v2`, label policy
  `module7.labels.v2`
- manifest fingerprint:
  `778d95878319979fbb736c8a1384ab557be8cc04e5a95cc1214c3fb709e2e1aa`
- dataset fingerprint:
  `0a2438c6772f3e5dda8751c2cf3657d06584a50617a287594a8f92173a2cc4a5`
- seed: `20261019`

Filler text (names, dates, neutral contract clauses, complaint prose) is seeded
per supplier and is constrained never to contain a decimal number, severity word,
risk-reason code, owner name, or archetype code, so it cannot add a planted fact.

### Evaluation scope

- The **uncompiled** program is evaluated on `held_out` and pooled over all 24
  suppliers, because nothing was trained on either view.
- The **compiled** program is evaluated on `held_out` only, because train and dev
  were seen during compilation. Dev is also reported for both programs as a second
  view, but it is no longer untouched for the compiled program.

### Metrics, and what counts as a prediction

- **Accuracy** = correct / total. A correct prediction must be structurally valid,
  judge-accepted, and equal to the expected label.
- **Per-class precision / recall / F1** are computed from accepted predictions
  only. An undefined ratio is reported as `null`, never coerced to `0.0`.
- **Macro-F1** is the arithmetic mean of the `APPROVE` and `FLAG` F1 values, and is
  `null` when either is undefined. A single-class evaluation is never reported as
  a two-class score.
- **Invalid outputs** are payloads that do not satisfy the verdict contract.
- **Judge rejections** are structurally valid payloads the judge refused.
- **Failed model calls** are provider or runtime failures.
- All three categories are "no prediction" for scoring: they can never be a true
  positive and count against accuracy. They are reported separately so a rejection
  is not confused with a malformed payload.

These are distinct metrics and are not interchangeable:

1. **Verdict accuracy** — did the accepted verdict match the label?
2. **Evidence / citation coverage** — did the validated rationale or findings
   mention a source tag (`[SQL]`, `[FAISS]`, `[GRAPH]`)? Citation presence is
   recorded per example, but it is not proof that the source caused the verdict.
3. **Source necessity** — ablation observations, reported per case.
4. **Verdict stability** — did repeated runs produce the same final verdict?
5. **Evidence / reasoning stability** — did repeated runs produce the same
   validated evidence text? Reported separately from verdict stability.

### Ablations

Six scenarios are implemented, and each keeps all three signature inputs:

- **Cumulative:** `sql` → `sql+faiss` → `sql+faiss+graph`
- **Leave-one-out:** `all_minus_graph`, `all_minus_faiss`, `all_minus_sql`

A removed source is replaced by an explicit
`[<SOURCE> ERROR] source excluded by ablation scenario ...` marker, so the prompt
format never changes and the model can see what is missing. Each held-out source
has exactly one "decisive" supplier in the manifest (graph: SUP-022, FAISS:
SUP-023, SQL: SUP-024). With one case per source, held-out source necessity is a
per-case observation, not a statistic. In the recorded run, removing a source did
not flip those suppliers' final verdicts; the ablation therefore does **not**
demonstrate causal source necessity.

### Stability

Stability runs repeat the same examples three times and compare outcomes. Verdict
stability and evidence stability are reported separately per supplier. Remote
models are nondeterministic, so stability is measured, not assumed.

### Provenance

The current code records, per evaluation run: git HEAD, whether the working tree is
dirty, a SHA-256 fingerprint of `git status` + `git diff`, Python version, DSPy
version, and versions of tracked packages. It records identifiers only — never
`.env` values. Git reads are read-only subprocess calls; when git is unavailable
the fields are `None` rather than guessed.

Caveat: the archived v2 results in `artifacts/optimization_v2/` predate these
fields. Their metadata block has no `provenance` key and no judge-policy version,
so the exact source revision of those runs is not recorded. Their dataset and
manifest fingerprints are recorded and are shown above.

---

## Experimental results

All numbers below are copied from the archived JSON artifacts. They were produced
with teacher `gemini/gemini-3.8-flash` and student `gemini/gemini-3.5-flash-lite`
under DSPy 3.4.1, compiled at `2026-12-06T17:22:23Z`. They are a single recorded
run, not an average.

The archived v2 report schema predates the mutually exclusive
`invalid_outputs` / `model_failures` breakdown, so only `invalid`,
`judge_rejections`, and `accepted` can be reported for it. No missing metric has
been reconstructed.

### Held-out partition (`SUP-019` … `SUP-024`)

| Program | Correct / total | Accuracy | Macro-F1 | APPROVE P / R / F1 | FLAG P / R / F1 | Invalid | Judge rejections | Accepted |
|---|---:|---:|---:|---|---|---:|---:|---:|
| Uncompiled baseline | 5 / 6 | 0.8333 | 0.9000 | 1.00 / 1.00 / 1.00 | 1.00 / 0.67 / 0.80 | 0 | 1 | 5 |
| Compiled student | 4 / 6 | 0.6667 | 0.7333 | 1.00 / 0.67 / 0.80 | 0.67 / 0.67 / 0.67 | 0 | 1 | 5 |

The compiled student answered **one fewer** held-out supplier correctly than the
uncompiled baseline. Compilation did not improve this benchmark.

### Development partition

| Program | Correct / total | Accuracy | Macro-F1 | APPROVE P / R / F1 | FLAG P / R / F1 | Invalid | Judge rejections | Accepted |
|---|---:|---:|---:|---|---|---:|---:|---:|
| Uncompiled baseline | 4 / 4 | 1.0000 | 1.0000 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 0 | 0 | 4 |
| Compiled student | 2 / 4 | 0.5000 | 0.6667 | 1.00 / 0.50 / 0.67 | 1.00 / 0.50 / 0.67 | 1 | 2 | 2 |

Dev is not a clean generalization test for the compiled program (it was seen
during compilation), but it points the same direction: two fewer correct and two
judge rejections.

The archived dev-compiled record reports `invalid = 1` and `judge_rejections = 2`
alongside `accepted = 2` of 4. Those counts do not reconcile under the current
mutually exclusive no-prediction accounting, so they are reproduced exactly as
stored rather than reinterpreted or silently corrected.

### Pooled uncompiled view (all 24 suppliers)

| Program | Correct / total | Accuracy | Macro-F1 | Judge rejections | Invalid |
|---|---:|---:|---:|---:|---:|
| Uncompiled, all three sources | 20 / 24 | 0.8333 | 0.8869 | 3 | 0 |

### Ablations (held-out, 6 suppliers)

| Scenario | Sources | Uncompiled correct | Uncompiled accuracy | Compiled correct | Compiled accuracy | Uncompiled invalid / rejections | Compiled invalid / rejections |
|---|---|---:|---:|---:|---:|---|---|
| `sql` | SQL | 3 / 6 | 0.5000 | 3 / 6 | 0.5000 | 0 / 0 | 0 / 0 |
| `sql+faiss` | SQL, FAISS | 3 / 6 | 0.5000 | 3 / 6 | 0.5000 | 0 / 0 | 0 / 0 |
| `sql+faiss+graph` | all three | 5 / 6 | 0.8333 | 4 / 6 | 0.6667 | 0 / 1 | 0 / 1 |
| `all_minus_graph` | SQL, FAISS | 3 / 6 | 0.5000 | 3 / 6 | 0.5000 | 0 / 0 | 0 / 0 |
| `all_minus_faiss` | SQL, GRAPH | 2 / 6 | 0.3333 | 2 / 6 | 0.3333 | 0 / 1 | 0 / 2 |
| `all_minus_sql` | FAISS, GRAPH | 1 / 6 | 0.1667 | 2 / 6 | 0.3333 | 2 / 3 | 0 / 1 |

Observations that follow directly from the table:

- For the uncompiled program, adding sources never reduced accuracy
  (0.50 → 0.50 → 0.83), and removing any single source reduced it (0.17–0.50).
- For the compiled program, adding sources raised accuracy (0.50 → 0.50 → 0.67),
  and removing any single source reduced it (0.50, 0.33, 0.33).
- Judge rejections appear in several scenarios (1–3 per scenario), and the
  uncompiled `all_minus_sql` scenario also produced 2 invalid outputs, so output
  validity and judge acceptance remain material reliability factors.
- The manifest's three decisive cases did not change verdict when their decisive
  source was removed in the recorded run, so these tables cannot establish causal
  source necessity.

### Stability (held-out, 3 runs)

| Program | Verdict stable | Evidence stable | Suppliers |
|---|---|---|---|
| Uncompiled | yes | yes | 6 |
| Compiled | yes | yes | 6 |

All six held-out suppliers produced identical verdict sequences across three runs
under both programs. This says nothing about suppliers outside this small set.

### Legacy v1 optimization results (not comparable)

`artifacts/optimization/evaluation_results.json` records the earlier v1
benchmark under `module7.labels.v1` and the older metric policy. It is retained
for traceability but must not be compared with the v2 tables.

| Partition | Program | Correct / total | Accuracy | Macro-F1 | Judge rejections | Comparison |
|---|---|---:|---:|---:|---:|---|
| dev | baseline | 2 / 4 | 0.5000 | 0.5000 | 0 | unchanged |
| dev | optimized | 2 / 4 | 0.5000 | 0.5000 | 0 | unchanged |
| held_out | baseline | 6 / 6 | 1.0000 | `null` (single-class) | 0 | unchanged |
| held_out | optimized | 6 / 6 | 1.0000 | `null` (single-class) | 0 | unchanged |

The v1 held-out partition is `FLAG`-only, so its accuracy is trivially
satisfiable and its macro-F1 is mathematically undefined. It is not evidence of
model quality.

### Critical disclosures

- **The held-out examples have been inspected.** During development, audit, and
  these analyses, individual held-out supplier outcomes were read. The held-out
  partition is therefore **not** an untouched, blind, or independent test set, and
  it must not be described as one.
- **Compilation did not improve the recorded result.** Accuracy fell from 0.833 to
  0.667 on held-out and from 1.000 to 0.500 on dev.
- **The sample is tiny.** Six held-out suppliers, one run, one model pair. A
  one-case change moves accuracy by 16.7 percentage points. Nothing here supports
  a statistically meaningful generalization claim.
- **The benchmark is synthetic.** Planted facts make archetypes separable by
  construction; they do not model real supplier behavior, real contracts, or real
  ownership registries.
- **No held-out result was used to tune the reported prompt or weights.** The
  reported compiled artifact is the one that was saved; its dev and held-out
  numbers are as recorded.

---

## Streamlit dashboard

`make ui` launches `src/supplier_risk/ui/app.py`. The page is a transparency view,
not a separate pipeline:

- supplier selector with validated identity, sector, country, employee count, and
  partition;
- an explicit **Run supplier risk assessment** action; ordinary reruns do not
  re-run retrieval or a model call;
- final verdict, DSPy-generated verdict, and judge accepted/rejected status;
- rationale, findings, and missing evidence;
- per-source status table (`ok` / `empty` / `error`, evidence present, elapsed
  time, error text);
- the complete raw `[SQL]`, `[FAISS]`, and `[GRAPH]` contexts in code blocks,
  expanded automatically when a source is empty or failed;
- warnings for failed or empty sources, partial and failed retrieval, judge
  rejection, judge override, missing evidence, and an unavailable decision;
- metadata: student program source (compiled / uncompiled / unavailable), student
  model identifier, artifact version, compilation timestamp, and timings;
- safe error rendering through `sanitize_error_message`; `st.exception` is never
  used and no `Settings`, API key, or `.env` content is rendered.

Artifact selection is explicit and does **not** default to v2:

| Variable | Default |
|---|---|
| `SUPPLIER_RISK_UI_ARTIFACT_DIR` | `artifacts/optimization` |
| `SUPPLIER_RISK_UI_PROGRAM_FILENAME` | `optimized_student.json` |
| `SUPPLIER_RISK_UI_METADATA_FILENAME` | `optimized_student.metadata.json` |

So `make ui` loads the **v1** compiled student when it exists, and falls back to
the uncompiled Module 6 `VerdictGenerator` with a visible warning when the file is
absent. If the artifact exists but cannot be loaded, no decision is produced and
the error is shown; the retrieved evidence still renders. A configured-but-missing
artifact is reported as missing at the configured path; it is not silently
replaced. `make ui-v2` sets all three variables to the v2 artifact so the same
page uses the v2 student. Because the v2 student was compiled on v2-shaped
contexts, running it over v1 contexts is a cross-generation mismatch and should be
treated as a demonstration, not as a validated configuration.

---

## Installation

Prerequisites:

- Python 3.12
- `uv` (the project is locked and expects lockfile-driven sync)
- Docker with Compose, for the local Neo4j service
- network access for the first dependency sync and the first embedding-model
  download (`all-MiniLM-L6-v2`, about 90 MB, cached outside the repository)
- a Gemini API key for any model-backed command

```bash
git clone https://github.com/ZubairIqbalNb/ai-supplier-risk-dashboard.git
cd ai-supplier-risk-dashboard

# Python 3.12 environment, core plus dev dependencies, lockfile enforced
make install          # uv sync --locked --group dev

# Local configuration: variable names only in the template
cp .env.example .env
```

Fill `.env` locally. It is Git-ignored and must never be committed.

---

## Environment configuration

All variables are read by `src/supplier_risk/config.py` or by tests. Names are
verified against the source; values must never appear in documentation or logs.

| Variable | Required | Purpose |
|---|---|---|
| `GEMINI_API_KEY` | for any model-backed command | Gemini credential, held as `SecretStr` |
| `GEMINI_TEACHER_MODEL` | for compilation/evaluation and any decision | Teacher model identifier; `gemini/` is added when no provider prefix is present |
| `GEMINI_STUDENT_MODEL` | for compilation/evaluation and any decision | Student model identifier; used for inference |
| `NEO4J_URI` | graph commands | Bolt/Neo4j URI, default `bolt://localhost:7687`; credentials in the URI are rejected |
| `NEO4J_USER` | graph commands | Neo4j user, default `neo4j` |
| `NEO4J_PASSWORD` | graph commands and Compose | Neo4j password; required by the graph loader and by `compose.yaml` |
| `LOG_LEVEL` | optional | `DEBUG`/`INFO`/`WARNING`/`ERROR`/`CRITICAL`, default `INFO` |
| `SUPPLIER_RISK_UI_ARTIFACT_DIR` | optional | Override the UI artifact directory |
| `SUPPLIER_RISK_UI_PROGRAM_FILENAME` | optional | Override the UI program filename |
| `SUPPLIER_RISK_UI_METADATA_FILENAME` | optional | Override the UI metadata filename |
| `SUPPLIER_RISK_NEO4J_TESTS` | opt-in | `1` enables live Neo4j integration tests |
| `SUPPLIER_RISK_REAL_MODEL_TESTS` | opt-in | `1` enables real embedding-model tests |

Template (placeholders only — `.env.example` ships with blank model values and
must be filled):

```dotenv
GEMINI_API_KEY=your_api_key_here
GEMINI_TEACHER_MODEL=your_teacher_model_here
GEMINI_STUDENT_MODEL=your_student_model_here

NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=your_neo4j_password_here

LOG_LEVEL=INFO
```

The intended current teacher/student configuration is:

```dotenv
GEMINI_TEACHER_MODEL=gemini-3.8-flash
GEMINI_STUDENT_MODEL=gemini-3.5-flash-lite
```

The loader hardcodes neither value: it requires both variables to be present and
non-blank, then adds the `gemini/` provider prefix, so the runtime identifiers
resolve to `gemini/gemini-3.8-flash` (teacher) and
`gemini/gemini-3.5-flash-lite` (student). Roles are passed through unchanged:
the optimizer receives the teacher via `teacher_settings`, and inference runs
under the student LM.

The archived v1 and v2 artifacts record the same identifiers, so the historical
results correspond to the intended current model pair rather than a different
model generation. They remain historical records and are not rewritten.

Secrets are loaded through `pydantic.SecretStr`, masked in representations and
error messages, and never written to compiled artifacts, evaluation results, or
logs. Provider error text is sanitized before it reaches an exception message.

---

## Running the project

All commands run through `uv run --locked`; the Make targets wrap the same
invocations.

### Dataset and stores

```bash
# v1 dataset: data/generated/suppliers.json (offline, deterministic)
uv run --locked python -m supplier_risk.data.generate

# SQLite store: data/generated/suppliers.sqlite (offline)
make sql-build

# Retrieval artifacts: artifacts/retrieval/ (first run downloads the embedding model)
make index

# Neo4j 5.26 Community, loopback-only ports; needs NEO4J_PASSWORD in .env
make neo4j-up
docker compose ps neo4j          # wait for (healthy)
make graph-ingest

# Stop without deleting the named data volume
make neo4j-down
```

Dataset generation accepts `--seed` and `--output`, and the retrieval build accepts
`--dataset`, `--artifacts-dir`, and `--embedding-model`. Rebuilding is the only
supported way to refresh a store; queries never create or modify one.

### v2 benchmark data

```bash
make v2-manifest        # validate data/manifest/archetypes.v2.yaml (offline)
make v2-generate        # write data/generated/suppliers.v2.json (offline)
make v2-labels          # verify labels.v2 against the manifest gold labels (offline)
make v2-graph-ingest    # ingest the v2 OWNED_BY graph into Neo4j (needs Neo4j)
```

Or use the CLI directly:

```bash
uv run --locked python -m supplier_risk.optimization.cli_v2 validate-manifest
uv run --locked python -m supplier_risk.optimization.cli_v2 generate --seed 20261019
uv run --locked python -m supplier_risk.optimization.cli_v2 validate-labels
```

`validate-labels` exits non-zero if the computed v2 labels disagree with the
manifest.

### Streamlit dashboard

```bash
make ui      # v1 compiled student, or the uncompiled module with a warning
make ui-v2   # the v2 compiled student through the same page
```

The UI needs retrieval artifacts and (for a verdict) a working model
configuration. It does not need Neo4j to render, but graph retrieval will report a
tagged error if Neo4j is unreachable.

### Model-backed evaluation

These commands make **real language-model API calls** and consume provider quota.
They are not local-only tests.

```bash
# v1: baseline -> BootstrapFewShot -> re-evaluate, then save artifacts/optimization/
make optimize

# v2: evaluate the uncompiled program (held-out + pooled) and the compiled program
# (held-out + dev), with ablations and stability runs
make v2-evaluate

# v2 uncompiled mode only (writes the same results filename; see the caution below)
make v2-ablate
```

`v2-evaluate` accepts `--mode {uncompiled,compiled,both}`, `--runs`,
`--artifact-dir`, `--env-file`, `--check-config`, and optimizer overrides
(`--max-bootstrapped-demos`, `--max-labeled-demos`, `--max-rounds`,
`--optimizer-seed`, `--train-limit`, `--dev-limit`). Use `--check-config` to
validate configuration without making a model call.

Caution: every `evaluate` mode writes `evaluation_results_v2.json` in the artifact
directory. Running `make v2-ablate` after `make v2-evaluate` overwrites that file.
Archive results between runs if both are needed. The archived
`evaluation_results_v2_uncompiled.json` is a preserved copy of an uncompiled run.

### Static analysis

```bash
make lint        # ruff check .
make typecheck   # mypy src/supplier_risk
make check       # lint + typecheck + the offline test suite
```

`make check` never triggers a remote model call.

---

## Testing and quality assurance

```bash
make test             # uv run --locked pytest -q
make test-graph       # SUPPLIER_RISK_NEO4J_TESTS=1 pytest -q -m neo4j
make test-real-model  # SUPPLIER_RISK_REAL_MODEL_TESTS=1 pytest -q -m real_model
```

The default suite is offline and deterministic: store engines are exercised
against generated datasets, the orchestrator uses real SQL and FAISS/BM25 engines
with a graph double, the decision layer uses fake predictors and fake LM factories,
the UI uses Streamlit `AppTest` with a service double, and evaluation uses
`DummyLM` or injected fakes. No test in the default suite makes a paid model call.

Two opt-in groups exist:

- **18 Neo4j integration tests** (`SUPPLIER_RISK_NEO4J_TESTS=1`) covering
  connectivity, constraints, canonical ingestion, idempotent re-ingestion, edge
  direction, name resolution, unknown and no-evidence behavior, traversal limits,
  and database unavailability. They use a test-only `SUP-9xx` / `ORG-99x`
  namespace and clean up after themselves.
- **2 real local-embedding tests** (`SUPPLIER_RISK_REAL_MODEL_TESTS=1`) that
  download and run `all-MiniLM-L6-v2`.

### Recorded test results and their provenance

- A full-suite run on the current working tree (2026-12-09) reports
  **757 passed, 20 skipped** (18 Neo4j + 2 real-model).
- This also resolves the only failure observed at commit `180a3ca`, where
  `tests/test_decision_lm.py::test_environ_mapping_does_not_read_dotenv` still
  asserted the older `gemini-2.0-flash` value while its fixture supplied
  `gemini-3.5-flash-lite`. The assertion now matches the configured student
  model; the test's purpose — proving an injected environment mapping never
  reads `.env` — is unchanged.
- The 20 skipped tests in that run were skipped, not passed. No live-Neo4j or
  real-embedding coverage is claimed from them.

---

## Known limitations

- **Synthetic, small benchmark.** 24 suppliers, 6 held-out cases, one recorded run.
  Results are illustrative, not statistically meaningful.
- **Held-out is not blind.** Held-out examples and outcomes have been inspected
  during development and audit.
- **No improvement from compilation.** The compiled v2 student scored 4/6 on
  held-out vs 5/6 for the uncompiled baseline, and 2/4 on dev vs 4/4. No cause is
  claimed beyond the recorded run.
- **Model output reliability.** Judge rejections occurred in the recorded runs
  (1 on held-out baseline and compiled; 2 on dev compiled; 3 pooled), so valid
  structured output is not guaranteed.
- **Provider variability.** Remote calls are nondeterministic, rate-limited, and
  subject to transient failure. The pipeline has no retry, backoff, or provider
  failover; a failed call produces no decision.
- **Retrieval is not benchmarked.** The v2 evaluation builds contexts in memory
  from planted facts, so FAISS/BM25 ranking quality and SQLite latency are not
  measured by the v2 numbers. The 66-document corpus uses exact FAISS search;
  recall and latency at larger scale are unmeasured.
- **Graph coverage is shallow.** v1 supports one optional parent per supplier and
  depth-1 canonical data. v2 supports one owner per entity with no planted chain
  longer than two hops, so the three-hop bound is not demonstrated by data.
- **Ablations do not prove causation.** One decisive case per source, no verdict
  flips in the recorded ablations, and compiled ablations are distribution-shifted
  because compilation saw all three sources.
- **The UI defaults to the v1 artifact.** `make ui` does not use the v2 student;
  `make ui-v2` does, but over v1-shaped contexts.
- **Archived provenance is incomplete.** The saved v2 results and artifact metadata
  predate git/working-tree provenance and judge-policy version recording.
- **Optional coverage is opt-in.** Live Neo4j and real embedding tests are skipped
  by default and were skipped in the recorded runs.
- **No production operation.** There is no authentication, authorization,
  deployment configuration, monitoring, retention policy, or compliance
  certification.
- **Not a legal or compliance authority.** The system cannot establish sanctions,
  legal control, or the absence of risk; the judge explicitly rejects such claims.
  It is not a substitute for legal, compliance, or procurement review.

---

## Engineering decisions

- **Independent retrieval sources.** Each store owns a distinct kind of evidence.
  Duplicating text or ownership into SQLite would create a second editable copy
  and make cross-source disagreement invisible.
- **Parallel submission, independent collection.** All three sources are submitted
  before any is awaited; the slowest source, not the sum, bounds latency. A
  barrier-based test proves concurrent submission rather than relying on sleeps.
- **Partial-failure tolerance.** A missing source is reported as an error in its
  own slot, and the surviving evidence is preserved. The alternative — failing the
  whole request — hides usable evidence; the alternative of silently substituting
  another source would fabricate provenance.
- **Strict context isolation.** Exactly three signature inputs, each labeled with
  its source. No fourth context, no merged summary, no re-ranking inside the
  decision layer.
- **Deterministic constraints around a probabilistic component.** The model may
  generate; only rules may accept. That keeps banned claims, identity mismatches,
  and unsupported approvals out of the final verdict.
- **Teacher/student separation.** The stronger model is used only to bootstrap
  demonstrations; inference uses the cheaper student. `dspy.context` scoping
  prevents configuration leakage.
- **Deterministic training order.** `BootstrapFewShot` consumes the trainset in
  order, so the order decides which archetypes the compiled prompt sees. The v2
  order interleaves labels and decisive sources instead of letting id order produce
  an all-`APPROVE` prefix.
- **Manifest-driven synthetic data.** Planted facts, partitions, archetypes, and
  gold labels live in one validated YAML file. Generated filler cannot introduce a
  risk fact, and computed labels must agree with the manifest or construction
  fails.
- **Bounded graph traversal.** Explicit hop and relationship limits, deterministic
  ordering, and preserved edge direction make graph evidence reproducible and
  prevent unbounded expansion.
- **Evaluation provenance and honest accounting.** Dataset fingerprints, undefined
  metrics as `null`, mutually exclusive no-prediction categories, and "same
  examples or refuse to compare" checks all exist to stop a report from looking
  better than the run it describes.
- **Successful empty ≠ failure.** `empty` and `error` are separate statuses
  end-to-end, because "no complaint records" and "graph unavailable" mean very
  different things for a risk decision.
- **Transparency over polish.** The UI shows raw contexts and judge rules rather
  than a single confidence number, because the evidence is the product.

---

## Future work

- A larger, genuinely untouched benchmark with multiple held-out folds, so
  accuracy differences are not single-case noise.
- More representative training demonstrations, including gold rationales, so
  labeled demos can supplement bootstrapped traces.
- Stronger structured-output handling (schema-constrained decoding or repair) to
  reduce judge rejections.
- Evidence-to-verdict attribution: per-finding citations tied to document ids,
  SQL metrics, and graph edges, rather than source-tag presence.
- Rate-limit-aware execution: bounded retries, backoff, and resumable evaluation
  runs.
- Realistic Neo4j outage and latency testing inside the evaluation path.
- A v2-native dashboard path, so the compiled v2 student is evaluated and displayed
  over v2-shaped contexts rather than v1 contexts.
- Production concerns if the project ever moves beyond a portfolio: authentication,
  authorization, audit retention, deployment, and monitoring.

---

## Documentation and license

- [`docs/schema.md`](docs/schema.md) — data contracts, store schemas, retrieval
  artifacts, graph traversal, orchestration contract, decision and judge contracts.
- [`docs/ASSIGNMENT_TRACEABILITY.md`](docs/ASSIGNMENT_TRACEABILITY.md) — module-by-
  module requirement traceability, provisional decisions, and reported
  limitations.

No license file is present in this repository, so no license is specified. Do not
assume permission to reuse the code until one is added.
