# Reviewer publication evidence and bounded retrieval agent

Deterministic ingestion and offline lexical ranking plus an optional LangGraph
prototype editor gate (`graph.py`). Package A adds an optional bounded evidence
loop; its code is implemented, with an offline audit recorded in AGENTS/PLAN.
Real-model quality is not evaluated. The user normally runs new tests themselves:
see [verification guide](../../../TESTING-REVIEWER.md). Baseline mode/CLI has no
LLM calls. No real model, embeddings, COI decisions or OJS writes were activated.
Ingestion uses stdlib urllib/SQLite
plus existing Pydantic; the baseline adds no dependencies or network calls.
Public author-cluster linkage is evidence, not identity confirmation. Every valid
link remains `needs_review`; malformed work ID, missing title or absent requested
author yields `excluded`. Registry public status is retained, never promoted.
Historical SK affiliation and notes remain unchanged. Cluster-contamination
notes generate a warning for every observation from that cluster; manual work-level
review is still required (the notes do not supply a machine-readable exclusion list).

## Scope and canonical references

Method lineage/adaptations and evaluation reasoning live in the
[module-method reference](../../../document/ACUAN-METODE-MODUL.md); technical
architecture in the [architecture](../../../document/arsitektur/README.md),
future stages in [PLAN](../../../PLAN.md), recorded verification in
[AGENTS](../../../AGENTS.md), and commands in the
[test guide](../../../TESTING-REVIEWER.md). These internal docs may be local/ignored.

The baseline is deterministic and independent of Desk Check. Optional agent mode
adds evidence only for returned top-k positive matched candidates; scores, order,
IDF corpus and selectable reviewers stay unchanged. Additional eligible works of
those candidates may be read; no candidate promotion or reranking. Queries derived
from manuscripts stay local. Only effective confirmed/non-stale/non-excluded
ownership supports evidence; an LLM cannot confirm ownership, clear COI or assign.

Real-model activation is postponed and the exported Studio graph stays baseline.
Offline audits do not establish real-model quality. Use separate threads per work
item and resume the same interrupt. Evidence identity/fingerprints are internal,
not a new public submission envelope. Valid quotations still need human assessment
of the expertise claim they support.

### Builder and evidence contracts

`build_graph` preserves its existing arguments and adds trusted configuration:

| Argument | Default | Meaning |
|---|---|---|
| `evidence_mode` | `"off"` | Opt-in `"agent"` adds reset/snapshot/async inspection before HITL |
| `decision_runnable` | `None` | Explicit `DecisionClient`; missing client yields `model_not_configured`/`needs_review`, never remote fallback |
| `evidence_limits` | `EvidenceLimits()` | Strict finite budgets; manuscript fields cannot override them |

Use `ainvoke`/`astream` for evidence mode. The module-level `graph` and
`langgraph.json` remain baseline; no new Studio graph is registered in package A.
`DecisionClient.simulated(runnable)` labels an explicit offline async simulation.
The optional `provider="ollama"` constructor guard accepts only credential-free
loopback URLs. Caller-supplied runnable/provider declarations are trusted code
configuration, not a sandbox; a real adapter must bind truthful local settings
and transport timeouts in stage 2A. No factory/model process is started by import.

One read-only SQLite snapshot feeds both `generate_report_from_snapshot` and
`build_evidence_snapshot`. Baseline IDF still uses the original selected corpus;
agent access is restricted afterwards to returned positive candidates. Tools have
no SQL, file, URL, ingestion or ownership-write capability.

State adds JSON-native `evidence_run_id`, `evidence_snapshot`, `evidence_report`.
HITL/final attaches `evidence_report` only for a matching new agent run. Existing
decision payloads and legacy pending HITL without evidence remain supported by
design; recorded offline results are scoped in AGENTS. Quotes use Python character
offsets `[start,end)` within title/abstract spans, observed read IDs and source
fingerprints. DOI/URLs/provenance come from stored sources, never the LLM.

Defaults: 4 tool calls/6 model calls per candidate; 12 tool calls/18 model calls
per run; 300 active seconds, 60-second model-call timeout; 5 search hits, 300 query
characters and 6,000 combined title/abstract characters per read. One invalid
action/citation repair is allowed. Finish can consume remaining model budget
after tool budget is exhausted; extra tools are blocked. Async clients must
cooperate with cancellation. Title-only and truncated sources are explicit.

The complete loop runs inside one async graph node: checkpointing is at the node
boundary, not each action. A process restart can repeat read/model requests;
resuming a completed HITL should not rerun the loop. Use full submission inputs
and separate threads per work item; an empty payload on a reused thread can still
reuse stored input. Frozen sources describe that run, not live revalidation of a
database changed while HITL is waiting. Start a new run after source changes.

## Run from repository root (Python 3.11, frozen environment)

```bash
uv run --frozen python -m agent.reviewer_matching.ingest \
  --registry document/reviewer-matching/reviewer-identity-registry.md \
  --database document/reviewer-matching/data/publications.sqlite3 \
  --reviewer 24 --reviewer 25 --reviewer 27 --max-pages 1
```

`--reviewer` selects **No. SK**, not table position. Repeat to select several;
duplicate selections fetch once. The entire exact ten-column registry is parsed
and checked for unique SK numbers before any requests. Unknown SK, malformed
source ID or malformed table aborts. Missing OpenAlex skips that reviewer.
Omit `--max-pages` for complete cursor traversal; the example is intentionally
limited and may return exit code **2**, JSON status `partial_max_pages`.
Exit **0** means complete fetched batches (possibly all skipped); exit **1**
means failure. Counts contain no reviewer names/affiliations or request queries.
API metadata count mismatches, changing totals and repeated/empty nonterminal
cursors fail closed. No live requests occur in the test suite.

Optional `OPENALEX_API_KEY` is read only from the process environment. This module
never imports project settings, reads `.env`, or writes credentials. No key or
request-query URL is persisted or emitted. Endpoint provenance is the bare
`https://api.openalex.org/works`; the author-filter entity is stored separately.
Defaults: 100 works/page, 30-second timeout, 2 retries with 1/2-second backoff for
429, 5xx and network errors. Permanent HTTP errors do not retry.

## Storage and validation

- `reviewers`: SK identity evidence and full original registry fields as JSON.
- `publications`: canonical normalized metadata, abstract and authorships.
- `publication_aliases`: distinct OpenAlex work IDs mapped to canonical records.
- `reviewer_publications`: many-to-many linkage, requested author ID, warnings,
  `needs_review`/`excluded` status; exclusion is sticky and requires human review.
- `imports`: UTC fetch timestamp, bare source endpoint, filter entity, API count,
  fetched count, pages, complete/truncated flags and validation statistics.
- `observations`: every raw JSON record (including malformed records), normalized
  snapshot, original DOI/work evidence, warnings and per-observation status.

Deduplicate exact work IDs or cautiously normalized DOI (known doi.org prefix,
case folding, no decoding or repair; reject query/fragment/whitespace). Raw DOI
forms and different work IDs remain in observations. Normalization does not prove
that bibliographic clusters are clean. A DOI collision is one canonical record
but every raw observation is retained. Same canonical work across reviewers has
separate links. Canonical representative metadata refreshes on re-import of its
representative work ID; alias-specific metadata stays in observations.
Repeated import does not multiply canonical publications or reviewer links;
**import history and raw observations intentionally append** for provenance.
Missing/null or malformed abstracts remain `NULL`, with `title_only` and warning:
only dense, unique, nonnegative integer inverted-index positions reconstruct text.
No abstract is ever generated. `skipped` counts records without a usable work ID
and is a subset of `excluded`; even these records remain in observations.
`duplicates` counts repeated canonical records within each batch, `linked` counts
unique canonical records linked in that batch (including excluded evidence).
CLI `publications`/`reviewer_publications` counts are database totals after import.

All selected reviewers fetch successfully **before any database import**. Fetch
failure leaves no new database writes. Each reviewer import is one parameterized
SQLite transaction with rollback and connection cleanup. On storage failure,
previous reviewer transactions may remain; output is `failed`, never complete.
The database is local under ignored `document/reviewer-matching/data/` by default.
Treat registry and raw evidence as local data, not public CLI logs.

## Readable publication reports (offline, read-only)

```bash
uv run --frozen python -m agent.reviewer_matching.reporting \
  --database document/reviewer-matching/data/publications.sqlite3 \
  --reviewer 24 --reviewer 25 --reviewer 27 \
  --output document/reviewer-matching/reports/publication-review.html
```

Always writes self-contained HTML **and a CSV sibling**. Omit `--reviewer` to
include all reviewers currently stored in the database; repeat to select No. SK.
Duplicate selections are deduplicated; unknown numbers fail before report writes.
There is no row cap: each selected reviewer–canonical-publication link is a row,
including shared works separately. JSON stdout reports total/selected/skipped
link counts and per-reviewer status, missing-abstract and stale-decision counts.
Rows include historical registry affiliation/notes and requested author mapping,
canonical ID/aliases, DOI/work URL, title/year, full abstract, readable current
author/affiliation evidence, automatic/effective status, warnings and latest human
audit fields. Abstracts and author evidence expand with native HTML details.

HTML escapes every external text and attribute; links permit only structurally
valid HTTP(S) URLs. No scripts, network resources or remote requests are used.
CSV prefixes formula-like text with an apostrophe, including formulas preceded
by whitespace/control characters. Treat both reports as local evidence, not public
identity claims. Only existing compatible databases open via SQLite `mode=ro`;
reporting neither creates a missing database nor creates/migrates manual tables.
Schema validation checks known table definitions (including CHECK/PK constraints),
foreign keys and unique indexes, including their columns and partial predicates.
Column-identical lookalikes missing constraints fail before report/decision writes;
unknown definitions are rejected, not automatically repaired.

Existing report targets require `--overwrite`. Output must end in `.html`; the
CSV sibling is protected as well. Database paths/hardlinks, symlinks and other
source-file extensions are rejected even with overwrite. Writes stage temporary
siblings and atomically replace each file, cleaning up and restoring previous
files on ordinary write failure. The pair is not a crash-atomic multi-file
transaction: interruption between replacements can leave mixed report versions.
Exit 0 means complete, exit 1 means a sanitized failure, never false success.

## Explicit human publication-ownership adjudication (offline)

**Do not copy this synthetic example against the live database.** Replace values
only after an examiner has actually assessed the evidence for the selected work.
The command records that human decision; it does not visit or verify the evidence.

```bash
uv run --frozen python -m agent.reviewer_matching.adjudication \
  --database SYNTHETIC-publications.sqlite3 \
  --reviewer 9001 --work W9000000001 --status confirmed \
  --examiner "SYNTHETIC examiner" \
  --reason "SYNTHETIC ownership evidence assessed by examiner" \
  --evidence https://example.org/SYNTHETIC-evidence
```

Allowed manual statuses: `confirmed`, `excluded`, `needs_review`. Every event
requires a nonblank reason/examiner and at least one `--evidence` (repeatable).
Evidence must be HTTP(S), with a valid host, no credentials, whitespace/control
characters or backslashes. Literal work IDs accept `W` plus digits or the exact
`https://openalex.org/W...` form; malformed tokens are rejected, not repaired.
Missing databases, unknown reviewers/works, unlinked works and ambiguous alias
identity fail before writing. Confirmation also requires usable title, available
consistent requested/registry author mapping and target authorship; automatic
technical exclusion cannot be confirmed or overridden by this workflow.

`confirmed` means **publication ownership only**, not authoritative reviewer
identity, ranking, reviewer suitability, COI clearance or assignment approval.
No registry or ingestion evidence status is promoted. A shared publication's
other reviewer links remain unaffected. This CLI has no graph/LLM/OpenAlex/OJS
calls and never reads `.env`.

An explicitly requested valid adjudication adds only `manual_decisions` and its
UPDATE/DELETE/REPLACE-blocking triggers. Each transaction appends an immutable event with
reviewer/canonical work, original input ID, status, reason, examiner, evidence
URLs, system-generated UTC timestamp, reviewed snapshot and SHA-256 fingerprint.
This is application-level auditability, not cryptographic tamper-proof storage:
a database administrator can remove triggers or replace the file. Keep backups.
Manual exclusion can be reopened by appending `needs_review`; never delete/edit
events. Readback verifies the inserted event before success JSON is emitted.

Reporting uses the **latest event**, never falls back to an older confirmation.
Its status applies only when the reviewed snapshot still matches and the event
is structurally valid. Snapshot covers title, abstract, year, DOI, canonical ID,
authorship/affiliation metadata, reviewer number/name/source affiliation, requested
OpenAlex author ID and registry identity mapping/evidence fields. JSON object
key order is canonicalized. Fetch times/counts, import/observation history,
accumulated machine warnings and registry checked date do not invalidate it.
Same-metadata re-import keeps the decision even though automatic links reset to
`needs_review`; changed evidence displays `needs_review` plus `stale=True` and
retains the latest audit details. Automatic `excluded` always wins, even over a
matching confirmed event. Automated imports/observations remain unchanged.
Malformed latest evidence URL JSON (non-lists, non-string items or invalid URLs)
is stale, never an ownership confirmation. Reports omit malformed clickable URLs,
show an explicit warning, and preserve escaped raw audit text in HTML/CSV.

The root package loads the graph lazily: standalone ingest/report/adjudication
imports and `--help` do not initialize Desk Check settings or open `.env`.
`from agent import graph` still exports the compiled graph, and Studio continues
using `agent.graph:graph`. Subprocess isolation tests install a `.env`/network
rejecting audit hook before importing `agent`; dotenv is not disabled in those
standalone children.

## Standalone TF-IDF baseline (offline, read-only, prototype)

Run from the repository root:

```bash
uv run --frozen python -m agent.reviewer_matching.baseline \
  --input src/agent/data/samples/reviewer_matching_cv.json \
  --reviewer 24 --reviewer 25 --reviewer 27 \
  --top-k 3 --evidence-k 3 \
  --output document/reviewer-matching/reports/SYNTHETIC-cv-ranking.json
```

The default `--database` is `document/reviewer-matching/data/publications.sqlite3`.
Use `reviewer_matching_nlp.json` or `reviewer_matching_network.json` for the other
short English **synthetic demonstrations, not real manuscripts**. They are not
evaluation ground truth. Reports echo validated query title/abstract/keywords, so
keep outputs local when using real manuscripts. Raw affiliation, full author lists,
registry fields and requested author identity are not emitted.

Input is either a plain JSON object or the exact envelope `{"submission": {...}}`.
`title` is a required nonblank string. `abstract` is optional, defaults to `""`,
and must be a string when provided (not null). `keywords` is optional, defaults
to `[]`, and must be a list of nonblank strings. `submission_id` is optional;
when provided it must be a nonblank string. Other plain submission fields are
ignored, not echoed. An envelope with sibling keys is rejected as ambiguous.
The manuscript text is lexical data, never executable instructions or an LLM prompt.

Omit `--reviewer` to select all database reviewers; repeated No. SK selections
deduplicate, and unknown numbers fail. `top_k` and `evidence_k` must be positive
integers (the Python API rejects booleans). IDF scope is **only the selected
reviewers' unique canonical, effective confirmed, non-stale publications**.
Pending, excluded and stale links never enter the corpus or ranking. Read-only
SQLite `mode=ro` plus an explicit `BEGIN` supplies a consistent snapshot without
creating/migrating databases or changing ownership events.

Publication text is title plus the available abstract; missing abstracts stay
title-only. Tokens are Unicode letters/digits after casefold, with a conservative
locally pinned stopwords-iso English/Indonesian filter in `stopwords.py`
(`stopwords_iso_en_id_protected_v1`). Filtering applies to publications and query
before IDF/TF computation, not only to displayed matched terms. Negation, numbers
and technical abbreviations such as AI/TI/IT/CNN are retained. Protected negations and technical abbreviations are removed from the stop lists.
The source lists, pins and exclusions are documented in `../data/stopwords/README.md`;
a broader list is not evidence of improved ranking quality. No translation,
stemming or synonym expansion. This algorithm change is **not yet tested** by the
agent, following the user's instruction. Prior ranking JSON files are historical
pre-filter results and have not been overwritten. Fit smoothed IDF
`ln((1+N)/(1+df))+1` on canonical publications **once per work, not per link**;
the query never changes IDF. Raw term counts times IDF are L2-normalized, and
out-of-corpus query terms are ignored. Cosine scores are finite in `[0,1]`, **not
probabilities or confidence in ownership/suitability**. Cross-language matches
are limited to literal shared tokens. More evidence and recency are not bonus
weights, and corpus/selection changes can change the scores.

A reviewer score is the arithmetic **mean of the top `evidence_k` available
publication cosines, including zero contributors**, not the sum, not the mean
of all works, and not padded with missing documents. Evidence order is descending
cosine then canonical work ID; reviewer ties use ascending No. SK. Each candidate
includes reviewer number/name, contributor counts and title/year/DOI/OpenAlex URL,
abstract status, overlap terms and the effective human ownership examiner/reason/
timestamp/evidence URLs. No-overlap documents are explicit. Eligible reviewers
with score zero have `no_lexical_match`; reviewers without eligible works remain
separate `unranked_reviewers` with null score and `insufficient_evidence`. An empty
eligible corpus does not manufacture a zero-score ranking. Report status is
`matched`, `no_lexical_match` or `insufficient_evidence`.

Reports contain schema version `1.0`, method/parameters, selected No. SK numbers,
validated query fields and counts (pending/excluded/stale counts are selected
link counts; `skipped_links` counts unselected links). CLI records the input
filename, not the database path. Without `--output`, stdout is the complete JSON
report; with it, stdout is concise completion metadata and the complete JSON is
written to the file. Output must end in `.json`; existing targets require explicit
`--overwrite`. Input/database aliases, hardlinked files, symlinks (including
symlink parents) and nonregular targets are rejected even with overwrite. Writes
stage a temporary sibling, flush/fsync and atomically publish; temporary files
are cleaned on failure. New targets use atomic no-clobber hardlink publication;
overwrites use atomic replacement. Filesystems without hardlink support fail
closed. These guards do not defend against a hostile concurrent filesystem owner.
Exit 0 is successful computation/write, **not editorial approval**; exit 1 emits
a sanitized failure JSON; argparse usage errors exit 2.

All results warn that ownership reasons may be provisional, dataset evaluation
is unvalidated and **COI is `not_checked`**. Effective confirmation establishes
only the stored publication-ownership decision, not final identity, suitability,
COI clearance or reviewer assignment. Editor validation remains mandatory;
this is not a validated ranking dataset, semantic matcher, COI engine or OJS
assignment workflow. The standalone package does not read `.env`.

## Checks

```bash
uv run --frozen python -m pytest -q
uv run --frozen ruff check src/agent/reviewer_matching tests/unit_tests/test_reviewer_*.py
uv run --frozen mypy --strict src
uv lock --check
 git diff --check
```

Tests use clearly labeled synthetic fixtures, injected HTTP transports, SQLite
roundtrips and a subprocess invocation. Live small-batch verification is a
separate explicit operation; test success is not a claim of identity or API uptime.
