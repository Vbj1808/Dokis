# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.6.0] - 2026-12-31

### Added

- **Explainable claim rejections** - every rejected claim now carries
  `rejections`, a list of structured `Rejection` objects with a machine-readable
  `RejectionCode`, exact written `claim_values`/`source_values`, and a plain
  one-sentence message. BM25 reports `low_coverage`, `number_missing`,
  `name_missing`, `amount_conflict`, and `negation_mismatch` as applicable;
  `no_evidence` and `no_overlap` cover audits with no usable evidence or no
  lexical match. The semantic matcher reports `low_similarity`.
- **Closest-source context** - claims now include `closest_sentence` and
  `closest_source_url` when a best source is available. On a rejected claim,
  `closest_source_url` is diagnostic context only, not a citation; `source_url`
  remains `None`.
- **CLI rejection details** - the trust report prints each rejection message
  under its claim and shows the closest sentence shortened to the report width.

### Changed

- **No matching-decision changes** - this release only explains existing
  decisions. Claim `supported`, `confidence`, `source_chunk`, and `source_url`
  behavior is unchanged from 0.5.1.

## [0.5.1] - 2026-12-31

### Fixed

- **Wrong amounts passing BM25 checks** - a price, percentage or duration is
  now rejected when the closest source sentence gives a different one. For
  example, "The Pro plan costs $5" no longer passes because another sentence
  mentions $5.
- **Spelled-out numbers** - "two" to "twelve" are now checked like digits.

### Added

- `benchmarks/run_ragtruth.py` and measured RAGTruth results in the README.

## [0.5.0] - 2026-12-30

> **Upgrade note:** BM25 confidence values and pass/fail results can differ
> from 0.4.0. Recheck your `claim_threshold` and `min_citation_rate` before
> upgrading production enforcement settings.

### Added

- **Skipped-sentence audit trail** - `ProvenanceResult.skipped_sentences`
  records response sentences excluded before matching. Each entry contains the
  sentence and a machine-readable reason, is included in JSON serialization,
  and is counted in the CLI trust report. `SkippedSentence` is exported from
  `dokis`.
- **BM25 contradiction regression coverage** - tests now cover ordered cache
  reuse, duplicate chunks, threshold-sensitive partial coverage, missing
  numbers/names, negation disagreement, and the known antonym limitation.

### Fixed

- **BM25 index cache correctness** - indexes are keyed by the ordered chunk
  text tuple rather than a `frozenset`, so reordered chunks cannot receive the
  wrong `source_url` and duplicate chunks do not corrupt positional mapping.
- **Dead BM25 threshold** - BM25 is now used only to rank chunks. Confidence
  is the IDF-weighted share of unique stemmed, non-stopword claim terms found
  in the top-ranked chunk instead of a per-query normalised score whose best
  value was always `1.0`. The optional `_MIN_BM25_RAW_SCORE` override
  mechanism remains.
- **Corpus-dependent BM25 raw floor** - the default
  `DOKIS_MIN_BM25_RAW_SCORE` is now `0.0` because raw BM25 magnitudes depend
  on corpus size and term rarity. Exact matches in one-chunk or topically
  uniform corpora therefore reach coverage evaluation. Non-positive raw
  scores are still unsupported with confidence `0.0`, and the environment
  variable remains available as an optional stricter override.
- **Shallow BM25 contradictions** - a BM25 claim is unsupported when a number
  or capitalised name in the claim is missing from every supplied chunk, or
  when only one of the claim and its sufficiently overlapping closest chunk
  sentence is negated.
- **Claimify extraction dropping unknown verbs** - sentences are no longer
  discarded merely because their verb is absent from the splitter's verb list.
  Claims such as "Aspirin kills patients." and "Bleach cures cancer." now
  reach provenance matching instead of escaping the audit.
- **Benchmark-specific extraction rules** - removed hardcoded benchmark-string
  checks and broad benchmark-tuned summary/advice filters. Failed compound
  splits continue to fall back to the original sentence.
- **Overbroad non-claim filters** - greetings now require a word boundary (so
  "His ..." is not "hi"), factual introductory-infinitive sentences are not
  treated as fragments, subjective adjectives inside factual action sentences
  do not make them pure opinion, detailed directives with factual content are
  kept, and factual existential statements are kept.
- **Colon-ending claims escaping audit** - not every line ending in `:` is a
  heading anymore. Clear labels, meta lead-ins, and grammatically incomplete
  list lead-ins are still skipped, and recognised lead-ins continue to combine
  with their bullets. Complete clauses before a colon are now audited as
  claims with the colon normalised to a full stop, so text such as
  "Bleach cures cancer in these cases:" cannot escape provenance checking.

### Changed

- **BM25 confidence values change.** They are now claim-term coverage values
  in `[0.0, 1.0]`; the best chunk is no longer automatically `1.0`.
  Consequently `claim_threshold` is meaningful for BM25, and paraphrased or
  partly overlapping claims that previously passed may now fail at high
  thresholds. The recommended BM25 range is `0.2–0.5`.
- **Claimify keeps more uncertain declarative text.** Clear non-claims are
  still skipped, but ambiguous or unfamiliar factual-looking sentences are
  retained for auditing. Responses consisting only of filler still produce
  zero claims, so `no_claims_policy` behavior is unchanged.
- **Refreshed claimify selection benchmark results** - on 6,490 rows of the
  public `microsoft/claimify-dataset` selection labels, `claimify` now reports
  0.650 precision, 0.989 recall, and 0.785 F1 (previously 0.742 precision,
  0.881 recall, and 0.805 F1). `regex` and `nltk` remain at 0.776 F1.
- **BM25 contradiction check** - names and numbers in a claim are now looked up
  across all supplied chunks instead of only the top-ranked one, and a negation
  difference counts only when the closest sentence covers most of the claim.
- **Default `claim_threshold`** - lowered from `0.35` to `0.20`, chosen on the
  RAGTruth train split (QA and summarization) to reduce false alarms.

## [0.4.0] - 2026-11-29

### Added

- **Explicit verification outcomes** - `ProvenanceResult.verification_status`
  (`VerificationStatus`: `verified`, `failed`, `indeterminate`,
  `not_applicable`) and `ProvenanceResult.verification_reasons`
  (`VerificationReason`: `empty_response`, `no_claims_extracted`,
  `no_evidence`, `insufficient_support`, `stale_evidence`). Both enums are
  exported from `dokis`.
- **`Config.no_claims_policy`** - `"indeterminate"` (default) or
  `"not_applicable"` for non-empty responses with no extracted claims.

### Fixed

- **Fail-open audit with no evidence** - `ClaimMatcher.match()` dropped every
  claim when no chunks were supplied, so the scorer saw an empty list and
  reported 100% compliance. Claims are now preserved as unsupported and the
  audit is `indeterminate` / `no_evidence`. Applies when no chunks are passed,
  when every chunk is blocked by the allowlist, and when all chunks are blank.
- **Fail-open audit with no claims** - `ComplianceScorer.score([])` returned
  `(1.0, True)`. It now returns `(0.0, False)`; empty responses and responses
  with no extracted claims are `indeterminate` and fail trust.
- **Trust report** - the CLI no longer prints `[PASS] no claims were
  extracted`; it shows the verification status, reasons, and
  `Support compliance: n/a` when nothing was evaluated.
- **Type-checking with newer NumPy stubs** - `ClaimMatcher` uses
  `np.max` / `np.argmax` so `mypy --strict` passes on Python 3.12.

### Changed (behavior)

- Audits that previously passed vacuously now fail: `passed`,
  `trust_passed` are `False`, `enforcement_verdict` is `audit_failed` /
  `guardrail_failed`, `enforce` mode raises `ComplianceViolation`, and the CLI
  exits `1`. `passed` is `False` for indeterminate outcomes even when
  `min_citation_rate=0.0`. **Migration:** if your pipeline legitimately
  produces non-factual responses, set `no_claims_policy="not_applicable"`;
  branch on `verification_status` instead of `compliance_rate` when no claims
  were evaluated.
- `ComplianceViolation` messages include the verification status and reasons.

## [0.3.0] - 2026-04-27

### Added

- **Deterministic `extractor="claimify"`** - Claimify-inspired claim
  extraction for the default local extraction path.
- **Internal detailed extraction records** - `ClaimExtractor.extract_detailed()`
  returns per-claim text, source sentence, extraction method, and flags while
  `extract()` remains backwards-compatible as `list[str]`.
- **Deterministic factual-claim selection** - drops clear opinion, directive,
  and meta/filler sentences before provenance matching.
- **Claimify ambiguity flags** - detailed claimify records mark unresolved
  pronoun-led factual claims with `ambiguous_reference`.
- **Conservative compound-claim decomposition** - splits simple shared-subject
  verb lists into smaller claim units when the split is unambiguous.
- **Safer decomposition and list handling** - claimify now handles shared
  subject predicate lists, conservative support/include object lists,
  independently valid semicolon clauses, and simple lead-in bullet/numbered
  lists.
- **Order-preserving claimify deduplication** - duplicate claims are removed
  after quality gates while preserving the first extracted spelling/casing.
- **Claim extraction benchmark harness** - `python
  benchmarks/run_claim_extraction.py` compares current extractors against the
  public `microsoft/claimify-dataset` factual-claim selection labels.
- **No LLM/API/model dependency** - the `claimify` extractor is local,
  rule-based, and adds no mandatory runtime dependencies.

### Changed

- **Default extractor changed to `claimify`** - zero-config audits now use the
  deterministic Claimify-inspired extractor by default while preserving
  `extractor="regex"` for the legacy sentence splitter. Users who want the
  previous sentence-splitting behavior can set `Config(extractor="regex")`.
- **Hardened claimify selection** - the default extractor now requires
  non-trivial predicates, preserves useful product/configuration claims, and
  drops more generic advice, meta text, opinion, and vague pronoun claims.
- **Benchmark-guided claimify tuning** - selection rules now recover more
  short, passive, modal, copula, and pronoun-led factual claims while filtering
  more assistant filler, broad setup text, and list headers.
- **Claimify default-readiness hardening** - improved
  definitional/classification claim retention, short bullet fact handling, and
  filler/header/citation-fragment filtering before the default flip, without
  adding runtime dependencies.
- **Refreshed claimify selection benchmark results** - the development
  benchmark summary now reports `claimify` at 0.742 precision, 0.881 recall,
  and 0.805 F1 on the public factual-claim selection labels.

## [0.2.0]

### Added

- **Temporal trust / freshness policy** - Dokis can now distinguish between
  grounded claims that are fresh, grounded claims that are stale, and claims
  that are unsupported. `Config` adds:
  - `max_source_age_days`
  - `stale_source_action = "warn" | "fail"`
  - `source_date_metadata_key` for explicit metadata-key selection

- **Local source-age derivation** - supporting source age is now derived from
  `Chunk.metadata` only. Dokis recognises common local patterns such as
  `published_at`, `date`, and `year`, with year-only values treated
  conservatively as January 1 of that year.

- **Freshness-aware trust result** - `Claim`, `ClaimVerdict`, and
  `ProvenanceResult` now surface:
  - claim freshness status and parsed source age
  - `trust_status` values like `supported_fresh` and `supported_stale`
  - `source_freshness_details`
  - `freshness_passed` and `trust_passed`
  - freshness-related policy issues and booleans

- **Terrifying stale-support demo** - `sample_stale_audit.json` demonstrates
  the new product message directly: an answer can be fully grounded and still
  fail trust because its evidence is too old.

### Changed

- **Enforcement now evaluates trust, not only support** - `passed` remains the
  backwards-compatible support/compliance field, but `enforcement_verdict`,
  CLI exit codes, and `ComplianceViolation` now key off `trust_passed`.

- **CLI trust report now exposes freshness explicitly** - the terminal report
  now shows freshness policy settings, stale and unknown-age sources, fresh vs
  stale claim badges, and a final trust section alongside support compliance.

- **Docs and sample config updated** - `README.md`, `provenance.toml`, and the
  new `AGENTS_NEW.md` now document freshness policy, result semantics, and the
  stale-support demo path.

## [0.1.2]

### Added

- **CLI trust report** - `dokis audit sample_audit.json` now renders a
  screenshot-friendly terminal report that highlights:
  - allowed vs blocked sources
  - human-readable blocked-source reasons
  - supported vs unsupported claim verdicts
  - `policy_issues`
  - `enforcement_mode` and `enforcement_verdict`
  - final compliance status

- **Structured trust result** - Dokis now returns a richer per-response
  provenance report aimed at runtime trust enforcement, not only a compliance
  score. `ProvenanceResult` now includes:
  - `blocked_source_details` with structured `BlockedSource` entries
  - `claim_verdicts` with compact per-claim reporting
  - `policy_issues` summarising whether blocked sources and/or unsupported
    claims were present
  - `has_blocked_sources` and `has_unsupported_claims`
  - `enforcement_mode`, `enforcement_verdict`, and `raised_on_violation`

- **Explicit enforcement modes** - `Config` now supports
  `enforcement_mode="audit" | "guardrail" | "enforce"`.
  - `audit` always returns a result
  - `guardrail` returns a result and marks trust failure in the result
  - `enforce` fails closed by raising `ComplianceViolation`

- **Structured blocked-source classification** - `DomainEnforcer.inspect()`
  returns `BlockedSource` records with a `reason` field:
  - `domain_not_allowlisted`
  - `malformed_source_url`
  - `missing_source_url`

- **Top-level exports for new report models** - `dokis.BlockedSource` and
  `dokis.ClaimVerdict` are now part of the public package surface.


### Changed

- **Legacy fail-closed config remains supported** - `fail_on_violation` is now
  treated as a backwards-compatible alias for `enforcement_mode="enforce"`.
  If both are provided, `enforcement_mode` wins.

- **Async wrappers are documented honestly** - `aaudit()` and `afilter()`
  remain awaitable wrappers around the synchronous pipeline. They are
  convenient for async call sites, but they do not offload matching work from
  the event loop.

- **ComplianceViolation messaging** now includes both the final
  `enforcement_verdict` and the compact `policy_issues` summary.

- **README and example config** now reflect the modern `enforcement_mode`
  interface and the richer result object.

### Fixed

- **BM25 progress noise suppressed** - BM25 tokenization, indexing, and
  retrieval now pass `show_progress=False` so runtime audits and tests stay
  quiet by default.

## [0.1.0] - 2026-03-25

### Added

- **`ProvenanceMiddleware`** - orchestrator class that composes all core modules.
  Owns one instance of each core component, created eagerly at `__init__` time.
  Provides `audit()` (sync) and `aaudit()` (async, runs in a thread-pool executor)
  with identical semantics. Raises `ComplianceViolation` when
  `fail_on_violation=True` and the compliance rate falls below threshold.

- **`DomainEnforcer`** (`core/enforcer.py`) - pre-retrieval allowlist filter.
  Parses `source_url` with `urllib.parse.urlparse`, strips leading `www.` and
  matches against `Config.allowed_domains`. Empty allowlist passes all chunks.
  Logs `WARNING` on malformed URLs rather than raising. Returns filtered chunks
  and a list of blocked URLs.

- **`ClaimExtractor`** (`core/extractor.py`) - sentence-level claim splitter
  with three strategies:
  - `"regex"` (default) - fast regex splitter with no network access and no
    extra dependencies. Filters sentences shorter than 8 words.
  - `"nltk"` - higher-accuracy tokenisation via `nltk.sent_tokenize`. Downloads
    `punkt_tab` once on first construction, then fully local. Requires
    `pip install dokis[nltk]`.
  - `"llm"` - delegates to a user-supplied `config.llm_fn` callable. No LLM
    client is bundled inside Dokis.
  Accepts `str | None`; `None` is treated as an empty string and returns `[]`.

- **`ClaimMatcher`** (`core/matcher.py`) - maps each extracted claim to its best
  supporting chunk with two strategies:
  - `"bm25"` (default) - lexical scoring via `bm25s`. Zero model download, zero
    cold start. Scores are normalised to `[0.0, 1.0]` only when the raw max
    score for a query clears a configurable floor (`DOKIS_MIN_BM25_RAW_SCORE`,
    default 0.5); below the floor the claim is marked unsupported with
    `confidence=0.0` so that stopword-only overlap is never treated as
    provenance evidence.
  - `"semantic"` - dense cosine similarity via `SentenceTransformer`. Loads the
    model once at construction, batch-encodes all claims and chunks and computes
    the full similarity matrix. Requires `pip install dokis[semantic]`.
  Guards: raises `ValueError` when `len(chunks) > _MAX_CHUNKS` or
  `len(claims) > _MAX_CLAIMS` (overridable via env vars). Empty claims or empty
  chunks return `[]` immediately.

- **`ComplianceScorer`** (`core/scorer.py`) - computes `compliance_rate` as
  `supported_claims / total_claims` and determines `passed` against
  `Config.min_citation_rate`. Returns `(1.0, True)` with a `WARNING` when the
  claim list is empty.

- **`Config`** (`config.py`) - Pydantic v2 `BaseModel` with alternate
  constructors `Config.from_yaml()` (accepts TOML files) and `Config.from_dict()`,
  both routing through `model_validate`. Fields: `allowed_domains`,
  `min_citation_rate`, `claim_threshold`, `extractor`, `matcher`, `model`,
  `fail_on_violation`, `domain`, `llm_fn` (excluded from serialisation).
  Range validators enforce `0.0 ≤ min_citation_rate, claim_threshold ≤ 1.0`.
  `allowed_domains` strips leading `www.` on ingestion via a `model_validator`.

- **`ProvenanceResult`** (`models.py`) - Pydantic v2 model returned by every
  audit. Stores `response`, `claims`, `compliance_rate`, `passed`,
  `blocked_sources`, `domain` and `min_citation_rate`. Exposes two computed
  properties:
  - `violations` - claims where `supported=False`.
  - `provenance_map` - `{claim_text: source_url}` for all supported claims.

- **`Claim`** (`models.py`) - represents one extracted sentence with `text`,
  `supported`, `confidence` (always populated, even when unsupported),
  `source_chunk` and `source_url`.

- **`Chunk`** (`models.py`) - input unit with `content`, `source_url` and a
  free-form `metadata` dict.

- **`ComplianceViolation`** - exception raised when `fail_on_violation=True` and
  the audit fails. Always carries the full `ProvenanceResult` so callers can
  inspect what failed.

- **`DomainViolation`** - exception exposed for users who want to handle blocked
  domains as errors in their own pipeline code. Never raised automatically by
  Dokis internals.

- **LangChain adapter** (`adapters/langchain.py`) - `ProvenanceRetriever` wraps
  any `BaseRetriever`, overrides `_get_relevant_documents` and passes results
  through `DomainEnforcer` before returning. Converts `Document` ↔ `Chunk`
  transparently. Configurable via `url_metadata_key` (default `"source"`).
  Import-guarded: missing `langchain-core` raises a clear `ImportError` with
  install instructions. Requires `pip install dokis[langchain]`.

- **LlamaIndex adapter** (`adapters/llamaindex.py`) - `ProvenanceQueryEngine`
  wraps any `BaseQueryEngine`, post-processes the response through `audit()`
  and attaches the `ProvenanceResult` to `response.metadata["provenance"]`.
  Import-guarded identically to the LangChain adapter. Requires
  `pip install dokis[llamaindex]`.

- **Module-level API** (`dokis/__init__.py`) - three convenience functions for
  users who do not need a long-lived middleware instance:
  - `dokis.configure(config)` - sets a module-level default `Config`.
  - `dokis.filter(chunks, config=None)` - returns `list[Chunk]`.
  - `dokis.audit(query, chunks, response, config=None)` - returns
    `ProvenanceResult`.
  Backed by a thread-safe `ProvenanceMiddleware` cache keyed on
  `(id(config), config.model_dump_json())` so identical configs reuse the same
  model-loaded instance across calls.

- **86 tests** across seven modules (`test_enforcer.py` ×8, `test_extractor.py`
  ×9, `test_matcher.py` ×16, `test_scorer.py` ×6, `test_middleware.py` ×14,
  `test_adapters.py` ×8, `test_init.py` ×7, `test_config.py` ×2)
  plus shared fixtures in `conftest.py`.

### Changed

- **Dependencies slimmed to ~42 MB core install.** `pydantic`, `numpy`, and
  `bm25s` are the only mandatory runtime dependencies. `sentence-transformers`
  moved to the `[semantic]` optional extra. `nltk` moved to the `[nltk]` optional
  extra. `scikit-learn` removed entirely (cosine similarity is now implemented
  with pure NumPy). `pyyaml` removed; TOML is now the config file format, parsed
  with stdlib `tomllib` (Python 3.11+) or the `tomli` backport (Python 3.10,
  included automatically in `[dev]`).

### Fixed

- **BM25 raw-score floor** - claims where the best raw BM25 score is below
  `_MIN_BM25_RAW_SCORE` (default 0.5) are now marked unsupported with
  `confidence=0.0` instead of receiving an artificially normalised positive
  score from stopword-only overlap.

- **Cache stale-ID bug** - the module-level middleware cache is now keyed on
  `(id(config), config.model_dump_json())`. Keying on `id()` alone was unsafe
  because Python reuses memory addresses after garbage collection, which could
  cause a new `Config` object to hit a stale cache entry from a deleted one.

- **`extract()` accepts `None`** - `ClaimExtractor.extract()` now accepts
  `str | None`; passing `None` returns `[]` instead of raising `TypeError`.

- **`asyncio.get_event_loop()` deprecation** - `aaudit()` now uses
  `asyncio.get_running_loop()` and `loop.run_in_executor()`, eliminating the
  deprecation warning raised in Python 3.10+ by the former `asyncio.run()`
  pattern inside an already-running event loop.

- **BM25 index cached per chunk set** - the BM25 corpus index is rebuilt only
  when the chunk set changes, not on every `match()` call.

- **Regex splitter hardened** - the sentence-boundary regex no longer splits on
  decimal points (e.g. `0.72`) or common abbreviations (e.g. `Dr.`, `Fig.`).

- **`claim_threshold` warning for BM25** - `ClaimMatcher` now emits a `WARNING`
  at construction when `matcher="bm25"` and `claim_threshold > 0.5`, because
  BM25 scores are relative per-query (the best chunk always scores 1.0) and a
  threshold above 0.5 will produce false violations in practice.

- **`model` field warning for BM25** - `ClaimMatcher` emits a `WARNING` when
  `matcher="bm25"` and a non-default `model` is set, since the `model` field
  is only used by the semantic path.

- **Thread-safe `_default_config`** - all reads and writes to the module-level
  `_default_config` variable in `dokis/__init__.py` are now protected by a
  `threading.Lock`, preventing a race condition when `configure()` is called
  concurrently with `audit()` or `filter()`.

- **`monkeypatch` migration in tests** - test fixtures that previously patched
  internals with `unittest.mock` have been migrated to `pytest`'s `monkeypatch`
  fixture for consistency with the rest of the test suite.

[0.6.0]: https://github.com/Vbj1808/dokis/releases/tag/v0.6.0
[0.5.1]: https://github.com/Vbj1808/dokis/releases/tag/v0.5.1
[0.5.0]: https://github.com/Vbj1808/dokis/releases/tag/v0.5.0
[0.4.0]: https://github.com/Vbj1808/dokis/releases/tag/v0.4.0
[0.3.0]: https://github.com/Vbj1808/dokis/releases/tag/v0.3.0
[0.2.0]: https://github.com/Vbj1808/dokis/releases/tag/v0.2.0
[0.1.2]: https://github.com/Vbj1808/dokis/releases/tag/v0.1.2
[0.1.1]: https://github.com/Vbj1808/dokis/releases/tag/v0.1.1
[0.1.0]: https://github.com/Vbj1808/dokis/releases/tag/v0.1.0
