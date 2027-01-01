<div align="center">

![Dokis banner](https://raw.githubusercontent.com/Vbj1808/dokis/main/assets/banner.svg)


<br/>

[![PyPI](https://img.shields.io/pypi/v/dokis?color=1D9E75&label=PyPI&logo=pypi&logoColor=white)](https://pypi.org/project/dokis/)
[![Python](https://img.shields.io/pypi/pyversions/dokis?v=1&color=3b82f6&logo=python&logoColor=white)](https://pypi.org/project/dokis/)
[![CI](https://img.shields.io/github/actions/workflow/status/Vbj1808/dokis/ci.yml?label=CI&logo=github)](https://github.com/Vbj1808/dokis/actions)
[![License: MIT](https://img.shields.io/badge/license-MIT-22c55e?logo=opensourceinitiative&logoColor=white)](LICENSE)

</div>

---

**[Try the live demo](https://vbj1808.github.io/Dokis/)**: paste an AI answer and its sources, and see which claims have no source. Runs in your browser.

[![Dokis demo: threads link each claim to its source, and an unsupported claim has a cut thread](https://raw.githubusercontent.com/Vbj1808/dokis/main/docs/og.png)](https://vbj1808.github.io/Dokis/)

## The problem

Every RAG pipeline has the same failure mode. The LLM takes five retrieved chunks, ignores three of them, and generates a response that cites facts from nowhere. Your retriever did its job. Your prompt did its job. The output still contains unsourced claims and you have no way to know until a user catches it.

Existing tools don't solve this at runtime:

- **RAGAS** evaluates offline. It can't catch a hallucination before it reaches a user.
- **LLM guardrails** handle safety and policy enforcement well - toxicity, jailbreaks, off-topic content. Their provenance validators strip unsupported sentences but don't return a structured claim→URL map, a compliance rate, or a source allowlist.
- **Prompt engineering** reduces the problem. It doesn't eliminate it.

Dokis sits inline between retrieval and response delivery and returns a runtime trust report for the exact answer your system is about to ship. It acts as a provenance and enforcement boundary in real time.

Now it answers two separate questions:

- is this supported?
- is this support fresh enough to trust?

---

## How it works

Dokis does three trust checks in one deterministic runtime pass:

**1. Pre-retrieval enforcement.** Strip chunks whose source URL is not on your allowlist before they enter the prompt.

**2. Post-generation support auditing.** Extract verifiable factual claims from the response using the default deterministic Claimify-inspired extractor. Rank chunks with BM25 by default, then score confidence as IDF-weighted claim-term coverage of the best chunk, with shallow number/name and negation contradiction checks. Build a `claim → chunk → URL` provenance map. Compute a compliance rate.

**3. Temporal trust evaluation.** If freshness policy is configured, derive source age from chunk metadata and distinguish `supported_fresh`, `supported_stale`, and `unsupported`. Return stale-source details, freshness-aware claim verdicts, policy issues, and a final trust verdict.

No LLM call or API key is required for the default BM25 path. Output is deterministic for identical inputs and config.

<div align="center">

![Dokis architecture](https://raw.githubusercontent.com/Vbj1808/dokis/main/assets/diagram.jpeg)


</div>

---

## See it in action

<div align="center">

![Dokis CLI demo](https://raw.githubusercontent.com/Vbj1808/dokis/main/assets/demo.jpeg)

</div>

---

## Quickstart

### Zero config

```python
import dokis

result = dokis.audit(query, chunks, response)

print(result.compliance_rate)   # 0.91
print(result.passed)            # True
print(result.trust_passed)      # True
print(result.verification_status)  # "verified" | "failed" | "indeterminate" | "not_applicable"
print(result.provenance_map)    # {"Aspirin inhibits...": "https://pubmed.com/1"}
print(result.violations)        # claims with no source
print(result.claim_verdicts)    # supported_fresh / supported_stale / unsupported
print(result.skipped_sentences) # sentences excluded before matching, with reasons
print(result.policy_issues)     # [] | ["blocked_sources"] | ...
print(result.enforcement_mode)  # "guardrail"
print(result.enforcement_verdict)  # "passed"
```

### CLI trust report

```bash
dokis audit sample_audit.json
```

The CLI reads a JSON file containing `query`, `chunks`, and `response`. If a
`provenance.toml` file is present in the current directory or beside the input
file, Dokis loads it automatically so the report reflects your real allowlist,
threshold, matcher, freshness policy, and enforcement mode. Use `--config path/to/file.toml` to
override that discovery. Use `--no-color` for plain output. Exit code is `0`
when the full trust result passes, `1` when it fails policy/trust checks, and `2`
for CLI/input errors. The report includes a count of response sentences skipped
before claim matching.

### With config

```python
import dokis

config = dokis.Config(
    allowed_domains   = ["pubmed.ncbi.nlm.nih.gov", "cochrane.org"],
    min_citation_rate = 0.85,
    claim_threshold   = 0.2,
    enforcement_mode  = "guardrail",
    max_source_age_days = 365,
    stale_source_action = "fail",
)

clean_chunks = dokis.filter(raw_chunks, config)
response     = llm.invoke(build_prompt(query, clean_chunks))
result       = dokis.audit(query, clean_chunks, response, config=config)

if not result.trust_passed:
    raise dokis.ComplianceViolation(result)
```

### LangChain - two lines

```python
from dokis.adapters.langchain import ProvenanceRetriever

retriever = ProvenanceRetriever(
    base_retriever=your_existing_retriever,
    config=dokis.Config(allowed_domains=["pubmed.ncbi.nlm.nih.gov"]),
)
docs = retriever.invoke(query)
```

### LlamaIndex

```python
from dokis.adapters.llamaindex import ProvenanceQueryEngine

engine = ProvenanceQueryEngine(
    base_engine=your_existing_engine,
    chunks=source_chunks,
    config=dokis.Config(min_citation_rate=0.80),
)
response = engine.query("What reduces fever?")
result   = response.metadata["provenance"]
```

### CLI

```bash
dokis audit input.json
dokis audit input.json --config provenance.toml
```

`dokis audit` currently expects a file path. Stdin piping is not supported.

### Reusable middleware (production pattern)

```python
from dokis import ProvenanceMiddleware, Config

mw = ProvenanceMiddleware(Config(
    allowed_domains   = ["pubmed.ncbi.nlm.nih.gov", "cochrane.org"],
    min_citation_rate = 0.85,
    matcher           = "bm25",
    claim_threshold   = 0.2,
    enforcement_mode  = "guardrail",
    max_source_age_days = 365,
    stale_source_action = "fail",
))

result = mw.audit(query, chunks, response)
```

### Async

```python
result = await mw.aaudit(query, chunks, response)
```

---

## Installation

```bash
pip install dokis                  # BM25 default, zero cold start
pip install dokis[semantic]        # adds SentenceTransformer matching
pip install dokis[nltk]            # adds NLTK sentence splitting
pip install dokis[langchain]       # adds LangChain ProvenanceRetriever
pip install dokis[llamaindex]      # adds LlamaIndex ProvenanceQueryEngine
```

---

## Configuration

```python
dokis.Config(
    allowed_domains   = [],
    min_citation_rate = 0.80,
    claim_threshold   = 0.20,
    extractor         = "claimify",     # "claimify" | "regex" | "nltk" | "llm"
    matcher           = "bm25",         # "bm25" | "semantic"
    model             = "all-MiniLM-L6-v2",
    enforcement_mode  = "guardrail",    # "audit" | "guardrail" | "enforce"
    max_source_age_days = None,         # optional freshness policy
    stale_source_action = "warn",       # "warn" | "fail"
    source_date_metadata_key = None,    # optional metadata key override
    no_claims_policy  = "indeterminate",  # "indeterminate" | "not_applicable"
    domain            = None,
)
```

`no_claims_policy` controls non-empty responses from which no claims were
extracted. The default (`"indeterminate"`) fails trust because Dokis cannot
tell non-factual text from an extraction miss. Set `"not_applicable"` only if
your pipeline legitimately produces non-factual responses (greetings,
refusals, clarifying questions) and you accept that an extraction miss will
then pass.

`fail_on_violation` still works as a backwards-compatible alias for
`enforcement_mode="enforce"`, but `enforcement_mode` is the recommended
interface for new configs and examples.

`extractor="claimify"` is the default deterministic extractor. It is
English-oriented and Claimify-inspired. It keeps declarative sentences by
default, skips only clear non-claims (questions, greetings/meta text, heading
labels and incomplete list lead-ins, bare citations/URLs, fragments, pure
opinion, and empty directives), and performs conservative decomposition plus
simple bullet/list handling for RAG-style answers. A complete clause before a
colon is audited as a claim with the colon normalised to a full stop rather
than skipped wholesale. It does not reproduce Claimify, does not
perform citation faithfulness checks or full decontextualization, and does not
add an LLM, API, model, or mandatory dependency. Excluded sentences are
reported in `result.skipped_sentences` with machine-readable reasons. The
legacy splitter remains available with `extractor="regex"` for users who want
the old sentence-boundary behavior.

### Claim extraction benchmark

Dokis now uses `extractor="claimify"` by default. The goal is better
factual-claim selection before provenance matching, without adding an LLM call,
model download, runtime network call, or mandatory dependency.

On the public `microsoft/claimify-dataset` factual-claim selection benchmark:

| Extractor | Precision | Recall | F1 |
|---|---:|---:|---:|
| `regex` | 0.645 | 0.975 | 0.776 |
| `nltk` | 0.645 | 0.976 | 0.776 |
| `claimify` default | **0.650** | 0.989 | **0.785** |

This benchmark measures Selection-stage factual-claim detection only. It does
not measure full Claimify reproduction, element-level coverage, citation
faithfulness, answer correctness, or hallucination prevention.

For development feedback, the claim selection benchmark can be run from the
repo root:

```bash
python benchmarks/run_claim_extraction.py
```

It downloads the public `microsoft/claimify-dataset` CSV at benchmark runtime
and compares extractor selection against the dataset's
`contains_factual_claim` labels. This benchmark is not part of the runtime
package contract and adds no mandatory dependency.

**`claim_threshold` by matcher:**
- `matcher="bm25"`: IDF-weighted share of stemmed, non-stopword claim terms found in the best BM25-ranked chunk. Recommended: `0.2–0.5`. Higher values can reject paraphrased or partly overlapping claims.
- `matcher="semantic"`: cosine similarity. Recommended: `0.65–0.85`.

**BM25 matching checks word overlap, not truth.** It can miss false claims and
can fail correct paraphrased answers. Start with `enforcement_mode="audit"`,
measure results on your own data, and only consider `"enforce"` after those
measurements support it.

**Freshness policy:**
- Set `max_source_age_days` to enable temporal trust checks.
- Dokis derives source dates from `Chunk.metadata`, checking a configured key first and then common keys like `published_at`, `date`, and `year`.
- Year-only metadata is treated conservatively as January 1 of that year.
- `stale_source_action="warn"` surfaces stale support without failing trust.
- `stale_source_action="fail"` makes stale supporting evidence fail the final trust result.

### Terrifying demo

```bash
dokis audit sample_stale_audit.json
```

The stale demo is intentionally unsettling: every claim is grounded, but only in archived guidance that is years too old. Dokis marks the claims as `supported_stale`, shows the stale source ages, keeps `result.passed == True`, and still fails `result.trust_passed` because support alone is not enough.

**Load from TOML:**

```python
# method is named from_yaml for backwards compatibility - pass a .toml file
config = dokis.Config.from_yaml("provenance.toml")
```

---

## The result object

```python
result.compliance_rate   # float
result.passed            # bool - support/compliance only
result.freshness_passed  # bool
result.trust_passed      # bool - final trust outcome
result.verification_status   # VerificationStatus - explicit outcome (see below)
result.verification_reasons  # list[VerificationReason] - machine-readable why
result.violations        # list[Claim] (derived unsupported claims)
result.stale_claims      # list[Claim] (derived supported-but-stale claims)
result.provenance_map    # dict[claim_text, source_url] (derived supported claims)
result.blocked_sources   # list[str] (backwards-compatible)
result.blocked_source_details  # list[BlockedSource]
result.source_freshness_details  # list[SourceFreshness]
result.claim_verdicts    # list[ClaimVerdict]
result.policy_issues     # includes stale_sources / stale_supported_claims
result.has_blocked_sources     # bool
result.has_unsupported_claims  # bool
result.has_stale_sources       # bool
result.has_stale_supported_claims  # bool
result.has_unknown_source_ages     # bool
result.enforcement_mode        # "audit" | "guardrail" | "enforce"
result.enforcement_verdict     # "passed" | "..._failed" | "enforce_raised"
result.raised_on_violation     # bool
result.claims            # list[Claim] (full per-claim audit records)
result.skipped_sentences  # list[SkippedSentence] excluded before matching

claim.text               # str
claim.supported          # bool
claim.confidence         # float - always set, even when False
claim.source_url         # str | None
claim.source_chunk       # Chunk | None
claim.rejections         # list[Rejection] - empty when supported
claim.closest_sentence   # str | None - diagnostic closest source sentence
claim.closest_source_url # str | None - diagnostic only; not a citation when rejected
claim.freshness_status   # "fresh" | "stale" | "unknown" | "not_applicable"
claim.source_date        # date | None
claim.source_age_days    # int | None

rejection.code           # RejectionCode - machine-readable reason
rejection.claim_values   # list[str] - exact values as written in the claim
rejection.source_values  # list[str] - exact values as written in the source
rejection.message        # str - one plain explanation sentence

skipped.sentence         # str
skipped.reason           # machine-readable str (for example "question" or "meta_text")

blocked.url              # str
blocked.domain           # str | None
blocked.reason           # "domain_not_allowlisted" | "malformed_source_url" | "missing_source_url"

verdict.claim_text       # str
verdict.verdict          # "supported" | "unsupported"
verdict.trust_status     # "supported_fresh" | "supported_stale" | ...
verdict.confidence       # float
verdict.supporting_url   # str | None
verdict.note             # str | None

record = result.model_dump_json()  # fully JSON-serialisable trust report
```

### Why was this claim rejected?

Every rejected claim explains all applicable reasons. Values are reported as
written in the original text, not stemmed or normalised. For example, auditing
`"The Pro plan costs $5 per month."` against
`"The Pro plan costs $49 per month. Each extra seat costs $5 per month."`
produces this real trust-report excerpt:

```text
[UNSUPPORTED] The Pro plan costs $5 per month.
  confidence: 1.00
  source: -
  rejection: The claim says $5, but the closest source sentence says $49.
  closest: The Pro plan costs $49 per month.
```

The structured fields are also available in Python and JSON:

```python
claim = result.claims[0]
print(claim.rejections[0].code)           # RejectionCode.AMOUNT_CONFLICT
print(claim.rejections[0].claim_values)   # ["$5"]
print(claim.rejections[0].source_values)  # ["$49"]
print(claim.closest_sentence)             # "The Pro plan costs $49 per month."
print(claim.source_url)                   # None - rejected claims are not cited
```

`closest_source_url` identifies where the diagnostic sentence came from. On a
rejected claim it is **not** a citation and must not be displayed as supporting
evidence; `source_url` remains `None`.

| Code | Meaning |
|---|---|
| `no_evidence` | There were no usable sources to check against. |
| `no_overlap` | No words in the claim overlap any source. |
| `low_coverage` | BM25 weighted claim-term coverage is below `claim_threshold`. |
| `number_missing` | A number in the claim appears in no source. |
| `name_missing` | A capitalised name in the claim appears in no source. |
| `amount_conflict` | The closest sentence gives a different amount of the same kind. |
| `negation_mismatch` | Only one of the claim and closest sentence is negated. |
| `low_similarity` | Semantic cosine similarity is below `claim_threshold`. |

### Verification outcomes

Dokis never reports success when claims were not evaluated against evidence.

| `verification_status` | Meaning | `trust_passed` |
|---|---|---|
| `verified` | Claims were evaluated against evidence and met `min_citation_rate` and freshness policy. | `True` |
| `failed` | Claims were evaluated but missed policy (`insufficient_support`, `stale_evidence`). | `False` |
| `indeterminate` | Verification could not be completed (`empty_response`, `no_claims_extracted`, `no_evidence`). | `False` |
| `not_applicable` | Non-empty response with no extracted claims, and `no_claims_policy="not_applicable"`. | `True` |

- **No evidence** (no chunks, all chunks blocked by the allowlist, or only
  blank chunks): every extracted claim is preserved with `supported=False`,
  `confidence=0.0` and no source - "not shown to be supported", not "false".
  `passed` and `trust_passed` are `False` even when `min_citation_rate=0.0`.
- **No claims extracted / empty response**: `compliance_rate` is undefined and
  reported as `0.0` (never `1.0`) so numeric checks fail closed.
- `enforcement_mode="enforce"` raises `ComplianceViolation` for both `failed`
  and `indeterminate`; `audit`/`guardrail` return the result with a failing
  `enforcement_verdict`. The CLI exits `1` for both.
- Extractor and matcher errors (e.g. a failing `llm_fn`) propagate as
  exceptions; they are never turned into a result.

Dokis grounding uses BM25 lexical coverage (or embedding similarity). A
`verified` outcome means claims are lexically/semantically grounded in allowed
sources - not that the sources logically entail them. BM25 confidence values
are therefore not comparable with releases that normalised every best match to
`1.0`, and paraphrased or partly overlapping claims may now fail at high
thresholds. Shallow contradiction checks can reject number/name mismatches and
negation disagreement, but antonym detection still requires an entailment
model and is out of scope.

---

## Benchmarks

Measured on Python 3.12. Medians over 10 warm runs.

### Cold start

| Matcher | Cold start | What loads |
|---|---|---|
| `bm25` (default) | **~0 ms** | Nothing - pure Python |
| `semantic` | **~1,666 ms** | `all-MiniLM-L6-v2` (~80 MB) |

### Per-call audit latency (5 chunks, 3 claims)

| Matcher | Median | p95 |
|---|---|---|
| `bm25` (default) | **0.96 ms** | 1.29 ms |
| `semantic` | **21.99 ms** | 31.45 ms |

BM25 is **23× faster** per audit call. The BM25 index is cached per ordered chunk sequence - repeated calls against the same chunks in the same order stay sub-millisecond.

### Install footprint

| `pip install dokis` | `pip install dokis[semantic]` |
|---|---|
| ~42 MB (pydantic + numpy + bm25s) | ~135 MB (+ model weights) |

### Accuracy on RAGTruth

Default settings, on question answering and summarization responses:

| Task | Hallucinated answers caught | Good answers wrongly failed |
|---|---|---|
| Question answering | 78% | 36% |
| Summarization | 59% | 32% |
| Both | 69% | 34% |

Measured on half of the [RAGTruth](https://github.com/ParticleMedia/RAGTruth)
**train** split. The default threshold was chosen on the other half. Results on
the official test split are not reported yet, so do not compare these numbers
with published test results. Reproduce them with
`python benchmarks/run_ragtruth.py path/to/RAGTruth/dataset`.

Dokis is a free first-pass check. It misses about 3 in 10 hallucinated answers
and flags about 1 in 3 good ones, so review what it flags before blocking.

### Hand-written check (5 grounded + 5 ungrounded claims)

| Matcher | Grounded detected | Ungrounded rejected |
|---|---|---|
| `bm25` (default) | 5/5 | 4/4 ✦ |
| `semantic` | 5/5 | 4/4 ✦ |

✦ In this tiny hand-written benchmark, both matchers rejected all ungrounded claims that reached the matcher, for an effective ungrounded rejection rate of 100%.

---

## Comparison

| | Dokis | RAGAS | LLM guardrails |
|---|---|---|---|
| Runtime enforcement | ✅ | ❌ offline only | ✅ |
| No LLM call needed | ✅ | ❌ | partial ✦ |
| Per-claim provenance map | ✅ | partial | partial ✧ |
| Source allowlisting | ✅ | ❌ | ❌ |
| Compliance rate per response | ✅ | ❌ | ❌ |
| LangChain integration | ✅ drop-in retriever | ✅ evaluation wrapper | varies |
| JSON-serialisable audit log | ✅ per-response | ❌ | ❌ |
| Cold start | ~0 ms | - | varies |
| Core install size | ~42 MB | - | - |

✦ ProvenanceEmbeddings uses no LLM call. ProvenanceLLM requires one.
✧ Guardrails strips unsupported sentences from the response. Dokis returns a structured claim→URL map you can store and query.

---

## Examples

Three working demos in [dokis-examples](https://github.com/Vbj1808/dokis-examples):

- **01 - Local files** - txt files + BM25 + Ollama
- **02 - Chroma vector store** - Chroma + nomic-embed-text + Ollama
- **03 - Live web search** - Serper API + domain allowlisting + Ollama

---

## Core dependencies

`pip install dokis` installs exactly three packages: `pydantic>=2.0`, `numpy>=1.26`, `bm25s>=0.2`.

---

## License

MIT
