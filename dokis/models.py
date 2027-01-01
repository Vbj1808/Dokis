"""Pydantic v2 data models for Dokis."""

from __future__ import annotations

from datetime import date
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


class VerificationStatus(str, Enum):
    """Overall outcome of a provenance audit.

    - ``VERIFIED``: claims were evaluated against evidence and satisfied the
      configured support and freshness policy.
    - ``FAILED``: claims were evaluated against evidence but did not satisfy
      the configured policy.
    - ``INDETERMINATE``: verification could not be completed - the response
      was empty, no claims were extracted, or no usable evidence was
      available. Never treated as a pass.
    - ``NOT_APPLICABLE``: the caller declared (via
      ``Config.no_claims_policy="not_applicable"``) that a non-empty response
      with no extracted claims needs no factual verification. Dokis never
      infers this on its own.

    ``trust_passed`` is ``True`` only for ``VERIFIED`` and ``NOT_APPLICABLE``.
    """

    VERIFIED = "verified"
    FAILED = "failed"
    INDETERMINATE = "indeterminate"
    NOT_APPLICABLE = "not_applicable"


class VerificationReason(str, Enum):
    """Machine-readable reason attached to a non-``VERIFIED`` outcome.

    - ``EMPTY_RESPONSE``: the response was empty or whitespace-only.
    - ``NO_CLAIMS_EXTRACTED``: the response was non-empty but the extractor
      produced no claims. This may mean the response is non-factual *or* that
      extraction missed factual content; Dokis cannot tell the two apart.
    - ``NO_EVIDENCE``: no allowed chunk with non-empty content was available
      to evaluate claims against (no chunks supplied, all chunks blocked by
      the allowlist, or all chunks blank).
    - ``INSUFFICIENT_SUPPORT``: claims were evaluated but the supported
      fraction is below ``min_citation_rate``.
    - ``STALE_EVIDENCE``: supporting evidence is stale and
      ``stale_source_action="fail"``.
    """

    EMPTY_RESPONSE = "empty_response"
    NO_CLAIMS_EXTRACTED = "no_claims_extracted"
    NO_EVIDENCE = "no_evidence"
    INSUFFICIENT_SUPPORT = "insufficient_support"
    STALE_EVIDENCE = "stale_evidence"


class Chunk(BaseModel):
    """A single retrieved document chunk with its source URL.

    Args:
        content: The textual content of the chunk.
        source_url: The URL of the document this chunk came from. Required.
        metadata: Free-form bag for retriever-supplied extras (page numbers,
            chunk IDs, relevance scores, etc.).
    """

    content: str
    source_url: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class RejectionCode(str, Enum):
    """Machine-readable reason a claim was rejected.

    - ``NO_EVIDENCE``: there were no usable sources to check against.
    - ``NO_OVERLAP``: the claim has no words in common with any source.
    - ``LOW_COVERAGE``: BM25 claim-term coverage is below ``claim_threshold``.
    - ``NUMBER_MISSING``: a number in the claim appears in no source.
    - ``NAME_MISSING``: a capitalised name in the claim appears in no source.
    - ``AMOUNT_CONFLICT``: the closest sentence gives a different amount of
      the same kind (money, percentage, or duration).
    - ``NEGATION_MISMATCH``: only one of the claim and closest sentence is
      negated.
    - ``LOW_SIMILARITY``: semantic cosine similarity is below
      ``claim_threshold``. This code is used only by the semantic matcher.
    """

    NO_EVIDENCE = "no_evidence"
    NO_OVERLAP = "no_overlap"
    LOW_COVERAGE = "low_coverage"
    NUMBER_MISSING = "number_missing"
    NAME_MISSING = "name_missing"
    AMOUNT_CONFLICT = "amount_conflict"
    NEGATION_MISMATCH = "negation_mismatch"
    LOW_SIMILARITY = "low_similarity"


class Rejection(BaseModel):
    """A human- and machine-readable explanation for one rejection reason.

    Values are reported exactly as written in the original text, not in
    normalised or stemmed form. A claim can have several rejections when more
    than one independent check fails.

    Args:
        code: Machine-readable rejection reason.
        claim_values: Values found in the claim that are relevant to ``code``.
        source_values: Corresponding values found in the source or closest
            sentence. Empty when there is no meaningful source counterpart.
        message: One plain sentence suitable for terminal or JSON display.
    """

    code: RejectionCode
    claim_values: list[str] = Field(default_factory=list)
    source_values: list[str] = Field(default_factory=list)
    message: str


class Claim(BaseModel):
    """An atomic claim extracted from an LLM response, with its provenance.

    Args:
        text: The sentence-level claim text.
        supported: Whether this claim is grounded in a retrieved chunk above
            the configured similarity threshold.
        confidence: Matcher-specific score against the best-matching chunk
            (BM25 claim-term coverage or semantic cosine similarity). Always
            populated - even when ``supported=False`` - so callers can tune
            thresholds without re-running inference.
        source_chunk: The chunk that best supports this claim, or ``None``
            when ``supported=False``. When no evidence was available
            (``VerificationReason.NO_EVIDENCE``), every claim is preserved
            with ``supported=False``, ``confidence=0.0`` and no source -
            meaning "not shown to be supported", not "shown to be false".
        source_url: Shortcut for ``source_chunk.source_url``, or ``None``
            when ``supported=False``.
        freshness_status: Temporal trust status for the supporting source.
        source_date: Parsed publication/update date derived from chunk
            metadata when freshness policy is active.
        source_age_days: Source age in days when derivable.
        rejections: Explanations for every applicable rejection reason. Empty
            when ``supported`` is ``True``.
        closest_sentence: The source sentence with the strongest lexical
            overlap used by the BM25 contradiction checks, when available.
            Filled for supported claims as well as rejected claims on the BM25
            path. Always ``None`` on the semantic path.
        closest_source_url: URL of the chunk containing ``closest_sentence``
            (or the best semantic chunk). On a rejected claim this is *not* a
            citation and must not be presented as evidence supporting the
            claim: ``source_url`` remains ``None`` for rejected claims.
    """

    text: str
    supported: bool
    confidence: float
    source_chunk: Chunk | None
    source_url: str | None
    rejections: list[Rejection] = Field(default_factory=list)
    closest_sentence: str | None = None
    closest_source_url: str | None = None
    freshness_status: Literal["fresh", "stale", "unknown", "not_applicable"] = (
        "not_applicable"
    )
    source_date: date | None = None
    source_age_days: int | None = None
    source_date_metadata_key: str | None = None


class BlockedSource(BaseModel):
    """Structured details for a source blocked by domain enforcement."""

    url: str
    domain: str | None = None
    reason: Literal[
        "domain_not_allowlisted",
        "malformed_source_url",
        "missing_source_url",
    ]


class ClaimVerdict(BaseModel):
    """Report-friendly summary of a claim-level provenance decision."""

    claim_text: str
    verdict: Literal["supported", "unsupported"]
    trust_status: Literal[
        "supported_fresh",
        "supported_stale",
        "supported_unknown_age",
        "unsupported",
    ] = "unsupported"
    freshness_status: Literal["fresh", "stale", "unknown", "not_applicable"] = (
        "not_applicable"
    )
    confidence: float
    supporting_url: str | None = None
    source_date: date | None = None
    source_age_days: int | None = None
    note: str | None = None


class SourceFreshness(BaseModel):
    """Structured freshness status for a unique source URL."""

    url: str
    status: Literal["fresh", "stale", "unknown", "not_applicable"]
    source_date: date | None = None
    age_days: int | None = None
    metadata_key: str | None = None
    note: str | None = None


class SkippedSentence(BaseModel):
    """A response sentence excluded before claim matching.

    Args:
        sentence: The sentence text that was not treated as a claim.
        reason: Machine-readable extraction skip reason (for example
            ``question``, ``greeting``, ``meta_text``, or ``pure_opinion``).
    """

    sentence: str
    reason: str

    @property
    def text(self) -> str:
        """Backwards-compatible convenience alias for ``sentence``."""
        return self.sentence


class ProvenanceResult(BaseModel):
    """The outcome of a full provenance audit.

    Args:
        response: The original LLM response text that was audited.
        claims: Every atomic claim extracted from the response, each annotated
            with its support status and source provenance.
        skipped_sentences: Response sentences that were deliberately excluded
            before claim matching, each with a machine-readable reason.
        compliance_rate: Fraction of claims that are grounded in a retrieved
            chunk (``supported_count / total_claims``). The rate is undefined
            when there are no claims; it is reported as ``0.0`` in that case
            so numeric threshold checks fail closed. Use
            ``verification_status`` to interpret it.
        passed: ``True`` when claims were evaluated against evidence and
            ``compliance_rate >= min_citation_rate``, or when the outcome is
            ``NOT_APPLICABLE``. ``False`` whenever verification could not be
            completed (``INDETERMINATE``), even if ``min_citation_rate`` is
            ``0.0``.
        blocked_sources: URLs that were removed by the domain enforcer before
            the chunks reached the LLM. Preserved for backwards compatibility.
        blocked_source_details: Structured blocked-source records including
            URL, normalised domain, and block reason.
        claim_verdicts: Report-oriented claim-level decisions with explicit
            support verdicts and supporting URLs.
        policy_issues: Compact structured summary of whether blocked sources
            unsupported claims, stale support, and other trust issues were
            present in this audit result.
        has_blocked_sources: ``True`` when any source was blocked by policy.
        has_unsupported_claims: ``True`` when any extracted claim is
            unsupported by the filtered chunk set.
        freshness_enabled: ``True`` when temporal trust policy is active.
        freshness_passed: ``True`` when freshness policy did not fail.
        trust_passed: ``True`` when both support/compliance and freshness
            policy passed. Equivalent to ``verification_status`` being
            ``VERIFIED`` or ``NOT_APPLICABLE``.
        verification_status: Explicit overall outcome - see
            :class:`VerificationStatus`. Defaults to ``INDETERMINATE`` for
            results not produced by the audit pipeline.
        verification_reasons: Machine-readable reasons explaining a
            non-``VERIFIED`` outcome - see :class:`VerificationReason`.
            Empty when ``VERIFIED``.
        domain: Optional domain label from the config (e.g. ``"oncology"``).
        min_citation_rate: The threshold used to compute ``passed``. Stored
            here so callers and exceptions can inspect it without needing the
            originating :class:`~dokis.config.Config` object.
        enforcement_mode: Configured runtime behavior for policy failure.
        enforcement_verdict: Final report-level enforcement outcome.
        raised_on_violation: ``True`` when the audit failed in enforce mode
            and the result was attached to a raised ComplianceViolation.
    """

    response: str
    claims: list[Claim]
    skipped_sentences: list[SkippedSentence] = Field(default_factory=list)
    compliance_rate: float
    passed: bool
    blocked_sources: list[str]
    blocked_source_details: list[BlockedSource] = Field(default_factory=list)
    source_freshness_details: list[SourceFreshness] = Field(default_factory=list)
    claim_verdicts: list[ClaimVerdict] = Field(default_factory=list)
    policy_issues: list[
        Literal[
            "blocked_sources",
            "unsupported_claims",
            "stale_sources",
            "stale_supported_claims",
            "unknown_source_ages",
        ]
    ] = Field(default_factory=list)
    has_blocked_sources: bool = False
    has_unsupported_claims: bool = False
    has_stale_sources: bool = False
    has_stale_supported_claims: bool = False
    has_unknown_source_ages: bool = False
    freshness_enabled: bool = False
    freshness_passed: bool = True
    trust_passed: bool = True
    verification_status: VerificationStatus = VerificationStatus.INDETERMINATE
    verification_reasons: list[VerificationReason] = Field(default_factory=list)
    max_source_age_days: int | None = None
    stale_source_action: Literal["warn", "fail"] | None = None
    domain: str | None
    min_citation_rate: float
    enforcement_mode: Literal["audit", "guardrail", "enforce"] = "guardrail"
    enforcement_verdict: Literal[
        "passed",
        "audit_failed",
        "guardrail_failed",
        "enforce_raised",
    ] = "passed"
    raised_on_violation: bool = False

    @property
    def violations(self) -> list[Claim]:
        """Claims that are not grounded in any retrieved chunk.

        Returns:
            List of :class:`Claim` objects where ``supported=False``.
        """
        return [c for c in self.claims if not c.supported]

    @property
    def provenance_map(self) -> dict[str, str]:
        """Mapping of supported claim text to its source URL.

        Returns:
            Dict keyed by claim text, valued by the URL of the chunk that
            supports it. Unsupported claims are excluded.
        """
        return {
            c.text: c.source_url for c in self.claims if c.supported and c.source_url
        }

    @property
    def stale_claims(self) -> list[Claim]:
        """Supported claims whose evidence is stale under freshness policy."""
        return [c for c in self.claims if c.supported and c.freshness_status == "stale"]
