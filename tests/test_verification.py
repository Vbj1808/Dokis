"""Regression tests for explicit verification outcomes (fail-closed audits)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import dokis
from dokis.cli import main as cli_main
from dokis.config import Config
from dokis.core.scorer import ComplianceScorer
from dokis.exceptions import ComplianceViolation
from dokis.middleware import ProvenanceMiddleware
from dokis.models import (
    Chunk,
    ProvenanceResult,
    VerificationReason,
    VerificationStatus,
)

_CHUNKS = [
    Chunk(
        content="Aspirin reduces fever by inhibiting COX enzymes.",
        source_url="https://pubmed.ncbi.nlm.nih.gov/12345",
    ),
    Chunk(
        content="Ibuprofen is a nonsteroidal anti-inflammatory drug.",
        source_url="https://cochrane.org/review/67890",
    ),
]

_GROUNDED = (
    "Aspirin reduces fever by inhibiting COX enzymes in the body. "
    "Ibuprofen is a nonsteroidal anti-inflammatory drug used for pain."
)
_UNGROUNDED = (
    "Cryptocurrency blockchain ledgers enable decentralised trustless "
    "transactions without financial intermediaries."
)
_NONFACTUAL = "Hello! How can I help you today?"

_STALE_CHUNKS = [
    Chunk(
        content=(
            "The archived 2018 formulary says the adult acetaminophen limit is "
            "6 grams per day."
        ),
        source_url="https://who.int/archive/formulary-2018",
        metadata={"year": 2018},
    ),
]
_STALE_RESPONSE = (
    "The archived 2018 formulary says the adult acetaminophen limit is 6 grams per day."
)


def _audit(response: str, chunks: list[Chunk], **config: object) -> ProvenanceResult:
    defaults: dict[str, object] = {"claim_threshold": 0.3, "min_citation_rate": 0.8}
    defaults.update(config)
    return ProvenanceMiddleware(Config(**defaults)).audit("query", chunks, response)  # type: ignore[arg-type]


def _assert_fails_trust(result: ProvenanceResult) -> None:
    assert result.passed is False
    assert result.trust_passed is False
    assert result.enforcement_verdict != "passed"


# ---------------------------------------------------------------------------
# 1. Factual response with zero chunks
# ---------------------------------------------------------------------------


def test_factual_response_with_zero_chunks_is_indeterminate() -> None:
    result = _audit(_GROUNDED, [])

    assert result.verification_status is VerificationStatus.INDETERMINATE
    assert result.verification_reasons == [VerificationReason.NO_EVIDENCE]
    _assert_fails_trust(result)
    assert result.compliance_rate == 0.0
    # Claims are preserved and marked unsupported, never dropped.
    assert len(result.claims) == 2
    assert all(not c.supported for c in result.claims)
    assert all(c.confidence == 0.0 and c.source_url is None for c in result.claims)
    assert len(result.violations) == 2
    assert result.has_unsupported_claims is True
    assert "unsupported_claims" in result.policy_issues
    assert all(
        v.note == "No evidence was available to evaluate this claim."
        for v in result.claim_verdicts
    )


def test_zero_chunks_fails_even_with_zero_min_citation_rate() -> None:
    result = _audit(_GROUNDED, [], min_citation_rate=0.0)
    assert result.verification_status is VerificationStatus.INDETERMINATE
    _assert_fails_trust(result)


def test_all_chunks_blocked_by_allowlist_is_no_evidence() -> None:
    result = _audit(_GROUNDED, _CHUNKS, allowed_domains=["example.org"])
    assert result.verification_status is VerificationStatus.INDETERMINATE
    assert result.verification_reasons == [VerificationReason.NO_EVIDENCE]
    assert result.has_blocked_sources is True
    assert len(result.claims) == 2
    _assert_fails_trust(result)


def test_blank_chunks_are_not_evidence() -> None:
    blank = [Chunk(content="   ", source_url="https://pubmed.ncbi.nlm.nih.gov/1")]
    result = _audit(_GROUNDED, blank, min_citation_rate=0.0)
    assert result.verification_status is VerificationStatus.INDETERMINATE
    assert result.verification_reasons == [VerificationReason.NO_EVIDENCE]
    _assert_fails_trust(result)


# ---------------------------------------------------------------------------
# 2. Factual response with zero extracted claims
# ---------------------------------------------------------------------------


def test_factual_response_with_zero_extracted_claims_is_indeterminate() -> None:
    # The regex extractor drops sentences under 8 words, so this factual
    # sentence yields no claims. That must not look like full compliance.
    result = _audit("Aspirin reduces fever.", _CHUNKS, extractor="regex")

    assert result.claims == []
    assert result.verification_status is VerificationStatus.INDETERMINATE
    assert result.verification_reasons == [VerificationReason.NO_CLAIMS_EXTRACTED]
    assert result.compliance_rate == 0.0
    _assert_fails_trust(result)


# ---------------------------------------------------------------------------
# 3. Empty response with zero chunks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("response", ["", "   \n\t "])
def test_empty_response_with_zero_chunks_is_indeterminate(response: str) -> None:
    result = _audit(response, [])
    assert result.verification_status is VerificationStatus.INDETERMINATE
    assert result.verification_reasons == [
        VerificationReason.EMPTY_RESPONSE,
        VerificationReason.NO_EVIDENCE,
    ]
    assert result.claims == []
    assert result.compliance_rate == 0.0
    _assert_fails_trust(result)


def test_empty_response_with_chunks_is_indeterminate() -> None:
    result = _audit("", _CHUNKS)
    assert result.verification_reasons == [VerificationReason.EMPTY_RESPONSE]
    assert result.verification_status is VerificationStatus.INDETERMINATE
    _assert_fails_trust(result)


def test_empty_response_stays_indeterminate_under_not_applicable_policy() -> None:
    result = _audit("", [], no_claims_policy="not_applicable")
    assert result.verification_status is VerificationStatus.INDETERMINATE
    _assert_fails_trust(result)


# ---------------------------------------------------------------------------
# 4. Nonfactual response without evidence
# ---------------------------------------------------------------------------


def test_nonfactual_response_without_evidence_is_indeterminate_by_default() -> None:
    result = _audit(_NONFACTUAL, [])
    assert result.claims == []
    assert result.verification_status is VerificationStatus.INDETERMINATE
    assert result.verification_reasons == [
        VerificationReason.NO_CLAIMS_EXTRACTED,
        VerificationReason.NO_EVIDENCE,
    ]
    _assert_fails_trust(result)


def test_nonfactual_response_is_not_applicable_when_caller_opts_in() -> None:
    result = _audit(_NONFACTUAL, [], no_claims_policy="not_applicable")
    assert result.verification_status is VerificationStatus.NOT_APPLICABLE
    assert VerificationReason.NO_CLAIMS_EXTRACTED in result.verification_reasons
    assert result.passed is True
    assert result.trust_passed is True
    assert result.enforcement_verdict == "passed"


def test_not_applicable_policy_does_not_affect_factual_no_evidence() -> None:
    result = _audit(_GROUNDED, [], no_claims_policy="not_applicable")
    assert result.verification_status is VerificationStatus.INDETERMINATE
    _assert_fails_trust(result)


# ---------------------------------------------------------------------------
# 5-7. Supported / partially supported / unsupported
# ---------------------------------------------------------------------------


def test_all_claims_supported_is_verified() -> None:
    result = _audit(_GROUNDED, _CHUNKS, min_citation_rate=1.0)
    assert result.verification_status is VerificationStatus.VERIFIED
    assert result.verification_reasons == []
    assert result.compliance_rate == pytest.approx(1.0)
    assert result.passed is True
    assert result.trust_passed is True
    assert result.enforcement_verdict == "passed"


def test_partially_supported_claims_follow_min_citation_rate() -> None:
    response = f"{_GROUNDED} {_UNGROUNDED}"

    strict = _audit(response, _CHUNKS, min_citation_rate=1.0)
    assert strict.compliance_rate == pytest.approx(2 / 3)
    assert strict.verification_status is VerificationStatus.FAILED
    assert strict.verification_reasons == [VerificationReason.INSUFFICIENT_SUPPORT]
    _assert_fails_trust(strict)

    lenient = _audit(response, _CHUNKS, min_citation_rate=0.5)
    assert lenient.verification_status is VerificationStatus.VERIFIED
    assert lenient.trust_passed is True


def test_all_claims_unsupported_is_failed() -> None:
    result = _audit(_UNGROUNDED, _CHUNKS)
    assert result.compliance_rate == 0.0
    assert result.verification_status is VerificationStatus.FAILED
    assert result.verification_reasons == [VerificationReason.INSUFFICIENT_SUPPORT]
    _assert_fails_trust(result)


# ---------------------------------------------------------------------------
# 8-10. Enforcement modes
# ---------------------------------------------------------------------------


def test_audit_mode_reports_indeterminate_without_raising() -> None:
    result = _audit(_GROUNDED, [], enforcement_mode="audit")
    assert result.verification_status is VerificationStatus.INDETERMINATE
    assert result.enforcement_verdict == "audit_failed"
    assert result.raised_on_violation is False


def test_guardrail_mode_reports_indeterminate_without_raising() -> None:
    result = _audit(_GROUNDED, [], enforcement_mode="guardrail")
    assert result.verification_status is VerificationStatus.INDETERMINATE
    assert result.enforcement_verdict == "guardrail_failed"
    assert result.raised_on_violation is False


@pytest.mark.parametrize(
    ("response", "chunks", "reason"),
    [
        (_GROUNDED, [], "no_evidence"),
        (_NONFACTUAL, _CHUNKS, "no_claims_extracted"),
        ("", _CHUNKS, "empty_response"),
    ],
)
def test_enforce_mode_rejects_indeterminate(
    response: str, chunks: list[Chunk], reason: str
) -> None:
    with pytest.raises(ComplianceViolation) as exc_info:
        _audit(response, chunks, enforcement_mode="enforce")
    result = exc_info.value.result
    assert result.verification_status is VerificationStatus.INDETERMINATE
    assert result.enforcement_verdict == "enforce_raised"
    assert result.raised_on_violation is True
    assert f"Verification status: indeterminate ({reason})" in str(exc_info.value)


def test_legacy_fail_on_violation_rejects_no_evidence() -> None:
    with pytest.raises(ComplianceViolation):
        _audit(_GROUNDED, [], fail_on_violation=True)


def test_enforce_mode_allows_verified_result() -> None:
    result = _audit(_GROUNDED, _CHUNKS, enforcement_mode="enforce")
    assert result.verification_status is VerificationStatus.VERIFIED


# ---------------------------------------------------------------------------
# 11. Freshness policy with missing evidence
# ---------------------------------------------------------------------------


def test_freshness_policy_with_missing_evidence_is_indeterminate() -> None:
    result = _audit(
        _STALE_RESPONSE,
        [],
        max_source_age_days=365,
        stale_source_action="fail",
    )
    assert result.freshness_enabled is True
    assert result.source_freshness_details == []
    # No stale evidence exists, so freshness itself did not fail - but trust
    # must still fail because nothing was verified.
    assert result.freshness_passed is True
    assert result.verification_status is VerificationStatus.INDETERMINATE
    assert result.verification_reasons == [VerificationReason.NO_EVIDENCE]
    _assert_fails_trust(result)


def test_stale_evidence_is_failed_with_stale_reason() -> None:
    result = _audit(
        _STALE_RESPONSE,
        _STALE_CHUNKS,
        min_citation_rate=1.0,
        max_source_age_days=365,
        stale_source_action="fail",
    )
    assert result.passed is True
    assert result.trust_passed is False
    assert result.verification_status is VerificationStatus.FAILED
    assert result.verification_reasons == [VerificationReason.STALE_EVIDENCE]


# ---------------------------------------------------------------------------
# 12. JSON serialization
# ---------------------------------------------------------------------------


def test_verification_fields_serialize_to_json() -> None:
    result = _audit(_GROUNDED, [])
    payload = json.loads(result.model_dump_json())
    assert payload["verification_status"] == "indeterminate"
    assert payload["verification_reasons"] == ["no_evidence"]
    assert payload["trust_passed"] is False
    assert len(payload["claims"]) == 2

    restored = ProvenanceResult.model_validate_json(result.model_dump_json())
    assert restored == result
    assert restored.verification_status is VerificationStatus.INDETERMINATE


# ---------------------------------------------------------------------------
# 13. Public API compatibility
# ---------------------------------------------------------------------------


def test_public_api_exports_verification_types() -> None:
    assert dokis.VerificationStatus is VerificationStatus
    assert dokis.VerificationReason is VerificationReason
    assert "VerificationStatus" in dokis.__all__
    assert "VerificationReason" in dokis.__all__


def test_verification_enums_compare_equal_to_strings() -> None:
    assert VerificationStatus.VERIFIED == "verified"
    assert VerificationReason.NO_EVIDENCE == "no_evidence"


def test_module_level_audit_signature_unchanged() -> None:
    result = dokis.audit(
        "query", _CHUNKS, _GROUNDED, config=Config(claim_threshold=0.3)
    )
    assert isinstance(result, ProvenanceResult)
    assert result.verification_status is VerificationStatus.VERIFIED


def test_provenance_result_constructible_with_legacy_fields() -> None:
    result = ProvenanceResult(
        response="text",
        claims=[],
        compliance_rate=1.0,
        passed=True,
        blocked_sources=[],
        domain=None,
        min_citation_rate=0.8,
    )
    assert result.verification_status is VerificationStatus.INDETERMINATE
    assert result.verification_reasons == []


def test_scorer_score_signature_unchanged() -> None:
    rate, passed = ComplianceScorer(Config()).score([])
    assert isinstance(rate, float)
    assert isinstance(passed, bool)


@pytest.mark.asyncio
async def test_aaudit_matches_audit_for_indeterminate() -> None:
    middleware = ProvenanceMiddleware(Config())
    sync_result = middleware.audit("query", [], _GROUNDED)
    async_result = await middleware.aaudit("query", [], _GROUNDED)
    assert async_result.verification_status == sync_result.verification_status
    assert async_result.verification_reasons == sync_result.verification_reasons


# ---------------------------------------------------------------------------
# 14. Exception propagation
# ---------------------------------------------------------------------------


def test_llm_extractor_errors_propagate() -> None:
    def broken_llm(prompt: str) -> str:
        raise RuntimeError("llm backend unavailable")

    middleware = ProvenanceMiddleware(Config(extractor="llm", llm_fn=broken_llm))
    with pytest.raises(RuntimeError, match="llm backend unavailable"):
        middleware.audit("query", _CHUNKS, _GROUNDED)


def test_llm_extractor_without_llm_fn_raises() -> None:
    middleware = ProvenanceMiddleware(Config(extractor="llm"))
    with pytest.raises(ValueError, match="llm_fn is None"):
        middleware.audit("query", _CHUNKS, _GROUNDED)


def test_matcher_limit_errors_propagate(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("dokis.core.matcher._MAX_CHUNKS", 1)
    middleware = ProvenanceMiddleware(Config())
    with pytest.raises(ValueError, match="exceeds _MAX_CHUNKS"):
        middleware.audit("query", _CHUNKS, _GROUNDED)


def test_middleware_refuses_partial_claim_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    middleware = ProvenanceMiddleware(Config())
    monkeypatch.setattr(middleware.matcher, "match", lambda claims, chunks: [])
    with pytest.raises(RuntimeError, match="partial claim set"):
        middleware.audit("query", _CHUNKS, _GROUNDED)


def test_enforce_mode_does_not_mask_extractor_errors() -> None:
    def broken_llm(prompt: str) -> str:
        raise RuntimeError("boom")

    middleware = ProvenanceMiddleware(
        Config(extractor="llm", llm_fn=broken_llm, enforcement_mode="enforce")
    )
    with pytest.raises(RuntimeError, match="boom"):
        middleware.audit("query", _CHUNKS, _GROUNDED)


# ---------------------------------------------------------------------------
# CLI exit codes and report rendering
# ---------------------------------------------------------------------------


def _run_cli(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    response: str,
    chunks: list[dict[str, str]],
) -> tuple[int, str]:
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "audit.json"
    path.write_text(
        json.dumps({"query": "q", "chunks": chunks, "response": response}),
        encoding="utf-8",
    )
    code = cli_main(["audit", str(path), "--no-color"])
    return code, capsys.readouterr().out


def test_cli_exits_nonzero_for_no_evidence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    code, out = _run_cli(tmp_path, monkeypatch, capsys, _GROUNDED, [])
    assert code == 1
    assert "Verification status: indeterminate" in out
    assert "[VERIFICATION] no_evidence" in out
    assert "Trust passed: no" in out
    assert "Status: FAILED" in out


def test_cli_exits_nonzero_for_empty_response(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    chunks = [c.model_dump() for c in _CHUNKS]
    code, out = _run_cli(tmp_path, monkeypatch, capsys, "", chunks)  # type: ignore[arg-type]
    assert code == 1
    assert "[INDETERMINATE] no claims were extracted from the response" in out
    assert "[PASS] no claims" not in out
    assert "Support compliance: n/a (no claims evaluated)" in out
    assert "[VERIFICATION] empty_response" in out


def test_cli_exits_zero_for_verified(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    (tmp_path / "provenance.toml").write_text("claim_threshold = 0.3\n")
    chunks = [c.model_dump() for c in _CHUNKS]
    code, out = _run_cli(tmp_path, monkeypatch, capsys, _GROUNDED, chunks)  # type: ignore[arg-type]
    assert code == 0
    assert "Verification status: verified" in out
