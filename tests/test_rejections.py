"""Regression tests for explainable claim rejection metadata."""

from __future__ import annotations

import json
from datetime import date

import numpy as np
import pytest

from dokis.config import Config
from dokis.core.matcher import ClaimMatcher
from dokis.formatter import render_audit_report
from dokis.middleware import ProvenanceMiddleware
from dokis.models import Chunk, RejectionCode


def _chunk(content: str, url: str = "https://source.example") -> Chunk:
    return Chunk(content=content, source_url=url)


def test_rejection_no_evidence() -> None:
    result = ClaimMatcher(Config()).match(["Aspirin reduces fever."], [])[0]

    assert result.rejections[0].code is RejectionCode.NO_EVIDENCE
    assert result.rejections[0].claim_values == []
    assert result.rejections[0].source_values == []
    assert (
        result.rejections[0].message
        == "No usable sources were available to check this claim."
    )
    assert result.closest_sentence is None
    assert result.closest_source_url is None


def test_rejection_no_overlap() -> None:
    chunk = _chunk("Aspirin reduces fever by inhibiting COX enzymes.")
    claim = "Quantum entanglement photon spin correlation measurement apparatus."
    result = ClaimMatcher(Config()).match([claim], [chunk])[0]

    assert result.rejections[0].code is RejectionCode.NO_OVERLAP
    assert result.rejections[0].claim_values == []
    assert result.rejections[0].source_values == []
    assert (
        result.rejections[0].message
        == "The claim has no words in common with any source."
    )
    assert result.closest_sentence is None
    assert result.closest_source_url is None


def test_rejection_low_coverage() -> None:
    chunk = _chunk("Paris is the capital of France and hosts the Louvre museum.")
    claim = "Paris is the capital of France and hosts the Louvre museum in the region."
    result = ClaimMatcher(Config(claim_threshold=0.9)).match([claim], [chunk])[0]

    assert result.rejections[0].code is RejectionCode.LOW_COVERAGE
    assert result.rejections[0].claim_values == ["region"]
    assert result.rejections[0].source_values == []
    assert result.rejections[0].message == (
        "The claim's weighted content-word coverage is "
        f"{result.confidence:.2f}, below the threshold of 0.90."
    )
    assert result.closest_sentence == chunk.content
    assert result.closest_source_url == chunk.source_url


def test_rejection_number_missing() -> None:
    chunk = _chunk("Charles Babbage designed the engine in 1837 in London.")
    claim = "Charles Babbage designed the engine in 1838 in London."
    result = ClaimMatcher(Config()).match([claim], [chunk])[0]

    assert result.rejections[0].code is RejectionCode.NUMBER_MISSING
    assert result.rejections[0].claim_values == ["1838"]
    assert result.rejections[0].source_values == []
    assert (
        result.rejections[0].message
        == "The claim says 1838, but no source contains that number."
    )
    assert result.closest_sentence == chunk.content


def test_rejection_name_missing() -> None:
    chunk = _chunk("Ada Lovelace wrote notes on the Analytical Engine.")
    claim = "Notes on the Analytical Engine were written by Turing."
    result = ClaimMatcher(Config()).match([claim], [chunk])[0]

    assert result.rejections[0].code is RejectionCode.NAME_MISSING
    assert result.rejections[0].claim_values == ["Turing"]
    assert result.rejections[0].source_values == []
    assert (
        result.rejections[0].message
        == "The claim says Turing, but no source contains that name."
    )
    assert result.closest_sentence == chunk.content


def test_rejection_amount_conflict_uses_exact_written_values() -> None:
    chunk = _chunk(
        "The Pro plan costs $49 per month. Each extra seat costs $5 per month.",
        "https://pricing.example",
    )
    claim = "The Pro plan costs $5 per month."
    result = ClaimMatcher(Config()).match([claim], [chunk])[0]

    assert [rejection.code for rejection in result.rejections] == [
        RejectionCode.AMOUNT_CONFLICT
    ]
    rejection = result.rejections[0]
    assert rejection.claim_values == ["$5"]
    assert rejection.source_values == ["$49"]
    assert rejection.message == (
        "The claim says $5, but the closest source sentence says $49."
    )
    assert result.closest_sentence == "The Pro plan costs $49 per month."
    assert result.closest_source_url == "https://pricing.example"
    assert result.source_url is None


def test_rejection_negation_mismatch() -> None:
    chunk = _chunk("Aspirin reduces fever and inhibits COX enzymes in adult patients.")
    claim = "Aspirin does not reduce fever in adult patients."
    result = ClaimMatcher(Config()).match([claim], [chunk])[0]

    assert result.rejections[0].code is RejectionCode.NEGATION_MISMATCH
    assert result.rejections[0].claim_values == ["not"]
    assert result.rejections[0].source_values == []
    assert result.rejections[0].message == (
        "The claim is negated, but the closest source sentence is not."
    )
    assert result.closest_sentence == chunk.content


def test_rejection_low_similarity(monkeypatch: pytest.MonkeyPatch) -> None:
    import dokis.core.matcher as matcher_module

    class _FakeSentenceTransformer:
        def __init__(self, model_name: str) -> None:  # noqa: ARG002
            pass

        def encode(
            self, texts: list[str], convert_to_numpy: bool = True
        ) -> np.ndarray:  # noqa: ARG002
            return np.array(
                [[1.0 if "aspirin" in text.lower() else 0.1, 0.5] for text in texts],
                dtype=np.float64,
            )

    monkeypatch.setattr(
        matcher_module,
        "_get_sentence_transformer_class",
        lambda: _FakeSentenceTransformer,
    )
    chunk = _chunk("Aspirin reduces fever by inhibiting COX enzymes.")
    matcher = ClaimMatcher(Config(matcher="semantic", claim_threshold=1.0))
    result = matcher.match(["Aspirin reduces fever."], [chunk])[0]

    assert result.rejections[0].code is RejectionCode.LOW_SIMILARITY
    assert result.rejections[0].claim_values == []
    assert result.rejections[0].source_values == []
    assert result.rejections[0].message == (
        "The closest source similarity is "
        f"{result.confidence:.2f}, below the threshold of 1.00."
    )
    assert result.closest_sentence is None
    assert result.closest_source_url == chunk.source_url
    assert result.source_url is None


def test_claim_with_two_problems_reports_both() -> None:
    chunk = _chunk("The treatment reduced symptoms by 40 percent in the study.")
    claim = "The treatment reduced symptoms by 55 percent."
    result = ClaimMatcher(Config()).match([claim], [chunk])[0]

    assert [rejection.code for rejection in result.rejections] == [
        RejectionCode.NUMBER_MISSING,
        RejectionCode.AMOUNT_CONFLICT,
    ]
    assert result.rejections[0].claim_values == ["55"]
    assert result.rejections[1].claim_values == ["55 percent"]
    assert result.rejections[1].source_values == ["40 percent"]


def test_low_coverage_is_reported_before_contradiction_reasons() -> None:
    chunk = _chunk("Paris is the capital of France and hosts the Louvre museum.")
    claim = "The Louvre museum is located on Mars."
    result = ClaimMatcher(Config()).match([claim], [chunk])[0]

    assert [rejection.code for rejection in result.rejections] == [
        RejectionCode.LOW_COVERAGE,
        RejectionCode.NAME_MISSING,
    ]


def test_supported_claim_has_closest_sentence_and_no_rejections() -> None:
    chunk = _chunk("Aspirin reduces fever by inhibiting COX enzymes.")
    result = ClaimMatcher(Config()).match(["Aspirin reduces fever."], [chunk])[0]

    assert result.supported
    assert result.rejections == []
    assert result.closest_sentence == chunk.content
    assert result.closest_source_url == chunk.source_url
    assert result.source_url == chunk.source_url


def test_rejection_fields_survive_freshness_and_json_serialisation() -> None:
    today = date.today().isoformat()
    chunks = [
        Chunk(
            content="Aspirin reduces fever.",
            source_url="https://example.com/aspirin",
            metadata={"published_at": today},
        ),
        Chunk(
            content=(
                "The Pro plan costs $49 per month. "
                "Each extra seat costs $5 per month."
            ),
            source_url="https://pricing.example",
        ),
    ]
    config = Config(max_source_age_days=365, stale_source_action="warn")
    result = ProvenanceMiddleware(config).audit(
        "q",
        chunks,
        "Aspirin reduces fever. The Pro plan costs $5 per month.",
    )

    supported = next(claim for claim in result.claims if claim.supported)
    rejected = next(claim for claim in result.claims if not claim.supported)
    assert supported.freshness_status == "fresh"
    assert supported.closest_sentence == "Aspirin reduces fever."
    assert supported.closest_source_url == "https://example.com/aspirin"
    assert supported.rejections == []
    assert rejected.closest_sentence == "The Pro plan costs $49 per month."
    assert rejected.closest_source_url == "https://pricing.example"
    assert rejected.source_url is None
    assert rejected.rejections[0].code is RejectionCode.AMOUNT_CONFLICT

    payload = json.loads(result.model_dump_json())
    dumped_by_text = {claim["text"]: claim for claim in payload["claims"]}
    assert (
        dumped_by_text["Aspirin reduces fever."]["closest_sentence"]
        == "Aspirin reduces fever."
    )
    rejected_dump = dumped_by_text["The Pro plan costs $5 per month."]
    assert rejected_dump["rejections"][0]["code"] == "amount_conflict"
    assert rejected_dump["rejections"][0]["claim_values"] == ["$5"]
    assert rejected_dump["closest_source_url"] == "https://pricing.example"
    assert rejected_dump["source_url"] is None


def test_cli_report_shows_rejection_and_shortened_closest_sentence() -> None:
    long_sentence = (
        "The Pro plan costs $49 per month according to the current public "
        "pricing page for all standard teams and organisations."
    )
    chunk = _chunk(
        f"{long_sentence} Each extra seat costs $5 per month.",
        "https://pricing.example",
    )
    config = Config()
    result = ProvenanceMiddleware(config).audit(
        "pricing",
        [chunk],
        "The Pro plan costs $5 per month.",
    )
    report = render_audit_report(
        query="pricing",
        raw_chunks=[chunk],
        result=result,
        config=config,
        color=False,
        width=60,
    )

    assert "rejection: The claim says $5, but the closest source" in report
    assert "sentence says $49." in report
    closest_lines = [line for line in report.splitlines() if line.startswith("  closest: ")]
    assert len(closest_lines) == 1
    assert "…" in closest_lines[0]
    assert len(closest_lines[0]) <= 60


def test_rejection_types_are_publicly_exported() -> None:
    import dokis

    assert dokis.Rejection is not None
    assert dokis.RejectionCode.AMOUNT_CONFLICT.value == "amount_conflict"
    assert "Rejection" in dokis.__all__
    assert "RejectionCode" in dokis.__all__
