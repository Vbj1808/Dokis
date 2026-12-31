"""Full test suite for ClaimMatcher."""

import numpy as np
import pytest

from dokis.config import Config
from dokis.core.matcher import ClaimMatcher, _MAX_CHUNKS, _MAX_CLAIMS
from dokis.models import Chunk


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def fake_semantic_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import dokis.core.matcher as matcher_module

    class _FakeSentenceTransformer:
        def __init__(self, model_name: str) -> None:  # noqa: ARG002
            pass

        def encode(self, texts: list[str], convert_to_numpy: bool = True) -> np.ndarray:  # noqa: ARG002
            vectors: list[np.ndarray] = []
            for text in texts:
                lower = text.lower()
                token_count = max(len(lower.split()), 1)
                vectors.append(
                    np.array(
                        [
                            1.0
                            if "aspirin" in lower or "cox" in lower or "fever" in lower
                            else 0.1,
                            1.0
                            if "ibuprofen" in lower or "anti-inflammatory" in lower
                            else 0.1,
                            min(token_count / 20.0, 1.0),
                        ],
                        dtype=np.float64,
                    )
                )
            return np.array(vectors, dtype=np.float64)

    monkeypatch.setattr(
        matcher_module,
        "_get_sentence_transformer_class",
        lambda: _FakeSentenceTransformer,
    )


@pytest.fixture
def semantic_matcher(fake_semantic_model: None) -> ClaimMatcher:
    return ClaimMatcher(Config(matcher="semantic", claim_threshold=0.72))


@pytest.fixture
def bm25_matcher() -> ClaimMatcher:
    return ClaimMatcher(Config(matcher="bm25", claim_threshold=0.3))


@pytest.fixture
def aspirin_chunk() -> Chunk:
    return Chunk(
        content="Aspirin reduces fever by inhibiting COX enzymes.",
        source_url="https://pubmed.ncbi.nlm.nih.gov/12345",
    )


@pytest.fixture
def ibuprofen_chunk() -> Chunk:
    return Chunk(
        content="Ibuprofen is a nonsteroidal anti-inflammatory drug.",
        source_url="https://cochrane.org/review/67890",
    )


# ---------------------------------------------------------------------------
# Semantic matcher tests
# ---------------------------------------------------------------------------


@pytest.mark.semantic
def test_matcher_returns_supported_true_above_threshold(
    semantic_matcher: ClaimMatcher, aspirin_chunk: Chunk
) -> None:
    claims = ["Aspirin inhibits the COX enzymes and reduces fever."]
    results = semantic_matcher.match(claims, [aspirin_chunk])
    assert len(results) == 1
    assert results[0].supported is True


@pytest.mark.semantic
def test_matcher_returns_supported_false_below_threshold(
    fake_semantic_model: None,
    aspirin_chunk: Chunk,
    ibuprofen_chunk: Chunk,
) -> None:
    # threshold=1.0 means nothing can match.
    config = Config(matcher="semantic", claim_threshold=1.0)
    strict_matcher = ClaimMatcher(config)
    claims = ["Aspirin inhibits the COX enzymes and reduces fever."]
    results = strict_matcher.match(claims, [aspirin_chunk, ibuprofen_chunk])
    assert len(results) == 1
    assert results[0].supported is False


def test_matcher_confidence_always_populated(
    fake_semantic_model: None,
    aspirin_chunk: Chunk,
) -> None:
    config = Config(matcher="semantic", claim_threshold=1.0)
    strict_matcher = ClaimMatcher(config)
    claims = ["Aspirin inhibits the COX enzymes and reduces fever."]
    results = strict_matcher.match(claims, [aspirin_chunk])
    assert results[0].confidence is not None
    assert isinstance(results[0].confidence, float)
    assert 0.0 <= results[0].confidence <= 1.0


@pytest.mark.semantic
def test_matcher_source_url_populated_on_supported_claim(
    semantic_matcher: ClaimMatcher, aspirin_chunk: Chunk
) -> None:
    claims = ["Aspirin inhibits the COX enzymes and reduces fever."]
    results = semantic_matcher.match(claims, [aspirin_chunk])
    assert results[0].supported is True
    assert results[0].source_url == "https://pubmed.ncbi.nlm.nih.gov/12345"
    assert results[0].source_chunk == aspirin_chunk


def test_matcher_source_url_none_on_unsupported_claim(
    fake_semantic_model: None,
    aspirin_chunk: Chunk,
) -> None:
    config = Config(matcher="semantic", claim_threshold=1.0)
    strict_matcher = ClaimMatcher(config)
    claims = ["Aspirin inhibits the COX enzymes and reduces fever."]
    results = strict_matcher.match(claims, [aspirin_chunk])
    assert results[0].supported is False
    assert results[0].source_url is None
    assert results[0].source_chunk is None


@pytest.mark.semantic
def test_matcher_empty_claims_returns_empty_list(
    semantic_matcher: ClaimMatcher, aspirin_chunk: Chunk
) -> None:
    results = semantic_matcher.match([], [aspirin_chunk])
    assert results == []


@pytest.mark.semantic
def test_matcher_empty_chunks_preserves_claims_as_unsupported(
    semantic_matcher: ClaimMatcher,
) -> None:
    # Previously returned []: claims with no evidence were silently dropped,
    # which let the scorer report full compliance. They must be preserved.
    claims = ["Aspirin inhibits the COX enzymes and reduces fever."]
    results = semantic_matcher.match(claims, [])
    assert len(results) == 1
    assert results[0].text == claims[0]
    assert results[0].supported is False
    assert results[0].confidence == 0.0
    assert results[0].source_chunk is None
    assert results[0].source_url is None


# ---------------------------------------------------------------------------
# BM25 matcher tests
# ---------------------------------------------------------------------------


def test_bm25_matcher_returns_supported_true_above_threshold(
    bm25_matcher: ClaimMatcher, aspirin_chunk: Chunk
) -> None:
    claims = ["Aspirin inhibits the COX enzymes and reduces fever."]
    results = bm25_matcher.match(claims, [aspirin_chunk])
    assert len(results) == 1
    assert results[0].supported is True


def test_bm25_matcher_returns_supported_false_below_threshold(
    aspirin_chunk: Chunk, ibuprofen_chunk: Chunk
) -> None:
    """BM25 claims with no content-word overlap are unsupported (confidence=0.0).

    Non-positive raw scores are treated as no-match regardless of
    claim_threshold, so vocabulary-disjoint claims are unsupported.
    """
    config = Config(matcher="bm25", claim_threshold=0.5)
    strict_matcher = ClaimMatcher(config)
    # Claim vocabulary is entirely disjoint from both chunks → all BM25 scores 0
    claims = ["Quantum entanglement photon spin correlation measurement apparatus."]
    results = strict_matcher.match(claims, [aspirin_chunk, ibuprofen_chunk])
    assert len(results) == 1
    assert results[0].supported is False


def test_bm25_matcher_confidence_always_populated(aspirin_chunk: Chunk) -> None:
    config = Config(matcher="bm25", claim_threshold=1.0)
    strict_matcher = ClaimMatcher(config)
    claims = ["Aspirin inhibits the COX enzymes and reduces fever."]
    results = strict_matcher.match(claims, [aspirin_chunk])
    assert results[0].confidence is not None
    assert isinstance(results[0].confidence, float)
    assert 0.0 <= results[0].confidence <= 1.0


def test_bm25_matcher_source_url_populated_on_supported_claim(
    bm25_matcher: ClaimMatcher, aspirin_chunk: Chunk
) -> None:
    claims = ["Aspirin inhibits the COX enzymes and reduces fever."]
    results = bm25_matcher.match(claims, [aspirin_chunk])
    assert results[0].supported is True
    assert results[0].source_url == "https://pubmed.ncbi.nlm.nih.gov/12345"
    assert results[0].source_chunk == aspirin_chunk


def test_bm25_matcher_no_token_overlap_yields_zero_confidence(
    bm25_matcher: ClaimMatcher,
) -> None:
    """A claim with zero BM25 token overlap must get confidence=0.0, supported=False."""
    chunk = Chunk(
        content="Ibuprofen is a nonsteroidal anti-inflammatory drug.",
        source_url="https://cochrane.org/review/67890",
    )
    claims = ["Quantum entanglement photon spin correlation measurement."]
    results = bm25_matcher.match(claims, [chunk])
    assert results[0].supported is False
    assert results[0].confidence == pytest.approx(0.0)
    assert results[0].source_url is None


def test_bm25_matcher_selects_correct_chunk_from_multiple(
    bm25_matcher: ClaimMatcher, aspirin_chunk: Chunk, ibuprofen_chunk: Chunk
) -> None:
    """BM25 must pick the aspirin chunk for an aspirin claim, not the ibuprofen chunk."""
    claims = ["Aspirin inhibits the COX enzymes and reduces fever."]
    results = bm25_matcher.match(claims, [aspirin_chunk, ibuprofen_chunk])
    assert results[0].supported is True
    assert results[0].source_chunk == aspirin_chunk


def test_bm25_matcher_empty_claims_returns_empty_list(
    bm25_matcher: ClaimMatcher, aspirin_chunk: Chunk
) -> None:
    results = bm25_matcher.match([], [aspirin_chunk])
    assert results == []


def test_bm25_matcher_empty_chunks_preserves_claims_as_unsupported(
    bm25_matcher: ClaimMatcher,
) -> None:
    # Previously returned []: claims with no evidence were silently dropped,
    # which let the scorer report full compliance. They must be preserved.
    claims = ["Aspirin inhibits the COX enzymes and reduces fever."]
    results = bm25_matcher.match(claims, [])
    assert len(results) == 1
    assert results[0].text == claims[0]
    assert results[0].supported is False
    assert results[0].confidence == 0.0
    assert results[0].source_chunk is None
    assert results[0].source_url is None


# ---------------------------------------------------------------------------
# Default config and guard tests (strategy-agnostic)
# ---------------------------------------------------------------------------


def test_default_config_uses_bm25() -> None:
    """Config() must default to matcher='bm25' — zero cold start."""
    config = Config()
    assert config.matcher == "bm25"
    matcher = ClaimMatcher(config)
    chunk = Chunk(
        content="Aspirin reduces fever by inhibiting COX enzymes.",
        source_url="https://pubmed.ncbi.nlm.nih.gov/12345",
    )
    results = matcher.match(
        ["Aspirin inhibits the COX enzymes and reduces fever."], [chunk]
    )
    assert len(results) == 1


def test_matcher_raises_on_too_many_chunks() -> None:
    """Passing more than _MAX_CHUNKS chunks must raise ValueError."""
    matcher = ClaimMatcher(Config())
    oversized = [
        Chunk(content="text", source_url="https://example.com")
        for _ in range(_MAX_CHUNKS + 1)
    ]
    with pytest.raises(ValueError, match="chunk count"):
        matcher.match(["Some claim that is long enough to count."], oversized)


def test_matcher_raises_on_too_many_claims() -> None:
    """Passing more than _MAX_CLAIMS claims must raise ValueError."""
    matcher = ClaimMatcher(Config())
    chunk = Chunk(content="text", source_url="https://example.com")
    oversized_claims = [
        "This is a claim that is definitely longer than eight words."
    ] * (_MAX_CLAIMS + 1)
    with pytest.raises(ValueError, match="claim count"):
        matcher.match(oversized_claims, [chunk])


def test_semantic_matcher_raises_import_error_without_package(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ClaimMatcher(matcher='semantic') must raise ImportError when sentence-transformers is absent."""
    import dokis.core.matcher as matcher_module

    monkeypatch.setattr(
        matcher_module,
        "_get_sentence_transformer_class",
        lambda: None,
    )
    with pytest.raises(ImportError, match="sentence-transformers"):
        ClaimMatcher(Config(matcher="semantic"))


# ---------------------------------------------------------------------------
# BM25 floor and warning tests (FIX 1, 3, 5)
# ---------------------------------------------------------------------------


def test_bm25_matcher_rejects_stopword_only_overlap(
    bm25_matcher: ClaimMatcher,
) -> None:
    """A claim that shares only stopwords must not be supported."""
    chunk = Chunk(
        content="The quick brown fox jumps over the lazy dog.",
        source_url="https://example.com/fox",
    )
    # Claim shares only stopwords "the", "is", "a" with chunk.
    claim = ["The sky is a beautiful place to be in the world."]
    results = bm25_matcher.match(claim, [chunk])
    assert results[0].supported is False
    assert results[0].confidence == 0.0


def test_bm25_matcher_strong_overlap_still_supported(
    bm25_matcher: ClaimMatcher, aspirin_chunk: Chunk, ibuprofen_chunk: Chunk
) -> None:
    """A claim with strong content-word overlap must receive useful coverage.

    Two chunks are required so that IDF is non-trivial (terms appearing
    in only one document score higher than in a single-document corpus).
    """
    claims = ["Aspirin inhibits COX enzymes reducing fever in patients."]
    results = bm25_matcher.match(claims, [aspirin_chunk, ibuprofen_chunk])
    assert results[0].supported is True
    assert results[0].confidence > 0.0


def _default_floor_corpus(similar_corpus: bool) -> list[Chunk]:
    chunks = [
        Chunk(
            content="Aspirin reduces fever and inhibits COX enzymes.",
            source_url="https://example.com/aspirin",
        )
    ]
    if similar_corpus:
        chunks.extend(
            Chunk(
                content=f"Aspirin reduces fever, study {study_number} found.",
                source_url=f"https://example.com/study-{study_number}",
            )
            for study_number in range(1, 5)
        )
    return chunks


@pytest.mark.parametrize("similar_corpus", [False, True])
def test_bm25_default_raw_floor_allows_exact_match_in_small_or_uniform_corpus(
    similar_corpus: bool,
) -> None:
    """Corpus-size-dependent raw BM25 magnitudes must not reject exact matches."""
    matcher = ClaimMatcher(Config())
    result = matcher.match(
        ["Aspirin reduces fever."],
        _default_floor_corpus(similar_corpus),
    )[0]
    assert result.supported is True
    assert result.confidence == 1.0
    assert result.source_url is not None


@pytest.mark.parametrize("similar_corpus", [False, True])
@pytest.mark.parametrize(
    "claim",
    [
        "Bleach cures cancer.",
        "Aspirin cures cancer in humans.",
        "Aspirin does not reduce fever.",
        "It is what it is with the of.",
    ],
)
def test_bm25_default_raw_floor_still_rejects_unsupported_claims(
    similar_corpus: bool,
    claim: str,
) -> None:
    matcher = ClaimMatcher(Config())
    result = matcher.match([claim], _default_floor_corpus(similar_corpus))[0]
    assert result.supported is False
    assert result.source_chunk is None
    assert result.source_url is None


def test_bm25_min_raw_score_env_override(
    monkeypatch: pytest.MonkeyPatch, aspirin_chunk: Chunk
) -> None:
    """Setting DOKIS_MIN_BM25_RAW_SCORE=999 must block all matches."""
    monkeypatch.setenv("DOKIS_MIN_BM25_RAW_SCORE", "999")
    import importlib

    import dokis.core.matcher as m

    importlib.reload(m)
    matcher = m.ClaimMatcher(Config(matcher="bm25", claim_threshold=0.0))
    claims = ["Aspirin inhibits COX enzymes reducing fever in patients."]
    results = matcher.match(claims, [aspirin_chunk])
    assert results[0].supported is False
    assert results[0].confidence == 0.0
    # Reload with default to avoid polluting other tests.
    monkeypatch.delenv("DOKIS_MIN_BM25_RAW_SCORE")
    importlib.reload(m)


def test_bm25_high_threshold_logs_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """claim_threshold > 0.5 with bm25 must log a WARNING at init."""
    import logging

    with caplog.at_level(logging.WARNING, logger="dokis.core.matcher"):
        ClaimMatcher(Config(matcher="bm25", claim_threshold=0.72))
    assert any("claim_threshold" in r.message for r in caplog.records)


def test_bm25_matcher_warns_when_model_is_set(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Setting a custom model with bm25 matcher must log a WARNING."""
    import logging

    with caplog.at_level(logging.WARNING, logger="dokis.core.matcher"):
        ClaimMatcher(Config(matcher="bm25", model="paraphrase-MiniLM-L6-v2"))
    assert any("model" in r.message and "ignored" in r.message for r in caplog.records)


# ---------------------------------------------------------------------------
# BM25 index cache tests (FIX 3)
# ---------------------------------------------------------------------------


def test_bm25_index_is_cached_on_repeated_calls(
    bm25_matcher: ClaimMatcher, aspirin_chunk: Chunk
) -> None:
    """The BM25 index must be built once and reused on repeated calls
    with the same chunk set."""
    claims = ["Aspirin inhibits COX enzymes reducing fever in patients."]
    bm25_matcher.match(claims, [aspirin_chunk])
    cache_size_after_first = len(bm25_matcher._bm25_cache)
    bm25_matcher.match(claims, [aspirin_chunk])
    cache_size_after_second = len(bm25_matcher._bm25_cache)
    assert cache_size_after_first == 1
    assert cache_size_after_second == 1  # no new entry built


def test_bm25_index_rebuilds_for_different_chunk_sets(
    bm25_matcher: ClaimMatcher,
    aspirin_chunk: Chunk,
    ibuprofen_chunk: Chunk,
) -> None:
    """Different chunk sets must produce separate cache entries."""
    claims = ["Aspirin inhibits COX enzymes reducing fever in patients."]
    bm25_matcher.match(claims, [aspirin_chunk])
    bm25_matcher.match(claims, [ibuprofen_chunk])
    assert len(bm25_matcher._bm25_cache) == 2


def test_bm25_cache_evicts_oldest_when_full(
    aspirin_chunk: Chunk,
) -> None:
    """Cache must evict the oldest entry when _MAX_BM25_CACHE_SIZE is reached."""
    import dokis.core.matcher as m

    original = m._MAX_BM25_CACHE_SIZE
    m._MAX_BM25_CACHE_SIZE = 2
    try:
        matcher = ClaimMatcher(Config(matcher="bm25", claim_threshold=0.3))
        claims = ["Aspirin inhibits COX enzymes."]
        chunks_a = [
            Chunk(content="alpha content about aspirin", source_url="https://a.com")
        ]
        chunks_b = [
            Chunk(content="beta content about ibuprofen", source_url="https://b.com")
        ]
        chunks_c = [
            Chunk(content="gamma content about paracetamol", source_url="https://c.com")
        ]
        matcher.match(claims, chunks_a)
        matcher.match(claims, chunks_b)
        assert len(matcher._bm25_cache) == 2
        matcher.match(claims, chunks_c)
        # Still 2 entries — oldest was evicted to make room.
        assert len(matcher._bm25_cache) == 2
    finally:
        m._MAX_BM25_CACHE_SIZE = original


def test_matcher_cosine_similarity_matches_sklearn_output(
    aspirin_chunk: Chunk,
) -> None:
    """Inline numpy cosine similarity must match sklearn's output within 1e-6."""
    import numpy as np

    from dokis.core.matcher import _cosine_similarity

    rng = np.random.default_rng(42)
    a = rng.random((4, 16)).astype(np.float32)
    b = rng.random((3, 16)).astype(np.float32)
    got = _cosine_similarity(a, b)
    # Reference: manual numpy
    a_n = a / np.linalg.norm(a, axis=1, keepdims=True)
    b_n = b / np.linalg.norm(b, axis=1, keepdims=True)
    expected = (a_n @ b_n.T).astype(np.float64)
    np.testing.assert_allclose(got, expected, atol=1e-6)


# ---------------------------------------------------------------------------
# BM25 regression tests for caching, coverage confidence, and contradictions
# ---------------------------------------------------------------------------


def _provenance_chunks() -> list[Chunk]:
    return [
        Chunk(
            content=(
                "Aspirin reduces fever and inhibits COX enzymes in adult patients."
            ),
            source_url="https://example.com/aspirin",
        ),
        Chunk(
            content="Paris is the capital of France and hosts the Louvre museum.",
            source_url="https://example.com/paris",
        ),
        Chunk(
            content="Metformin lowers blood glucose in type 2 diabetes patients.",
            source_url="https://example.com/metformin",
        ),
    ]


def test_bm25_reordered_chunks_keep_correct_source_url() -> None:
    """Positions must be cached with the ordered corpus, not as a frozenset."""
    matcher = ClaimMatcher(Config(matcher="bm25", claim_threshold=0.3))
    chunks = _provenance_chunks()
    orders = [
        (0, 1, 2),
        (0, 2, 1),
        (1, 0, 2),
        (1, 2, 0),
        (2, 0, 1),
        (2, 1, 0),
    ]
    for order in orders:
        ordered = [chunks[index] for index in order]
        result = matcher.match(["Paris is the capital of France."], ordered)[0]
        assert result.supported is True
        assert result.source_url == "https://example.com/paris"
        assert result.source_chunk is not None
        assert result.source_chunk.content == chunks[1].content


def test_bm25_duplicate_chunks_do_not_crash_and_still_cite_correct_source() -> None:
    matcher = ClaimMatcher(Config(matcher="bm25", claim_threshold=0.3))
    aspirin, paris, _ = _provenance_chunks()
    first = matcher.match(["Paris is the capital of France."], [aspirin, paris])[0]
    second = matcher.match(
        ["Paris is the capital of France."],
        [aspirin, aspirin, paris],
    )[0]
    assert first.supported is True
    assert second.supported is True
    assert first.source_url == "https://example.com/paris"
    assert second.source_url == "https://example.com/paris"
    assert second.source_chunk == paris


def test_bm25_partly_covered_claim_respects_low_and_high_thresholds() -> None:
    claim = (
        "Paris is the capital of France and hosts the Louvre museum in the region."
    )
    chunks = _provenance_chunks()
    low = ClaimMatcher(Config(matcher="bm25", claim_threshold=0.5))
    high = ClaimMatcher(Config(matcher="bm25", claim_threshold=0.9))
    low_result = low.match([claim], chunks)[0]
    high_result = high.match([claim], chunks)[0]
    assert 0.0 < low_result.confidence < 1.0
    assert low_result.supported is True
    assert low_result.source_url == "https://example.com/paris"
    assert high_result.supported is False
    assert high_result.source_url is None


@pytest.mark.parametrize(
    "claim",
    [
        "Paris is the capital of Germany.",
        "The Louvre museum is located on Mars.",
        "Aspirin does not reduce fever in adult patients.",
        "Metformin lowers blood glucose in type 3 diabetes patients.",
    ],
)
def test_bm25_marks_shallow_contradictions_unsupported_even_at_low_threshold(
    claim: str,
) -> None:
    matcher = ClaimMatcher(Config(matcher="bm25", claim_threshold=0.2))
    result = matcher.match([claim], _provenance_chunks())[0]
    assert result.supported is False
    assert result.source_chunk is None
    assert result.source_url is None


@pytest.mark.parametrize(
    "claim,expected_url",
    [
        ("Paris is the capital of France.", "https://example.com/paris"),
        ("Aspirin reduced fever in patients.", "https://example.com/aspirin"),
    ],
)
def test_bm25_supports_exact_and_lightly_inflected_claims(
    claim: str,
    expected_url: str,
) -> None:
    matcher = ClaimMatcher(Config(matcher="bm25", claim_threshold=0.5))
    result = matcher.match([claim], _provenance_chunks())[0]
    assert result.supported is True
    assert result.source_url == expected_url


@pytest.mark.xfail(
    strict=True,
    reason=(
        "Antonym contradiction detection requires entailment or a lexicon; "
        "the deterministic BM25 matcher intentionally does not hardcode pairs."
    ),
)
def test_bm25_marks_antonym_contradiction_unsupported() -> None:
    matcher = ClaimMatcher(Config(matcher="bm25", claim_threshold=0.5))
    claim = "Metformin raises blood glucose in type 2 diabetes patients."
    result = matcher.match([claim], _provenance_chunks())[0]
    assert result.supported is False


def _two_topic_chunks() -> list[Chunk]:
    return [
        Chunk(
            content="Ada Lovelace wrote notes on the Analytical Engine.",
            source_url="https://a.com",
        ),
        Chunk(
            content="Charles Babbage designed the engine in 1837 in London.",
            source_url="https://b.com",
        ),
    ]


def test_bm25_names_and_numbers_may_come_from_another_chunk() -> None:
    claim = "Notes on the Analytical Engine by Lovelace followed Babbage in 1837."
    result = ClaimMatcher(Config()).match([claim], _two_topic_chunks())[0]
    assert result.supported


def test_bm25_name_missing_from_every_chunk_is_unsupported() -> None:
    claim = "Notes on the Analytical Engine were written by Turing."
    result = ClaimMatcher(Config()).match([claim], _two_topic_chunks())[0]
    assert not result.supported


def test_bm25_negation_in_loosely_related_sentence_is_not_a_contradiction() -> None:
    chunk = Chunk(
        content="The bridge opened to traffic in May but did not carry trains.",
        source_url="https://a.com",
    )
    claim = "The bridge opened to buses in May."
    assert ClaimMatcher(Config()).match([claim], [chunk])[0].supported

def _pricing_chunks() -> list[Chunk]:
    return [
        Chunk(
            content=(
                "The Pro plan costs $49 per month. "
                "Each extra seat costs $5 per month."
            ),
            source_url="https://pricing.example",
        ),
        Chunk(
            content="Customers may request a refund within 30 days of delivery.",
            source_url="https://refunds.example",
        ),
    ]


@pytest.mark.parametrize(
    "claim",
    [
        "The Pro plan costs $5 per month.",
        "Customers may request a refund within 14 days of delivery.",
        "Refunds are processed in two business days.",
    ],
)
def test_bm25_wrong_amount_is_unsupported(claim: str) -> None:
    result = ClaimMatcher(Config()).match([claim], _pricing_chunks())[0]
    assert not result.supported


@pytest.mark.parametrize(
    "claim",
    [
        "The Pro plan costs $49 per month.",
        "Extra seats cost $5 per month.",
        "Customers may request a refund within 30 days of delivery.",
    ],
)
def test_bm25_correct_amount_is_supported(claim: str) -> None:
    result = ClaimMatcher(Config()).match([claim], _pricing_chunks())[0]
    assert result.supported


@pytest.mark.xfail(strict=True, reason="Mixing up two subjects needs entailment")
def test_bm25_fact_about_another_subject_is_unsupported() -> None:
    chunk = Chunk(
        content=(
            "Enterprise customers get 24/7 phone support. "
            "Premium customers get email support."
        ),
        source_url="https://support.example",
    )
    claim = "Premium customers get 24/7 phone support."
    assert not ClaimMatcher(Config()).match([claim], [chunk])[0].supported
