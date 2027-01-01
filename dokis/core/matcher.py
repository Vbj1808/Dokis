"""Claim matcher - BM25 and semantic grounding of claims against chunks."""

from __future__ import annotations

import logging
import math
import os
import re
from collections import Counter
from typing import Any

import numpy as np
import numpy.typing as npt

from dokis.config import Config
from dokis.models import Chunk, Claim, Rejection, RejectionCode

try:
    import bm25s

    _BM25_AVAILABLE: bool = True
except ImportError:
    _BM25_AVAILABLE = False


logger = logging.getLogger(__name__)


def _get_sentence_transformer_class() -> Any | None:
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        return None
    return SentenceTransformer


# Upper bounds on input sizes to prevent large matrix allocations from
# exhausting memory. Configurable via environment variables for power users.
_MAX_CHUNKS: int = int(os.environ.get("DOKIS_MAX_CHUNKS", 2_000))
_MAX_CLAIMS: int = int(os.environ.get("DOKIS_MAX_CLAIMS", 500))

# Optional minimum raw BM25 score the best-matching chunk must achieve before
# it is considered a candidate. Raw BM25 magnitudes depend on corpus size and
# term rarity, so the default is zero: every positive score reaches coverage
# evaluation, while non-positive scores remain no-matches. The environment
# variable is an escape hatch for deployments that need a stricter floor.
_MIN_BM25_RAW_SCORE: float = float(os.environ.get("DOKIS_MIN_BM25_RAW_SCORE", "0.0"))

# Maximum number of distinct chunk sequences to cache BM25 indexes for.
# Oldest entry is evicted when the limit is reached.
# Overridable via env var for servers with many distinct chunk sets.
_MAX_BM25_CACHE_SIZE: int = int(os.environ.get("DOKIS_MAX_BM25_CACHE_SIZE", "32"))

_WORD = re.compile(r"\b[A-Za-z][A-Za-z0-9_-]*\b")
_LOWER_WORD = re.compile(r"\b[a-z]+(?:'[a-z]+)?\b")
_NUMBER = re.compile(r"(?<![\w.])\d+(?:,\d{3})*(?:\.\d+)?%?(?!\w)")
# "one" is left out because it is usually a pronoun, not a quantity.
_NUMBER_WORDS = {
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
    "eleven": "11",
    "twelve": "12",
}
_NUMBER_WORD = re.compile(rf"\b(?:{'|'.join(_NUMBER_WORDS)})\b", re.IGNORECASE)
_DECIMAL = r"(\d+(?:,\d{3})*(?:\.\d+)?)"
# Amounts are compared only with amounts of the same kind.
_AMOUNT_PATTERNS = (
    re.compile(rf"([$€£])\s?{_DECIMAL}"),
    re.compile(rf"{_DECIMAL}\s?(%|percent\b)", re.IGNORECASE),
    re.compile(rf"{_DECIMAL}[\s-](minute|hour|day|week|month|year)s?\b", re.IGNORECASE),
)
# Share of the claim's other words the closest sentence must cover before a
# different amount in it counts as a contradiction.
_AMOUNT_MIN_COVERAGE = 0.7
_NEGATION_WORDS = {
    "cannot",
    "never",
    "neither",
    "no",
    "nor",
    "not",
    "without",
}
# Share of the claim the closest sentence must cover before a negation
# difference counts as a contradiction.
_NEGATION_MIN_COVERAGE = 0.8
_NEGATION_CONTRACTIONS = {
    "ain't",
    "aren't",
    "can't",
    "couldn't",
    "didn't",
    "doesn't",
    "don't",
    "hadn't",
    "hasn't",
    "haven't",
    "isn't",
    "mustn't",
    "needn't",
    "shan't",
    "shouldn't",
    "wasn't",
    "weren't",
    "won't",
    "wouldn't",
}


def _cosine_similarity(
    a: npt.NDArray[np.float64], b: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Compute cosine similarity matrix between row-vectors in a and b.

    Args:
        a: Array of shape (m, d).
        b: Array of shape (n, d).

    Returns:
        Similarity matrix of shape (m, n) with values in [-1.0, 1.0].
    """
    a_norm = a / np.linalg.norm(a, axis=1, keepdims=True)
    b_norm = b / np.linalg.norm(b, axis=1, keepdims=True)
    return (a_norm @ b_norm.T).astype(np.float64)  # type: ignore[no-any-return]


def _unsupported_claim(text: str) -> Claim:
    return Claim(
        text=text,
        supported=False,
        confidence=0.0,
        source_chunk=None,
        source_url=None,
        rejections=[
            Rejection(
                code=RejectionCode.NO_EVIDENCE,
                message="No usable sources were available to check this claim.",
            )
        ],
    )


# Compact English stopword set used only for confidence coverage. BM25 itself
# continues to use bm25s' built-in stopword handling; negation is checked
# separately before these terms are removed.
_STOPWORDS = {
    "a",
    "about",
    "above",
    "after",
    "again",
    "against",
    "all",
    "am",
    "an",
    "and",
    "any",
    "are",
    "as",
    "at",
    "be",
    "because",
    "been",
    "before",
    "being",
    "below",
    "between",
    "both",
    "but",
    "by",
    "can",
    "could",
    "did",
    "do",
    "does",
    "doing",
    "down",
    "during",
    "each",
    "few",
    "for",
    "from",
    "further",
    "had",
    "has",
    "have",
    "having",
    "he",
    "her",
    "here",
    "hers",
    "herself",
    "him",
    "himself",
    "his",
    "how",
    "i",
    "if",
    "in",
    "into",
    "is",
    "it",
    "its",
    "itself",
    "just",
    "me",
    "more",
    "most",
    "my",
    "myself",
    "no",
    "nor",
    "not",
    "now",
    "of",
    "off",
    "on",
    "once",
    "only",
    "or",
    "other",
    "our",
    "ours",
    "ourselves",
    "out",
    "over",
    "own",
    "same",
    "she",
    "should",
    "so",
    "some",
    "such",
    "than",
    "that",
    "the",
    "their",
    "theirs",
    "them",
    "themselves",
    "then",
    "there",
    "these",
    "they",
    "this",
    "those",
    "through",
    "to",
    "too",
    "under",
    "until",
    "up",
    "very",
    "was",
    "we",
    "were",
    "what",
    "when",
    "where",
    "which",
    "while",
    "who",
    "whom",
    "why",
    "will",
    "with",
    "you",
    "your",
    "yours",
    "yourself",
    "yourselves",
}


def _light_stem(token: str) -> str:
    """Return a conservative English stem for coverage comparison.

    This is intentionally much lighter than a Porter stemmer: it normalises
    common plural, ``-ed``, and ``-ing`` inflections so forms such as
    ``reduce``/``reduced``/``reduces`` compare equal without conflating
    unrelated words.
    """
    word = token.lower().strip("_")
    if len(word) <= 3:
        return word

    if len(word) > 4 and word.endswith("ies"):
        stem = f"{word[:-3]}y"
    elif len(word) > 5 and word.endswith("ing"):
        stem = word[:-3]
        if len(stem) > 3 and stem[-1] == stem[-2] and stem[-1] not in "aeiou":
            stem = stem[:-1]
    elif len(word) > 4 and word.endswith("ed"):
        stem = word[:-2]
        if len(stem) > 3 and stem[-1] == stem[-2] and stem[-1] not in "aeiou":
            stem = stem[:-1]
    elif len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        stem = word[:-1]
    else:
        stem = word

    # Normalising a terminal silent "e" makes reduce/reduced/reduces and
    # raise/raising/raises share the same stem without suffix-strip recursion.
    if len(stem) > 4 and stem.endswith("e"):
        stem = stem[:-1]
    return stem


def _content_terms(text: str) -> set[str]:
    """Return unique stemmed content terms with stopwords removed."""
    terms: set[str] = set()
    for match in re.finditer(r"(?u)\b\w\w+\b", text.lower()):
        token = match.group(0)
        if token in _STOPWORDS:
            continue
        stem = _light_stem(token)
        if stem:
            terms.add(stem)
    return terms


def _idf_weight(
    term: str,
    document_frequencies: Counter[str],
    corpus_size: int,
) -> float:
    """Return a positive BM25-style inverse-document-frequency weight."""
    document_frequency = document_frequencies.get(term, 0)
    numerator = corpus_size - document_frequency + 0.5
    denominator = document_frequency + 0.5
    return math.log(1.0 + numerator / denominator)


def _coverage_confidence(
    claim_text: str,
    chunk_text: str,
    document_frequencies: Counter[str],
    corpus_size: int,
) -> float:
    """Return the IDF-weighted share of claim terms present in chunk_text."""
    claim_terms = _content_terms(claim_text)
    if not claim_terms:
        return 0.0
    chunk_terms = _content_terms(chunk_text)
    total_weight = sum(
        _idf_weight(term, document_frequencies, corpus_size) for term in claim_terms
    )
    if total_weight <= 0.0:
        return 0.0
    matched_weight = sum(
        _idf_weight(term, document_frequencies, corpus_size)
        for term in claim_terms
        if term in chunk_terms
    )
    return max(0.0, min(1.0, matched_weight / total_weight))


def _normalise_number(token: str) -> str:
    value = token.replace(",", "")
    suffix = "%" if value.endswith("%") else ""
    if suffix:
        value = value[:-1]
    if "." in value:
        value = value.rstrip("0").rstrip(".")
    return f"{value}{suffix}"


def _numbers(text: str) -> set[str]:
    numbers = {_normalise_number(match.group(0)) for match in _NUMBER.finditer(text)}
    words = {_NUMBER_WORDS[word.lower()] for word in _NUMBER_WORD.findall(text)}
    return numbers | words


def _amount_key(match: re.Match[str]) -> tuple[str, ...]:
    return tuple(
        _normalise_number(part) if part[0].isdigit() else part.lower()
        for part in match.groups()
    )


def _amount_matches(
    pattern: re.Pattern[str], text: str
) -> list[tuple[tuple[str, ...], str]]:
    """Return normalised amount keys with their exact written forms."""
    return [(_amount_key(match), match.group(0)) for match in pattern.finditer(text)]


def _amounts(pattern: re.Pattern[str], text: str) -> set[tuple[str, ...]]:
    return {key for key, _written in _amount_matches(pattern, text)}


def _unique_written(values: list[str]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        if value not in seen:
            seen.add(value)
            result.append(value)
    return result


def _amount_conflict_values(
    claim_text: str, sentence: str
) -> tuple[list[str], list[str]]:
    """Return exact written amounts involved in a same-kind conflict."""
    claim_values: list[str] = []
    source_values: list[str] = []
    for pattern in _AMOUNT_PATTERNS:
        claimed_matches = _amount_matches(pattern, claim_text)
        stated_matches = _amount_matches(pattern, sentence)
        claimed = {key for key, _written in claimed_matches}
        stated = {key for key, _written in stated_matches}
        missing = claimed - stated
        if not (claimed and stated and missing):
            continue
        claim_values.extend(
            written for key, written in claimed_matches if key in missing
        )
        source_values.extend(written for _key, written in stated_matches)
    return _unique_written(claim_values), _unique_written(source_values)


def _has_amount_conflict(claim_text: str, sentence: str) -> bool:
    """Return whether the sentence gives a different amount of the same kind."""
    claim_values, _source_values = _amount_conflict_values(claim_text, sentence)
    return bool(claim_values)


def _number_tokens(text: str) -> list[tuple[str, str]]:
    """Return ``(normalised, exactly-written)`` number tokens in text order."""
    matches: list[tuple[int, str, str]] = []
    for match in _NUMBER.finditer(text):
        written = match.group(0)
        matches.append((match.start(), _normalise_number(written), written))
    for match in _NUMBER_WORD.finditer(text):
        written = match.group(0)
        matches.append((match.start(), _NUMBER_WORDS[written.lower()], written))
    matches.sort(key=lambda item: item[0])

    result: list[tuple[str, str]] = []
    seen: set[str] = set()
    for _start, normalised, written in matches:
        if normalised not in seen:
            seen.add(normalised)
            result.append((normalised, written))
    return result


def _capitalised_name_tokens(text: str) -> list[tuple[str, str]]:
    """Return ``(normalised, exactly-written)`` capitalised names in order."""
    result: list[tuple[str, str]] = []
    seen: set[str] = set()
    words = list(_WORD.finditer(text))
    for index, match in enumerate(words):
        written = match.group(0)
        if index == 0 or len(written) <= 1 or not written[0].isupper():
            continue
        normalised = written.lower()
        if normalised not in seen:
            seen.add(normalised)
            result.append((normalised, written))
    return result


def _capitalised_names(text: str) -> set[str]:
    """Return capitalised names after the first word, case-normalised."""
    return {normalised for normalised, _written in _capitalised_name_tokens(text)}


def _content_word_tokens(text: str) -> list[tuple[str, str]]:
    """Return ``(stem, exactly-written)`` non-stopword content tokens."""
    result: list[tuple[str, str]] = []
    seen: set[str] = set()
    for match in re.finditer(r"(?u)\b\w\w+\b", text):
        written = match.group(0)
        lower = written.lower()
        if lower in _STOPWORDS:
            continue
        stem = _light_stem(lower)
        if stem and stem not in seen:
            seen.add(stem)
            result.append((stem, written))
    return result


def _missing_content_words(claim_text: str, chunk_text: str) -> list[str]:
    """Return exact written claim content words absent from chunk_text."""
    chunk_terms = _content_terms(chunk_text)
    return [
        written
        for stem, written in _content_word_tokens(claim_text)
        if stem not in chunk_terms
    ]


def _format_value_list(values: list[str]) -> str:
    if len(values) == 1:
        return values[0]
    if len(values) == 2:
        return f"{values[0]} and {values[1]}"
    return f"{', '.join(values[:-1])}, and {values[-1]}"


def _negation_tokens(text: str) -> list[str]:
    """Return exactly-written negation words and contractions in text order."""
    result: list[str] = []
    seen: set[str] = set()
    for match in re.finditer(r"\b[A-Za-z]+(?:['’][A-Za-z]+)?\b", text):
        written = match.group(0)
        normalised = written.lower().replace("’", "'")
        is_negation = normalised in (_NEGATION_WORDS | _NEGATION_CONTRACTIONS)
        is_negation = is_negation or bool(
            re.fullmatch(r"[a-z]+n['’]t", normalised)
        )
        if is_negation and normalised not in seen:
            seen.add(normalised)
            result.append(written)
    return result


def _chunk_words(text: str) -> set[str]:
    return {word.lower() for word in _WORD.findall(text)}


def _split_chunk_sentences(text: str) -> list[str]:
    sentences = [part.strip() for part in re.split(r"(?<=[.!?])\s+", text.strip())]
    return [sentence for sentence in sentences if sentence] or [text]


def _closest_chunk_sentence(
    claim_terms: set[str],
    chunk_text: str,
    document_frequencies: Counter[str],
    corpus_size: int,
) -> str:
    """Return the chunk sentence with the largest IDF-weighted claim overlap."""
    best_sentence = chunk_text
    best_weight = -1.0
    for sentence in _split_chunk_sentences(chunk_text):
        sentence_terms = _content_terms(sentence)
        weight = sum(
            _idf_weight(term, document_frequencies, corpus_size)
            for term in claim_terms
            if term in sentence_terms
        )
        if weight > best_weight:
            best_weight = weight
            best_sentence = sentence
    return best_sentence


def _is_negated(text: str) -> bool:
    lower = text.lower().replace("’", "'")
    words = set(_LOWER_WORD.findall(lower))
    if words & (_NEGATION_WORDS | _NEGATION_CONTRACTIONS):
        return True
    return bool(re.search(r"\b\w+n['’]t\b", lower))


def _lexical_contradiction_rejections(
    claim_text: str,
    chunk_text: str,
    corpus_numbers: set[str],
    corpus_words: set[str],
    document_frequencies: Counter[str],
    corpus_size: int,
) -> list[Rejection]:
    """Explain every applicable shallow lexical contradiction.

    The checks and thresholds are identical to the previous boolean guard:
    numbers and names are looked up across every supplied chunk, amounts are
    compared within the closest sentence for non-number terms, and negation is
    compared only when the closest sentence covers nearly all of the claim.
    This function only adds explanations; it does not change any decision.

    This remains a conservative lexical guard, not an entailment model. It does
    not attempt synonym or antonym detection.
    """
    rejections: list[Rejection] = []

    missing_numbers = [
        written
        for normalised, written in _number_tokens(claim_text)
        if normalised not in corpus_numbers
    ]
    if missing_numbers:
        values = _format_value_list(missing_numbers)
        if len(missing_numbers) == 1:
            message = f"The claim says {values}, but no source contains that number."
        else:
            message = f"The claim says {values}, but no source contains those numbers."
        rejections.append(
            Rejection(
                code=RejectionCode.NUMBER_MISSING,
                claim_values=missing_numbers,
                message=message,
            )
        )

    missing_names = [
        written
        for normalised, written in _capitalised_name_tokens(claim_text)
        if normalised not in corpus_words
    ]
    if missing_names:
        values = _format_value_list(missing_names)
        if len(missing_names) == 1:
            message = f"The claim says {values}, but no source contains that name."
        else:
            message = f"The claim says {values}, but no source contains those names."
        rejections.append(
            Rejection(
                code=RejectionCode.NAME_MISSING,
                claim_values=missing_names,
                message=message,
            )
        )

    # Numbers are left out here so that a wrong amount cannot pull the claim
    # towards an unrelated sentence that happens to contain it.
    worded_terms = {term for term in _content_terms(claim_text) if not term.isdigit()}
    amount_sentence = _closest_chunk_sentence(
        worded_terms, chunk_text, document_frequencies, corpus_size
    )
    amount_coverage = _coverage_confidence(
        " ".join(sorted(worded_terms)),
        amount_sentence,
        document_frequencies,
        corpus_size,
    )
    if amount_coverage >= _AMOUNT_MIN_COVERAGE and _has_amount_conflict(
        claim_text, amount_sentence
    ):
        claim_amounts, source_amounts = _amount_conflict_values(
            claim_text, amount_sentence
        )
        rejections.append(
            Rejection(
                code=RejectionCode.AMOUNT_CONFLICT,
                claim_values=claim_amounts,
                source_values=source_amounts,
                message=(
                    f"The claim says {_format_value_list(claim_amounts)}, but the "
                    "closest source sentence says "
                    f"{_format_value_list(source_amounts)}."
                ),
            )
        )

    closest_sentence = _closest_chunk_sentence(
        _content_terms(claim_text),
        chunk_text,
        document_frequencies,
        corpus_size,
    )
    claim_negated = _is_negated(claim_text)
    sentence_negated = _is_negated(closest_sentence)
    if claim_negated != sentence_negated:
        sentence_coverage = _coverage_confidence(
            claim_text, closest_sentence, document_frequencies, corpus_size
        )
        if sentence_coverage >= _NEGATION_MIN_COVERAGE:
            if claim_negated:
                message = (
                    "The claim is negated, but the closest source sentence is not."
                )
            else:
                message = (
                    "The claim is not negated, but the closest source sentence is."
                )
            rejections.append(
                Rejection(
                    code=RejectionCode.NEGATION_MISMATCH,
                    claim_values=_negation_tokens(claim_text),
                    source_values=_negation_tokens(closest_sentence),
                    message=message,
                )
            )

    return rejections


class ClaimMatcher:
    """Matches atomic claim strings to their most likely source chunk.

    Supports two strategies controlled by ``config.matcher``:

    - ``"bm25"`` (default): BM25 lexical ranking via bm25s. Zero cold start,
      zero model download. Confidence is the IDF-weighted share of stemmed,
      non-stopword claim terms present in the top-ranked chunk.
    - ``"semantic"``: SentenceTransformer dense cosine similarity. Loads the
      model once at construction time. Requires ``pip install dokis[semantic]``.

    Args:
        config: Runtime configuration. Controls which strategy is used and,
            for the semantic path, which model to load.

    Raises:
        ImportError: If ``matcher="semantic"`` is requested but
            ``sentence-transformers`` is not installed.
        ImportError: If ``matcher="bm25"`` is requested but ``bm25s`` is not
            installed (unlikely - bm25s is a core dependency).
    """

    def __init__(self, config: Config) -> None:
        self._config = config
        # SentenceTransformer when matcher="semantic", None otherwise.
        self._model: Any = None
        # BM25 index cache: ordered chunk-content tuple → bm25s.BM25 instance.
        # Order and duplicates are significant because retrieval positions are
        # mapped back to the caller-supplied chunks list.
        self._bm25_cache: dict[tuple[str, ...], Any] = {}

        if config.matcher == "semantic":
            sentence_transformer_cls = _get_sentence_transformer_class()
            if sentence_transformer_cls is None:
                raise ImportError(
                    "matcher='semantic' requires sentence-transformers. "
                    "Install it with: pip install dokis[semantic]"
                )
            self._model = sentence_transformer_cls(config.model)
        elif config.matcher == "bm25":
            if not _BM25_AVAILABLE:
                raise ImportError(
                    "matcher='bm25' requires bm25s. "
                    "Install it with: pip install dokis  # bm25s is a core dep"
                )
            if config.claim_threshold > 0.5:
                logger.warning(
                    "Dokis: claim_threshold=%.2f with matcher='bm25'. BM25 "
                    "confidence is IDF-weighted claim-term coverage, not "
                    "geometric similarity. Values above 0.5 may reject "
                    "paraphrased or partly overlapping claims. Consider "
                    "0.2–0.5 for BM25 or switch to matcher='semantic' for "
                    "geometric thresholds.",
                    config.claim_threshold,
                )
            if config.model != "all-MiniLM-L6-v2":
                logger.warning(
                    "Dokis: config.model=%r is ignored when matcher='bm25'. "
                    "The model field only applies to matcher='semantic'.",
                    config.model,
                )

    def match(self, claims: list[str], chunks: list[Chunk]) -> list[Claim]:
        """Match each claim to its best-scoring chunk.

        Dispatches to the BM25 or semantic (SentenceTransformer) strategy
        based on config.matcher. Both strategies return Claim objects in the
        same order as the input claims list.

        Args:
            claims: Atomic claim strings from ClaimExtractor.
            chunks: Retrieved chunks to match against.

        Returns:
            A Claim for every input claim string, in the same order.
            Returns an empty list only when ``claims`` is empty. When
            ``chunks`` is empty every claim is preserved as unsupported
            (``supported=False``, ``confidence=0.0``, no source) - claims
            with no evidence are never dropped.
        """
        if not claims:
            return []
        if len(chunks) > _MAX_CHUNKS:
            raise ValueError(
                f"Dokis: chunk count {len(chunks)} exceeds _MAX_CHUNKS "
                f"({_MAX_CHUNKS}). Pass a pre-filtered list or raise "
                "DOKIS_MAX_CHUNKS to override."
            )
        if len(claims) > _MAX_CLAIMS:
            raise ValueError(
                f"Dokis: claim count {len(claims)} exceeds _MAX_CLAIMS "
                f"({_MAX_CLAIMS}). Truncate the response or raise "
                "DOKIS_MAX_CLAIMS to override."
            )
        if not chunks:
            logger.warning(
                "Dokis: %d claim(s) extracted but no chunks were supplied. "
                "Marking all claims as unsupported (no evidence).",
                len(claims),
            )
            return [_unsupported_claim(text) for text in claims]
        if self._config.matcher == "semantic":
            return self._match_semantic(claims, chunks)
        return self._match_bm25(claims, chunks)

    def _get_bm25_index(self, chunk_texts: list[str]) -> Any:  # returns bm25s.BM25
        """Return a cached BM25 index for chunk_texts, building if needed.

        The cache key is the ordered tuple of chunk text strings. Order and
        duplicate entries are significant because retrieved document positions
        are mapped back into the caller-supplied ``chunks`` list.

        Args:
            chunk_texts: The content strings of the chunks to index.

        Returns:
            A bm25s.BM25 instance indexed on chunk_texts.
        """
        cache_key: tuple[str, ...] = tuple(chunk_texts)
        if cache_key not in self._bm25_cache:
            if len(self._bm25_cache) >= _MAX_BM25_CACHE_SIZE:
                # Evict the oldest entry (insertion-order dict, Python 3.7+).
                oldest = next(iter(self._bm25_cache))
                del self._bm25_cache[oldest]
            corpus_tokens = bm25s.tokenize(
                chunk_texts,
                stopwords="en",
                show_progress=False,
            )
            retriever = bm25s.BM25()
            retriever.index(corpus_tokens, show_progress=False)
            self._bm25_cache[cache_key] = retriever
        return self._bm25_cache[cache_key]

    def _match_bm25(self, claims: list[str], chunks: list[Chunk]) -> list[Claim]:
        """Match claims to chunks using BM25 lexical ranking.

        BM25 is used only to rank chunks. When the best raw BM25 score is
        positive and clears ``_MIN_BM25_RAW_SCORE`` (default 0.0), confidence
        is the IDF-weighted share of unique stemmed, non-stopword claim terms
        present in that top-ranked chunk. Non-positive scores, or scores below
        a configured positive floor, make the claim unsupported with
        confidence=0.0. Shallow number/name mismatches and negation
        disagreement also make a claim unsupported.

        Args:
            claims: Atomic claim strings.
            chunks: Chunks to index and search.

        Returns:
            One Claim per input claim, in the same order.
        """
        chunk_texts = [c.content for c in chunks]
        retriever = self._get_bm25_index(chunk_texts)
        corpus_numbers = set().union(*(_numbers(text) for text in chunk_texts))
        corpus_words = set().union(*(_chunk_words(text) for text in chunk_texts))
        chunk_term_sets = [_content_terms(text) for text in chunk_texts]
        document_frequencies: Counter[str] = Counter()
        for terms in chunk_term_sets:
            document_frequencies.update(terms)

        result: list[Claim] = []
        threshold = self._config.claim_threshold

        for claim_text in claims:
            query_tokens = bm25s.tokenize(
                claim_text,
                stopwords="en",
                show_progress=False,
            )
            # Retrieve all chunks ranked by score (descending).
            # doc_indices[0]: original corpus indices in ranked order.
            # scores[0]: corresponding BM25 scores.
            doc_indices, scores = retriever.retrieve(
                query_tokens,
                k=len(chunks),
                show_progress=False,
            )
            scores_1d: npt.NDArray[np.float64] = np.asarray(scores[0], dtype=np.float64)
            indices_1d: npt.NDArray[np.int64] = np.asarray(
                doc_indices[0], dtype=np.int64
            )

            max_score = float(np.max(scores_1d)) if scores_1d.size > 0 else 0.0

            if max_score <= 0.0 or max_score < _MIN_BM25_RAW_SCORE:
                # No positive lexical match, or a score below the optional raw
                # floor. Treat as unsupported regardless of claim_threshold.
                if max_score <= 0.0:
                    message = (
                        "The claim has no words in common with any source."
                    )
                else:
                    message = (
                        "The strongest lexical match is below the configured minimum "
                        "raw BM25 score."
                    )
                result.append(
                    Claim(
                        text=claim_text,
                        supported=False,
                        confidence=0.0,
                        source_chunk=None,
                        source_url=None,
                        rejections=[
                            Rejection(
                                code=RejectionCode.NO_OVERLAP,
                                message=message,
                            )
                        ],
                    )
                )
                continue

            best_rank = int(np.argmax(scores_1d))
            best_orig_idx = int(indices_1d[best_rank])  # original chunk index
            candidate_chunk = chunks[best_orig_idx]
            coverage = _coverage_confidence(
                claim_text,
                candidate_chunk.content,
                document_frequencies,
                len(chunks),
            )
            contradiction_rejections = _lexical_contradiction_rejections(
                claim_text,
                candidate_chunk.content,
                corpus_numbers,
                corpus_words,
                document_frequencies,
                len(chunks),
            )

            rejections: list[Rejection] = []
            if coverage < threshold:
                rejections.append(
                    Rejection(
                        code=RejectionCode.LOW_COVERAGE,
                        claim_values=_missing_content_words(
                            claim_text, candidate_chunk.content
                        ),
                        message=(
                            "The claim's weighted content-word coverage is "
                            f"{coverage:.2f}, below the threshold of {threshold:.2f}."
                        ),
                    )
                )
            rejections.extend(contradiction_rejections)

            closest_sentence = _closest_chunk_sentence(
                _content_terms(claim_text),
                candidate_chunk.content,
                document_frequencies,
                len(chunks),
            )
            if any(
                rejection.code is RejectionCode.AMOUNT_CONFLICT
                for rejection in contradiction_rejections
            ):
                worded_terms = {
                    term for term in _content_terms(claim_text) if not term.isdigit()
                }
                closest_sentence = _closest_chunk_sentence(
                    worded_terms,
                    candidate_chunk.content,
                    document_frequencies,
                    len(chunks),
                )

            supported = coverage >= threshold and not contradiction_rejections
            best_chunk = candidate_chunk if supported else None
            result.append(
                Claim(
                    text=claim_text,
                    supported=supported,
                    confidence=coverage,
                    source_chunk=best_chunk,
                    source_url=best_chunk.source_url if best_chunk else None,
                    rejections=rejections,
                    closest_sentence=closest_sentence,
                    closest_source_url=candidate_chunk.source_url,
                )
            )

        return result

    def _match_semantic(self, claims: list[str], chunks: list[Chunk]) -> list[Claim]:
        """Match claims to chunks using SentenceTransformer cosine similarity.

        Batch-encodes claims and chunks into dense vectors, computes a full
        (n_claims × n_chunks) cosine similarity matrix, and picks the
        best-scoring chunk per claim.

        Args:
            claims: Atomic claim strings.
            chunks: Chunks to encode and match against.

        Returns:
            One Claim per input claim, in the same order.
        """
        chunk_texts = [c.content for c in chunks]
        claim_embeddings: npt.NDArray[np.float64] = np.array(
            self._model.encode(claims, convert_to_numpy=True)
        )
        chunk_embeddings: npt.NDArray[np.float64] = np.array(
            self._model.encode(chunk_texts, convert_to_numpy=True)
        )
        sim_matrix: npt.NDArray[np.float64] = _cosine_similarity(
            claim_embeddings, chunk_embeddings
        )
        result: list[Claim] = []
        threshold = self._config.claim_threshold
        for i, text in enumerate(claims):
            best_idx = int(np.argmax(sim_matrix[i]))
            best_score = float(sim_matrix[i, best_idx])
            supported = best_score >= threshold
            best_chunk = chunks[best_idx] if supported else None
            rejections = (
                []
                if supported
                else [
                    Rejection(
                        code=RejectionCode.LOW_SIMILARITY,
                        message=(
                            "The closest source similarity is "
                            f"{best_score:.2f}, below the threshold of {threshold:.2f}."
                        ),
                    )
                ]
            )
            result.append(
                Claim(
                    text=text,
                    supported=supported,
                    confidence=best_score,
                    source_chunk=best_chunk,
                    source_url=best_chunk.source_url if best_chunk else None,
                    rejections=rejections,
                    closest_source_url=chunks[best_idx].source_url,
                )
            )
        return result
