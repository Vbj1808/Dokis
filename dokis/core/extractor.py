"""Claim extractor - splits an LLM response into atomic claim sentences."""

from __future__ import annotations

import contextlib
import logging
import re as _re
from dataclasses import dataclass

# nltk is an optional dependency (pip install dokis[nltk]).
# The module-level import is guarded so that the package loads cleanly when
# nltk is not installed. _ensure_punkt_tab() raises ImportError with a clear
# message if extractor="nltk" is requested without nltk present.
with contextlib.suppress(ImportError):
    import nltk  # type: ignore[import-untyped]

from dokis.config import Config
from dokis.models import SkippedSentence

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ExtractedClaim:
    """Internal detailed extraction record.

    ``extractor="claimify"`` is deterministic and English-oriented in v2. Its
    keep-by-default non-claim filtering, verb-guided compound splitting, and
    list handling are English-specific. Non-English users should use
    ``regex``, ``nltk``, or a custom ``llm_fn`` for now.
    """

    text: str
    source_sentence: str
    extraction_method: str
    flags: tuple[str, ...] = ()


# Minimum word count used by the legacy regex, nltk, and llm extraction paths.
# The default claimify path has its own keep-by-default non-claim filtering.
_MIN_WORDS = 8

# Prompt template used when extractor="llm". The user-supplied llm_fn must
# return a newline-separated list of atomic claims extracted from the response.
_LLM_PROMPT_TEMPLATE = (
    "Extract every atomic factual claim from the following text as a "
    "newline-separated list. Output one claim per line. Do not include "
    "bullet points, numbering, or any other formatting.\n\nText:\n{response}"
)

# Regex sentence boundary pattern used by the legacy "regex" extractor path
# and as a sentence splitter inside the deterministic "claimify" pipeline.
# Matches sentence boundaries while avoiding:
# - Common abbreviations (Dr., Mr., Ms., etc.): [A-Z][a-z]\. lookbehind
# - Single letter initials (J. Smith): \s[A-Z]\. lookbehind
# - Numbered items (Fig. 3): not followed by a digit
# - Decimal numbers (3.14, pH 7.4): protected naturally - the digit after
#   the decimal point means \s+ cannot match at that position.
# All lookbehinds are fixed-width for Python re compatibility.
_SENTENCE_SPLIT = _re.compile(
    r"(?<![A-Z][a-z]\.)"  # not preceded by Uppercase+lowercase+period (Dr., Mr., etc.)
    r"(?<!\s[A-Z]\.)"  # not preceded by whitespace+Uppercase+period (J. initial)
    r"(?<=[.?!])"  # must follow sentence-ending punctuation
    r"(?!\d)"  # not followed by a digit
    r"\s+"
)
_ABBREVIATION_DOT = "<DOKIS_DOT>"
_COMMON_ABBREVIATIONS = (
    "Dr.",
    "Fig.",
    "Mr.",
    "Mrs.",
    "Ms.",
    "Prof.",
    "Sr.",
    "St.",
    "e.g.",
    "i.e.",
    "vs.",
)

_TERMINAL_PUNCTUATION = ".?!"
_OPINION_WORDS = {
    "amazing",
    "awesome",
    "bad",
    "beautiful",
    "best",
    "boring",
    "excellent",
    "fantastic",
    "good",
    "great",
    "interesting",
    "nice",
    "terrible",
    "useful",
    "wonderful",
}
_META_PREFIXES = (
    "as an ai",
    "hello, this is",
    "here is",
    "here are",
    "i'm happy to help",
    "i hope",
    "i'm glad",
    "i will explain",
    "if you want",
    "in conclusion",
    "in short",
    "in summary",
    "let me explain",
    "overall",
    "sure, i can",
    "that depends",
    "the answer is",
    "the answer depends",
    "the answer may depend",
    "this answer",
    "to summarize",
)
_DIRECTIVE_PREFIXES = (
    "avoid ",
    "be careful",
    "consider ",
    "do not ",
    "please ",
    "repair ",
    "remember to ",
    "you can ",
    "you could ",
    "you may ",
    "you might ",
    "you must ",
    "you need to ",
    "you should ",
)
_AMBIGUOUS_PRONOUNS = {"it", "this", "that", "they", "these", "those"}
_LEAD_IN_VERBS = {"features", "includes", "provides", "supports"}
_SUBJECT_ONLY_LEAD_IN_VERBS = {"features"}
_SAFE_OBJECT_LIST_VERBS = {"includes", "offers", "provides", "supports"}
_TRAILING_MODIFIER_PREPOSITIONS = (
    "during",
    "for",
    "in",
    "under",
    "with",
    "without",
)
_VERB_WORDS = {
    "adds",
    "add",
    "allows",
    "apply",
    "applies",
    "appoints",
    "audits",
    "became",
    "become",
    "belongs",
    "blocks",
    "builds",
    "bury",
    "buried",
    "capture",
    "captures",
    "cause",
    "causes",
    "change",
    "changes",
    "checks",
    "choose",
    "claim",
    "claims",
    "configure",
    "contribute",
    "contributes",
    "cool",
    "cools",
    "computes",
    "contains",
    "cover",
    "covers",
    "come",
    "comes",
    "continue",
    "continues",
    "could",
    "creates",
    "deduct",
    "deducts",
    "derives",
    "detect",
    "detects",
    "developed",
    "develops",
    "depict",
    "depicts",
    "discover",
    "discovered",
    "displayed",
    "diversify",
    "diversifies",
    "enables",
    "emphasize",
    "emphasizes",
    "encourage",
    "encourages",
    "enforces",
    "evaluates",
    "evolved",
    "evolves",
    "explain",
    "explained",
    "explains",
    "explore",
    "explores",
    "expresses",
    "exposes",
    "features",
    "find",
    "finds",
    "filters",
    "fosters",
    "found",
    "gave",
    "generates",
    "gesture",
    "gestures",
    "grow",
    "grows",
    "handles",
    "has",
    "help",
    "helps",
    "include",
    "includes",
    "incorporated",
    "incorporates",
    "impact",
    "impacts",
    "increase",
    "increases",
    "inhibits",
    "install",
    "installs",
    "invest",
    "invests",
    "involve",
    "involves",
    "keeps",
    "lived",
    "lives",
    "loads",
    "maps",
    "marks",
    "matches",
    "nominate",
    "nominates",
    "orbit",
    "orbits",
    "prevent",
    "prevents",
    "produces",
    "promote",
    "promotes",
    "provides",
    "raises",
    "reach",
    "reaches",
    "records",
    "reduce",
    "removes",
    "requires",
    "reduces",
    "refer",
    "refers",
    "reflect",
    "reflects",
    "revived",
    "revives",
    "returns",
    "runs",
    "saw",
    "scores",
    "secrete",
    "secretes",
    "select",
    "selects",
    "splits",
    "stores",
    "strips",
    "studies",
    "supports",
    "take",
    "takes",
    "treats",
    "updated",
    "uses",
    "went",
    "wrote",
}
_AUXILIARY_VERBS = {
    "am",
    "are",
    "be",
    "been",
    "being",
    "can",
    "could",
    "did",
    "do",
    "does",
    "had",
    "has",
    "have",
    "is",
    "may",
    "might",
    "must",
    "should",
    "was",
    "were",
    "will",
}
_TOKEN = _re.compile(r"[A-Za-z][A-Za-z0-9_-]*|\d+(?:\.\d+)?")
_BULLET_PREFIX = _re.compile(r"^\s*(?:[-*+]\s+|\d+[.)]\s+)?(.+?)\s*$")
_CITATION_MARKER = _re.compile(r"\[\^\d+\^\]")
_BARE_URL = _re.compile(r"https?://\S+")


def _regex_split(text: str) -> list[str]:
    """Split text into sentences using a punctuation-boundary regex.

    Handles common scientific and medical abbreviations (Dr., Fig., vs.),
    decimal numbers (7.4, 3.14), and single initials (J. Smith) without
    false splits. Uses only fixed-width lookbehinds for Python re
    compatibility and explicit abbreviation protection for variable-length
    abbreviations.

    Args:
        text: Raw input text.

    Returns:
        List of sentence strings.
    """
    protected = text
    for abbreviation in _COMMON_ABBREVIATIONS:
        protected = protected.replace(
            abbreviation,
            abbreviation.replace(".", _ABBREVIATION_DOT),
        )
    sentences = [
        s.replace(_ABBREVIATION_DOT, ".").strip()
        for s in _SENTENCE_SPLIT.split(protected)
        if s.strip()
    ]
    return sentences


def _normalise_sentence(sentence: str) -> str:
    return " ".join(sentence.strip().split())


def _clean_claim_text(sentence: str) -> str:
    text = _strip_bullet_prefix(sentence)
    text = _CITATION_MARKER.sub("", text)
    text = _BARE_URL.sub("", text)
    text = text.replace("**", "")
    text = _normalise_sentence(text)
    text = text.strip(" \t\"'")
    text = text.rstrip()
    return text


def _ensure_terminal_punctuation(sentence: str) -> str:
    if sentence.endswith(tuple(_TERMINAL_PUNCTUATION)):
        return sentence
    return f"{sentence}."


def _word_count(sentence: str) -> int:
    return len(_TOKEN.findall(sentence))


def _starts_with_any(text: str, prefixes: tuple[str, ...]) -> bool:
    return any(text.startswith(prefix) for prefix in prefixes)


def _has_concrete_anchor(sentence: str) -> bool:
    return bool(
        _re.search(r"\b\d{4}\b|\b\d+(?:\.\d+)?%?\b", sentence)
        or _re.search(r"\b[A-Z]{2,}\d*\b", sentence)
        or _re.search(r"\b[a-z]+(?:_[a-z0-9]+)+\b", sentence)
        or _re.search(r"\b[A-Z][A-Za-z]*[A-Z][A-Za-z]*\b", sentence)
        or _re.search(r"\b[A-Z][a-z]+(?:[A-Z][a-z]+)+\b", sentence)
    )


def _first_token(sentence: str) -> str | None:
    match = _TOKEN.search(sentence)
    return match.group(0).lower() if match else None


def _starts_with_ambiguous_pronoun(sentence: str) -> bool:
    token = _first_token(sentence)
    return token in _AMBIGUOUS_PRONOUNS if token is not None else False


def _claim_flags(sentence: str) -> tuple[str, ...]:
    if _starts_with_ambiguous_pronoun(sentence):
        return ("ambiguous_reference",)
    return ()


def _has_explicit_subject(sentence: str) -> bool:
    words = [match.group(0) for match in _TOKEN.finditer(sentence)]
    verb_index = _find_first_verb_index(words)
    if verb_index is None or verb_index == 0:
        return False
    subject = " ".join(words[:verb_index]).lower()
    return subject not in _AMBIGUOUS_PRONOUNS


def _is_non_claim_template(text: str, lower: str) -> bool:
    """Detect clear meta or structurally incomplete non-claims."""
    if _is_standalone_reference_fragment(text, lower):
        return True
    if _is_leading_connector_fragment(text, lower):
        return True
    if _re.match(r"and\s+\w+ing\b", lower):
        return True
    if text.endswith(","):
        return True
    if _re.search(r"\bthere is no (?:simple or )?definitive answer\b", lower):
        return True
    if _re.search(r"\bthere is no conclusive evidence\b", lower):
        return True
    if _re.search(
        r"\bthere is still (?:a lot of )?(?:uncertainty|controversy)\b",
        lower,
    ):
        return True
    if _re.search(r"\bit depends on\b", lower):
        return True
    return bool(
        _re.search(r"\bif you have any (?:follow-up |further )?questions\b", lower)
    )


def _is_standalone_reference_fragment(text: str, lower: str) -> bool:
    without_citations = _CITATION_MARKER.sub("", text)
    without_markup = without_citations.replace("*", "").strip(" .;:,\"'()[]")
    if not without_markup:
        return True
    if (
        _CITATION_MARKER.match(text.strip())
        and without_citations.lstrip().startswith(":")
    ):
        return True
    if _re.fullmatch(r"\(?\d{4}\)?", without_markup):
        return True
    return bool(_BARE_URL.fullmatch(text.strip()))


_COLON_LABEL_HEADS = {
    "benefits",
    "causes",
    "considerations",
    "criteria",
    "effects",
    "examples",
    "features",
    "findings",
    "methods",
    "points",
    "reasons",
    "results",
    "risks",
    "steps",
    "symptoms",
    "types",
    "ways",
}


_COLON_NOUN_PHRASE_PREPOSITIONS = {
    "as",
    "at",
    "by",
    "during",
    "for",
    "from",
    "in",
    "of",
    "on",
    "to",
    "under",
    "with",
    "without",
}


def _plausible_predicate_index(words: list[str]) -> int | None:
    """Return a cautious predicate position for colon-line classification.

    This is not used to reject unknown verbs. It only recognises enough
    predicate structure to distinguish a complete clause before a colon from
    a noun-phrase heading. Third-person ``-s`` forms and base forms after
    plural-looking subjects count as plausible predicates even when absent
    from the small verb list used for decomposition.
    """
    lowered = [word.lower() for word in words]
    for index, word in enumerate(lowered[1:], start=1):
        if _is_verb_like(word):
            return index
    plural_subject_markers = {"they", "we", "these", "those", "people"}
    for index, word in enumerate(lowered[1:], start=1):
        if word in _COLON_NOUN_PHRASE_PREPOSITIONS:
            continue
        previous_word = lowered[index - 1]
        plural_subject = (
            previous_word.endswith("s") or previous_word in plural_subject_markers
        )
        if index == len(lowered) - 1:
            if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
                return index
            if plural_subject and word.isalpha():
                return index
            continue
        next_word = lowered[index + 1]
        next_is_lead_verb = (
            next_word in _LEAD_IN_VERBS or f"{next_word}s" in _LEAD_IN_VERBS
        )
        if (
            next_word in _COLON_NOUN_PHRASE_PREPOSITIONS
            or next_word in _AUXILIARY_VERBS
            or next_is_lead_verb
        ):
            continue
        if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
            return index
        if plural_subject and word.isalpha():
            return index
    return None


def _colon_text_as_sentence(text: str) -> str:
    return f"{text[:-1].rstrip()}."


def _is_clear_lead_in_tail(words: list[str]) -> bool:
    if not words:
        return True
    tail = tuple(word.lower() for word in words)
    return tail in {
        ("following",),
        ("the", "following"),
        ("below",),
        ("as", "follows"),
    }


def _is_lead_in_verb(word: str) -> bool:
    lowered = word.lower()
    return lowered in _LEAD_IN_VERBS or f"{lowered}s" in _LEAD_IN_VERBS


def _looks_like_colon_label(words: list[str]) -> bool:
    """Detect short label-style noun phrases without requiring a verb list."""
    return (
        len(words) <= 4
        and words[0].lower() not in {"a", "an", "the"}
        and words[-1].lower() in _COLON_LABEL_HEADS
    )


def _clear_colon_skip_reason(text: str) -> str | None:
    """Classify only clear colon-ending headings and incomplete lead-ins."""
    if not text.endswith(":"):
        return None

    lower = text.lower().strip(" .?!")
    if _starts_with_any(lower, _META_PREFIXES):
        return "meta_text"

    body = text[:-1].strip()
    words = [match.group(0) for match in _TOKEN.finditer(body)]
    if not words:
        return "heading_or_list_lead_in"
    if _looks_like_colon_label(words):
        return "heading_or_list_lead_in"

    lowered = [word.lower() for word in words]
    for index, word in enumerate(lowered[1:], start=1):
        tail = words[index + 1 :]
        if (
            _is_lead_in_verb(word) or word in _AUXILIARY_VERBS
        ) and _is_clear_lead_in_tail(tail):
            return "heading_or_list_lead_in"

    predicate_index = _plausible_predicate_index(words)
    if predicate_index is None:
        return "heading_or_list_lead_in"
    return None


def _is_leading_connector_fragment(text: str, lower: str) -> bool:
    """Return whether a connector-led sentence is structurally incomplete.

    Leading ``but``/``or`` fragments are common in broken bullet extraction,
    but introductory infinitives such as ``To enter the prize, one must ...``
    are complete factual sentences. Keep those complete forms; only connector
    text without a plausible following clause is a fragment.
    """
    for connector in ("but", "or"):
        prefix = f"{connector} "
        if lower.startswith(prefix):
            remainder = text[len(prefix) :].strip()
            return not _has_explicit_subject(remainder)

    if lower.startswith("without "):
        if "," in text:
            tail = text.split(",", maxsplit=1)[1].strip()
            return _word_count(tail) < 3
        return not _has_explicit_subject(text)

    if lower.startswith("to "):
        if "," not in text:
            return True
        tail = text.split(",", maxsplit=1)[1].strip()
        return _word_count(tail) < 3

    return False


def _is_pure_opinion(text: str, lower: str) -> bool:
    """Detect simple evaluative sentences without factual content."""
    words = {match.group(0).lower() for match in _TOKEN.finditer(text)}
    if not words & _OPINION_WORDS:
        return False
    simple_evaluative = _re.fullmatch(
        r"(?:this|that|it|these|those)\s+"
        r"(?:is|are|was|were|seems|sounds|looks|feels)\s+"
        r"(?:very|really|so|quite\s+)?\w+",
        lower,
    )
    if simple_evaluative:
        return True
    generic_evaluative = _re.fullmatch(
        r"[\w\s'\-]+\s+"
        r"(?:is|are|was|were|seems|sounds|looks|feels)\s+"
        r"(?:very|really|so|quite\s+)?\w+",
        lower,
    )
    return bool(generic_evaluative and not _has_concrete_anchor(text))


def _is_bare_url_or_citation(sentence: str) -> bool:
    stripped = sentence.strip()
    if not stripped:
        return False
    without_references = _CITATION_MARKER.sub("", stripped)
    without_references = _BARE_URL.sub("", without_references)
    return not without_references.strip(" .;:,\"'()[]*")


def _is_greeting(lower: str) -> bool:
    return bool(
        _re.match(
            r"^(?:hello|hi|hey|greetings|good morning|good afternoon|good evening)"
            r"(?:\b|[,.!])",
            lower,
        )
    )


def _skip_reason(sentence: str) -> str | None:
    """Return a machine-readable non-claim reason, or None to keep.

    Selection is deliberately conservative: an unrecognised verb is never a
    reason to drop a sentence. Only clear non-claims are skipped.
    """
    if _is_bare_url_or_citation(sentence):
        return "bare_url_or_citation"

    text = _clean_claim_text(sentence)
    if not text:
        return "empty"
    lower = text.lower().strip(" .?!")
    if text.endswith(":"):
        colon_reason = _clear_colon_skip_reason(text)
        if colon_reason is not None:
            return colon_reason
        text = _colon_text_as_sentence(text)
        lower = text.lower().strip(" .?!")
    if _word_count(text) < 3:
        return "fragment"
    if text.endswith("?"):
        return "question"
    if _is_greeting(lower):
        return "greeting"
    if _starts_with_any(lower, _META_PREFIXES):
        return "meta_text"
    if _is_standalone_reference_fragment(text, lower):
        return "bare_url_or_citation"
    if _is_leading_connector_fragment(text, lower):
        return "fragment"
    if _re.match(r"and\s+\w+ing\b", lower) or text.endswith(","):
        return "fragment"

    has_concrete_anchor = _has_concrete_anchor(text)
    if (
        _starts_with_any(lower, _DIRECTIVE_PREFIXES)
        and not has_concrete_anchor
        and _word_count(text) <= 6
    ):
        return "directive"
    if _looks_like_equation_claim(text):
        return None

    if _is_pure_opinion(text, lower):
        return "pure_opinion"
    if _is_non_claim_template(text, lower):
        return "non_claim_template"

    # Declarative text that reaches this point is kept even when its main
    # verb is absent from the small verb list used by the compound splitter.
    return None


def _is_verifiable_sentence(sentence: str) -> bool:
    """Return whether an English sentence is useful as a factual claim."""
    return _skip_reason(sentence) is None


def _looks_like_equation_claim(text: str) -> bool:
    return bool("=" in text and _re.search(r"\d", text) and _word_count(text) >= 3)


def _is_verb_like(word: str) -> bool:
    lower = word.lower().strip("-")
    return (
        lower in _VERB_WORDS
        or lower in _AUXILIARY_VERBS
        or lower.endswith("ed")
        or lower.endswith("ing")
    )


def _find_first_verb_index(words: list[str]) -> int | None:
    for index, word in enumerate(words[1:], start=1):
        if _is_verb_like(word):
            return index
    return None


def _decompose_compound_claim(sentence: str) -> list[str]:
    """Split conservative shared-subject compounds when every claim is clear."""
    text = _clean_claim_text(sentence)
    body = text.rstrip(_TERMINAL_PUNCTUATION).strip()

    semicolon_claims = _decompose_semicolon_claim(body)
    if semicolon_claims is not None:
        return semicolon_claims

    pattern_a_claims = _decompose_shared_subject_verb_list(body)
    if pattern_a_claims is not None:
        return pattern_a_claims

    pattern_b_claims = _decompose_shared_subject_two_predicates(body)
    if pattern_b_claims is not None:
        return pattern_b_claims

    pattern_c_claims = _decompose_safe_object_list(body)
    if pattern_c_claims is not None:
        return pattern_c_claims

    return [text]


def _finalize_decomposition(original: str, claims: list[str]) -> list[str] | None:
    finalized = [_ensure_terminal_punctuation(claim) for claim in claims]
    if any(_starts_with_ambiguous_pronoun(claim) for claim in finalized):
        return None
    if all(_is_verifiable_sentence(claim) for claim in finalized):
        return finalized
    return None


def _decompose_semicolon_claim(body: str) -> list[str] | None:
    if ";" not in body:
        return None
    parts = [_normalise_sentence(part) for part in body.split(";")]
    if len(parts) < 2 or any(not part for part in parts):
        return None
    if not all(_has_explicit_subject(part) for part in parts):
        return None
    return _finalize_decomposition(body, parts)


def _decompose_shared_subject_verb_list(body: str) -> list[str] | None:
    if ", and " not in body or body.count(",") < 2:
        return None

    parts = [_normalise_sentence(part) for part in _re.split(r",\s*(?:and\s+)?", body)]
    if len(parts) < 3 or any(not part for part in parts):
        return None

    first_words = [match.group(0) for match in _TOKEN.finditer(parts[0])]
    verb_index = _find_first_verb_index(first_words)
    if verb_index is None:
        return None

    subject = " ".join(first_words[:verb_index])
    first_verb = first_words[verb_index].lower()
    if not subject or subject.lower() in _AMBIGUOUS_PRONOUNS:
        return None
    if first_verb in _AUXILIARY_VERBS:
        return None

    claims = [parts[0]]
    for part in parts[1:]:
        part_words = [match.group(0) for match in _TOKEN.finditer(part)]
        if not part_words or not _is_predicate_start(part_words):
            return None
        claims.append(f"{subject} {part}")

    return _finalize_decomposition(body, claims)


def _decompose_shared_subject_two_predicates(body: str) -> list[str] | None:
    if "," in body or body.count(" and ") != 1:
        return None
    left, right = [_normalise_sentence(part) for part in body.split(" and ", 1)]
    if not left or not right:
        return None

    left_words = [match.group(0) for match in _TOKEN.finditer(left)]
    verb_index = _find_first_verb_index(left_words)
    if verb_index is None:
        return None

    subject = " ".join(left_words[:verb_index])
    if not subject or subject.lower() in _AMBIGUOUS_PRONOUNS:
        return None

    right_words = [match.group(0) for match in _TOKEN.finditer(right)]
    if not right_words or not _is_predicate_start(right_words):
        return None

    return _finalize_decomposition(body, [left, f"{subject} {right}"])


def _is_predicate_start(words: list[str]) -> bool:
    first = words[0].lower()
    if first in {"not"} and len(words) > 1:
        return _is_verb_like(words[1])
    if first in _AUXILIARY_VERBS and len(words) > 1:
        return words[1].lower() == "not" or _is_verb_like(words[1])
    return _is_verb_like(first)


def _decompose_safe_object_list(body: str) -> list[str] | None:
    if "," not in body or " and " not in body:
        return None

    words = [match.group(0) for match in _TOKEN.finditer(body)]
    verb_index = _find_first_verb_index(words)
    if verb_index is None:
        return None

    subject = " ".join(words[:verb_index])
    verb = words[verb_index].lower()
    if not subject or verb not in _SAFE_OBJECT_LIST_VERBS:
        return None

    prefix = f"{subject} {words[verb_index]}"
    object_text = body[len(prefix) :].strip()
    if not object_text:
        return None
    if _has_trailing_modifier(object_text):
        return None

    parts = [
        _normalise_sentence(part) for part in _re.split(r",\s*(?:and\s+)?", object_text)
    ]
    if len(parts) < 3 or any(not part for part in parts):
        return None
    if any(_looks_like_version_or_numeric_object(part) for part in parts):
        return None
    if any(
        _is_predicate_start([match.group(0) for match in _TOKEN.finditer(part)])
        for part in parts
    ):
        return None

    return _finalize_decomposition(body, [f"{prefix} {part}" for part in parts])


def _has_trailing_modifier(object_text: str) -> bool:
    tail = object_text.rsplit(",", maxsplit=1)[-1]
    return bool(
        _re.search(
            rf"\b(?:{'|'.join(_TRAILING_MODIFIER_PREPOSITIONS)})\b\s+\w+",
            tail,
            flags=_re.IGNORECASE,
        )
    )


def _looks_like_version_or_numeric_object(part: str) -> bool:
    return bool(_re.fullmatch(r"(?:python\s+)?\d+(?:\.\d+)*", part, _re.IGNORECASE))


def _claimify_units(
    response: str,
) -> tuple[list[tuple[str, str]], list[SkippedSentence]]:
    units: list[tuple[str, str]] = []
    skipped: list[SkippedSentence] = []
    lead_subject: str | None = None
    lead_verb: str | None = None

    for raw_line in response.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        item = _clean_claim_text(line)
        lead = _parse_lead_in(item)
        if lead is not None:
            skipped.append(
                SkippedSentence(
                    sentence=item,
                    reason="heading_or_list_lead_in",
                )
            )
            lead_subject, lead_verb = lead
            continue
        if lead_subject is not None and lead_verb is not None and item:
            claim = _apply_lead_in(lead_subject, lead_verb, item)
            if claim is not None:
                units.append((_ensure_terminal_punctuation(claim), item))
                continue
        lead_subject = None
        lead_verb = None
        if item.endswith(":"):
            colon_reason = _clear_colon_skip_reason(item)
            if colon_reason is not None:
                skipped.append(SkippedSentence(sentence=item, reason=colon_reason))
                continue
            audited_item = _colon_text_as_sentence(item)
            units.extend((sentence, item) for sentence in _regex_split(audited_item))
            continue
        units.extend((sentence, sentence) for sentence in _regex_split(item))
    return units, skipped


def _strip_bullet_prefix(line: str) -> str:
    match = _BULLET_PREFIX.match(line)
    return match.group(1).strip() if match else line.strip()


def _parse_lead_in(line: str) -> tuple[str, str] | None:
    if not line.endswith(":"):
        return None
    body = line[:-1].strip()
    words = [match.group(0) for match in _TOKEN.finditer(body)]
    if len(words) < 2:
        return None
    verb_index = _find_first_verb_index(words)
    if verb_index is None:
        return None
    verb = words[verb_index].lower()
    if not _is_lead_in_verb(verb):
        return None
    if not _is_clear_lead_in_tail(words[verb_index + 1 :]):
        return None
    subject = " ".join(words[:verb_index])
    if not subject or subject.lower() in _AMBIGUOUS_PRONOUNS:
        return None
    return subject, words[verb_index]


def _apply_lead_in(subject: str, verb: str, item: str) -> str | None:
    if item.endswith(":"):
        return None
    words = [match.group(0) for match in _TOKEN.finditer(item)]
    if not words:
        return None
    if verb.lower() in _SUBJECT_ONLY_LEAD_IN_VERBS:
        if not _is_predicate_start(words):
            return None
        return f"{subject} {item}"
    if _is_predicate_start(words):
        return f"{subject} {item}"
    return f"{subject} {verb} {item}"


def _deduplicate_claims(claims: list[ExtractedClaim]) -> list[ExtractedClaim]:
    seen: set[str] = set()
    deduplicated: list[ExtractedClaim] = []
    for claim in claims:
        key = _normalise_sentence(claim.text).lower().rstrip(_TERMINAL_PUNCTUATION)
        if key in seen:
            continue
        seen.add(key)
        deduplicated.append(claim)
    return deduplicated


def _ensure_punkt_tab() -> None:
    """Download ``punkt_tab`` tokeniser data if not already present.

    NLTK 3.9+ (and Python 3.12+) replaced the pickled ``punkt`` package with
    a pickle-free ``punkt_tab`` package. Calling ``sent_tokenize`` without it
    raises a ``LookupError``.

    This function is called once during :class:`ClaimExtractor` construction
    when ``extractor="nltk"``. All subsequent ``extract()`` calls are fully
    local with no network access.

    Raises:
        ImportError: If nltk is not installed.
    """
    try:
        import nltk as _nltk
    except ImportError as exc:
        raise ImportError(
            "Dokis: extractor='nltk' requires the nltk package. "
            "Install it with: pip install 'dokis[nltk]'"
        ) from exc
    try:
        _nltk.data.find("tokenizers/punkt_tab")
    except LookupError:
        logger.info("Dokis: downloading NLTK punkt_tab data (one-time setup).")
        _nltk.download("punkt_tab", quiet=True)


class ClaimExtractor:
    """Splits an LLM response string into atomic claim sentences.

    Default path uses the deterministic ``"claimify"`` extractor - fully
    local, zero extra dependencies, no network calls, and no model downloads.
    The legacy ``"regex"`` path remains available for users who want the old
    sentence splitter. The optional ``"nltk"`` path provides higher accuracy
    sentence tokenization at the cost of requiring
    ``pip install dokis[nltk]`` and a one-time punkt_tab download.
    When ``config.extractor="llm"`` the user-supplied ``config.llm_fn`` is
    called instead; Dokis never hardcodes any LLM client.

    Args:
        config: Runtime configuration. Controls which extraction strategy is
            used and, for the ``"llm"`` path, supplies the callable.
    """

    def __init__(self, config: Config) -> None:
        self._config = config
        if config.extractor == "nltk":
            _ensure_punkt_tab()

    def extract(self, response: str | None) -> list[str]:
        """Extract atomic claim sentences from an LLM response.

        The default claimify path keeps declarative factual sentences unless
        they are clear non-claims. The legacy regex, nltk, and llm paths keep
        their historic eight-word minimum.

        Args:
            response: The raw LLM-generated response text to split.
                ``None`` is treated identically to an empty string and
                returns ``[]``.

        Returns:
            A list of atomic claim strings. Empty when ``response`` is empty
            or contains no extractable claims.
        """
        return [claim.text for claim in self.extract_detailed(response)]

    def extract_detailed(self, response: str | None) -> list[ExtractedClaim]:
        """Extract claims with internal provenance metadata."""
        return self.extract_detailed_with_skipped(response)[0]

    def extract_detailed_with_skipped(
        self,
        response: str | None,
    ) -> tuple[list[ExtractedClaim], list[SkippedSentence]]:
        """Extract claims and the response sentences excluded before matching.

        ``extract()`` intentionally remains backwards-compatible as
        ``list[str]``. This detailed method exposes the audit trail needed by
        middleware without changing that public contract.
        """
        if response is None:
            return [], []
        if not response.strip():
            return [], []
        if self._config.extractor == "llm":
            return self._extract_detailed_with_llm(response)
        if self._config.extractor == "nltk":
            return self._extract_detailed_with_nltk(response)
        if self._config.extractor == "claimify":
            return self._extract_detailed_with_claimify(response)
        return self._extract_detailed_with_regex(response)

    def _extract_with_regex(self, response: str) -> list[str]:
        return [
            claim.text for claim in self._extract_detailed_with_regex(response)[0]
        ]

    def _extract_detailed_with_regex(
        self,
        response: str,
    ) -> tuple[list[ExtractedClaim], list[SkippedSentence]]:
        sentences = _regex_split(response)
        claims: list[ExtractedClaim] = []
        skipped: list[SkippedSentence] = []
        for sentence in sentences:
            if len(sentence.split()) >= _MIN_WORDS:
                claims.append(
                    ExtractedClaim(
                        text=sentence,
                        source_sentence=sentence,
                        extraction_method="regex",
                    )
                )
            else:
                skipped.append(
                    SkippedSentence(sentence=sentence, reason="below_min_words")
                )
        return claims, skipped

    def _extract_with_nltk(self, response: str) -> list[str]:
        return [
            claim.text for claim in self._extract_detailed_with_nltk(response)[0]
        ]

    def _extract_detailed_with_nltk(
        self,
        response: str,
    ) -> tuple[list[ExtractedClaim], list[SkippedSentence]]:
        sentences: list[str] = nltk.sent_tokenize(response)
        claims: list[ExtractedClaim] = []
        skipped: list[SkippedSentence] = []
        for sentence in sentences:
            if len(sentence.split()) >= _MIN_WORDS:
                claims.append(
                    ExtractedClaim(
                        text=sentence,
                        source_sentence=sentence,
                        extraction_method="nltk",
                    )
                )
            else:
                skipped.append(
                    SkippedSentence(sentence=sentence, reason="below_min_words")
                )
        return claims, skipped

    def _extract_with_llm(self, response: str) -> list[str]:
        return [
            claim.text for claim in self._extract_detailed_with_llm(response)[0]
        ]

    def _extract_detailed_with_llm(
        self,
        response: str,
    ) -> tuple[list[ExtractedClaim], list[SkippedSentence]]:
        if self._config.llm_fn is None:
            raise ValueError(
                "config.extractor='llm' but config.llm_fn is None. "
                "Provide a llm_fn callable in your Config."
            )
        prompt = _LLM_PROMPT_TEMPLATE.format(response=response)
        raw = self._config.llm_fn(prompt)
        lines = [line.strip() for line in raw.splitlines()]
        claims: list[ExtractedClaim] = []
        skipped: list[SkippedSentence] = []
        for line in lines:
            if not line:
                continue
            if len(line.split()) >= _MIN_WORDS:
                claims.append(
                    ExtractedClaim(
                        text=line,
                        source_sentence=line,
                        extraction_method="llm",
                    )
                )
            else:
                skipped.append(
                    SkippedSentence(sentence=line, reason="below_min_words")
                )
        return claims, skipped

    def _extract_with_claimify(self, response: str) -> list[str]:
        return [
            claim.text for claim in self._extract_detailed_with_claimify(response)[0]
        ]

    def _extract_detailed_with_claimify(
        self,
        response: str,
    ) -> tuple[list[ExtractedClaim], list[SkippedSentence]]:
        claims: list[ExtractedClaim] = []
        units, skipped = _claimify_units(response)
        for sentence, source_sentence in units:
            reason = _skip_reason(sentence)
            if reason is not None:
                skipped.append(SkippedSentence(sentence=sentence, reason=reason))
                continue
            decomposed = _decompose_compound_claim(sentence)
            if not decomposed:
                decomposed = [sentence]
            for claim_text in decomposed:
                if not _is_verifiable_sentence(claim_text):
                    continue
                claims.append(
                    ExtractedClaim(
                        text=claim_text,
                        source_sentence=source_sentence,
                        extraction_method="claimify",
                        flags=_claim_flags(claim_text),
                    )
                )
        return _deduplicate_claims(claims), skipped
