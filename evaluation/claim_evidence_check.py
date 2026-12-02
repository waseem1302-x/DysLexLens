"""Deterministic claim-to-source matching probe.

Verbatim matching catches absent evidence, not wrong interpretation. This
checker complements the human audit; it does not replace it. Measured
agreement with the human audit is poor: on the repo's 100-row audit it flags
33 of 37 human-verified-accurate claims as absent, so it must not be
presented as a working pre-screen for accurate claims. A consecutive
content-word run covering 0.9 of a claim is treated as exact, and coverage of
0.5 is the minimum for partial. Both thresholds are design choices, not paper
facts. Exact also includes a normalised substring match.

Normalisation removes punctuation; content-word tokenisation treats it as a
separator. Coverage counts occurrences, so repeated claim words require
repeated source words. The chunk with highest coverage wins; an exact verdict
breaks a coverage tie, then the first chunk wins. Stopword-only claims have
zero content-word coverage but can still be exact through a normalised
substring match. An absent verdict can also reflect paraphrasing rather than
the absence of supporting evidence.
"""

from collections import Counter
from dataclasses import dataclass
import re
import string
from typing import Iterable
import unicodedata


# A small, deliberately fixed list of common English function words.
_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "in", "is", "it", "of", "on", "or", "that", "the", "to", "was",
    "were", "when", "with",
})
_WORD = re.compile(r"[^\W_]+", re.UNICODE)


@dataclass(frozen=True)
class ClaimCheck:
    claim: str
    verdict: str
    matched_span: str
    coverage: float


def normalise_text(text: str) -> str:
    """Lowercase, remove punctuation, and collapse whitespace."""
    return _normalise_with_offsets(text)[0]


def content_words(text: str) -> list[str]:
    """Return lowercase alphanumeric words except the fixed English stopwords."""
    return [
        word for match in _WORD.finditer(text)
        if (word := match.group().lower()) not in _STOPWORDS
    ]


def _chunk_words(chunk: str) -> list[tuple[str, int, int]]:
    return [
        (word, match.start(), match.end())
        for match in _WORD.finditer(chunk)
        if (word := match.group().lower()) not in _STOPWORDS
    ]


def _longest_run(claim_words, chunk_words):
    """Return run length and its first source span, ignoring stopwords."""
    previous = [0] * (len(claim_words) + 1)
    best_length = 0
    best_span = (0, 0)
    for chunk_index, (word, _, end) in enumerate(chunk_words):
        current = [0] * (len(claim_words) + 1)
        for index, claim_word in enumerate(claim_words, 1):
            if claim_word == word:
                current[index] = previous[index - 1] + 1
                if current[index] > best_length:
                    best_length = current[index]
                    best_span = (chunk_words[chunk_index - best_length + 1][1], end)
        previous = current
    return best_length, best_span


def _matching_window(claim_counts, chunk_words, matching_count):
    """Find the shortest source window containing all available word matches."""
    seen = Counter()
    matched = 0
    left = 0
    best_span = None
    for right, (word, _, end) in enumerate(chunk_words):
        if word in claim_counts:
            seen[word] += 1
            if seen[word] <= claim_counts[word]:
                matched += 1
        while matched == matching_count:
            start = chunk_words[left][1]
            if best_span is None or end - start < best_span[1] - best_span[0]:
                best_span = (start, end)
            left_word = chunk_words[left][0]
            if left_word in claim_counts:
                if seen[left_word] <= claim_counts[left_word]:
                    matched -= 1
                seen[left_word] -= 1
            left += 1
    return best_span


def _normalise_with_offsets(text):
    """Return normalised text and each character's original position."""
    original_offsets = []
    for index, character in enumerate(text):
        original_offsets.extend([index] * len(character.lower()))
    characters = []
    offsets = []
    pending_space = None
    for character, index in zip(text.lower(), original_offsets):
        if character in string.punctuation or unicodedata.category(character).startswith("P"):
            continue
        if character.isspace():
            if characters and pending_space is None:
                pending_space = index
        else:
            if pending_space is not None:
                characters.append(" ")
                offsets.append(pending_space)
                pending_space = None
            characters.append(character)
            offsets.append(index)
    return "".join(characters), offsets


def _substring_span(chunk, normalised_claim):
    """Map a normalised substring back to its original source characters."""
    normalised_chunk, offsets = _normalise_with_offsets(chunk)
    position = normalised_chunk.find(normalised_claim)
    return offsets[position], offsets[position + len(normalised_claim) - 1] + 1


def _check_chunk(claim, claim_normalised, claim_words, chunk):
    chunk_words = _chunk_words(chunk)
    claim_counts = Counter(claim_words)
    source_counts = Counter(word for word, _, _ in chunk_words)
    matching_count = sum((claim_counts & source_counts).values())
    coverage = matching_count / len(claim_words) if claim_words else 0.0
    run_length, run_span = _longest_run(claim_words, chunk_words)
    substring_match = claim_normalised in normalise_text(chunk)

    if substring_match:
        start, end = _substring_span(chunk, claim_normalised)
        return ClaimCheck(claim, "exact", chunk[start:end], coverage)
    if claim_words and run_length * 10 >= 9 * len(claim_words):
        return ClaimCheck(claim, "exact", chunk[run_span[0]:run_span[1]], coverage)
    if coverage >= 0.5:
        start, end = _matching_window(claim_counts, chunk_words, matching_count)
        return ClaimCheck(claim, "partial", chunk[start:end], coverage)
    return ClaimCheck(claim, "absent", "", coverage)


def check_claims(answer_claims: Iterable[str], source_chunks: Iterable[str]) -> list[ClaimCheck]:
    """Check each claim against all chunks and return results in claim order."""
    chunks = tuple(chunk for chunk in source_chunks if chunk.strip())
    results = []
    for claim in answer_claims:
        claim_normalised = normalise_text(claim)
        best = ClaimCheck(claim, "absent", "", 0.0)
        best_score = (-1.0, -1)
        if claim_normalised:
            words = content_words(claim)
            for chunk in chunks:
                candidate = _check_chunk(claim, claim_normalised, words, chunk)
                score = (candidate.coverage, {"absent": 0, "partial": 1, "exact": 2}[candidate.verdict])
                if score > best_score:
                    best = candidate
                    best_score = score
        results.append(best)
    return results
