"""Claim splitting, citation extraction/validation, and abstention detection."""

import re
from dataclasses import dataclass

_CITATION_RE = re.compile(r"\[(\d+)\]")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'\(\[])")
_MARKDOWN_HEADING_RE = re.compile(r"^\s*#{1,6}\s+")
_BULLET_PREFIX_RE = re.compile(r"^\s*(?:[-*]|\d+[.)])\s+")

_ABSTENTION_PATTERNS = (
    "not in the papers",
    "not found in the provided",
    "insufficient evidence",
    "does not provide enough",
    "do not provide enough",
    "cannot answer this from the provided",
    "cannot be determined from the provided",
    "not mentioned in the provided",
    "no evidence in the provided",
    "papers do not state",
    "paper does not state",
    "papers do not mention",
    "paper does not mention",
)


@dataclass(frozen=True, slots=True)
class ParsedClaim:
    index: int
    text: str
    valid_citations: list[int]
    invalid_citations: list[int]


def is_abstention(answer_text: str) -> bool:
    """Return True if the model honestly declined to answer due to insufficient evidence."""
    lowered = answer_text.lower()
    return any(pattern in lowered for pattern in _ABSTENTION_PATTERNS)


def strip_invalid_citations(text: str, max_citation_num: int) -> tuple[str, list[int], list[int]]:
    """Separate valid [n] citations (1..max_citation_num) from hallucinated ones."""
    valid: list[int] = []
    invalid: list[int] = []

    def _replace(match: re.Match[str]) -> str:
        num = int(match.group(1))
        if 1 <= num <= max_citation_num:
            if num not in valid:
                valid.append(num)
            return match.group(0)
        if num not in invalid:
            invalid.append(num)
        return ""

    cleaned = _CITATION_RE.sub(_replace, text)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
    return cleaned, valid, invalid


def split_claims(answer_text: str, *, max_citation_num: int) -> list[ParsedClaim]:
    """Split an answer into verifiable sentence/bullet claims with validated citation indices."""
    raw_segments: list[str] = []
    for line in answer_text.splitlines():
        stripped = line.strip()
        if not stripped or _MARKDOWN_HEADING_RE.match(stripped):
            continue
        stripped = _BULLET_PREFIX_RE.sub("", stripped).strip()
        if not stripped:
            continue
        for sent in _SENTENCE_SPLIT_RE.split(stripped):
            sent = sent.strip()
            if len(sent.split()) >= 4:
                raw_segments.append(sent)

    claims: list[ParsedClaim] = []
    for idx, seg in enumerate(raw_segments):
        cleaned, valid, invalid = strip_invalid_citations(seg, max_citation_num)
        claims.append(
            ParsedClaim(
                index=idx,
                text=cleaned,
                valid_citations=valid,
                invalid_citations=invalid,
            )
        )
    return claims
