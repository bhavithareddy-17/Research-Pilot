"""Claim-level NLI verification using cross-encoder/nli-deberta-v3-base via the ML service."""

import re
import uuid
from dataclasses import dataclass, field
from typing import Any, Literal

from app.retrieval.hybrid import RetrievalResultItem
from app.retrieval.ml_client import MLClient
from app.verification.claims import is_abstention, split_claims
from app.verification.evidence_prep import build_nli_premises

ClaimLabel = Literal["supported", "unsupported", "contradicted", "uncited"]

_CITATION_TAG_RE = re.compile(r"\[\d+\]")
ENTAILMENT_THRESHOLD = 0.55
CONTRADICTION_THRESHOLD = 0.65


@dataclass(slots=True)
class VerifiedCitation:
    chunk_id: uuid.UUID
    citation_num: int
    page: int
    snippet: str
    bboxes: list[dict[str, Any]] = field(default_factory=list)


@dataclass(slots=True)
class VerifiedClaim:
    index: int
    text: str
    label: ClaimLabel
    score: float | None
    citations: list[VerifiedCitation] = field(default_factory=list)
    invalid_citations: list[int] = field(default_factory=list)


@dataclass(slots=True)
class VerificationReport:
    cleaned_answer: str
    claims: list[VerifiedClaim]
    confidence: float
    is_abstention: bool
    has_failures: bool
    contradicted_count: int
    invalid_citation_count: int


async def verify_answer(
    answer_text: str,
    evidence: list[RetrievalResultItem],
    *,
    ml_client: MLClient,
) -> VerificationReport:
    """Split an answer into claims, reject bad [n] citations, and score claims with NLI."""
    max_num = len(evidence)
    abstained = is_abstention(answer_text)
    parsed_claims = split_claims(answer_text, max_citation_num=max_num)

    # Strip invalid citation tags from the displayed answer text as well.
    def _clean_tag(match: re.Match[str]) -> str:
        num = int(match.group(0)[1:-1])
        return match.group(0) if 1 <= num <= max_num else ""

    cleaned_answer = re.sub(r"\[(\d+)\]", _clean_tag, answer_text)
    cleaned_answer = re.sub(r"[ \t]{2,}", " ", cleaned_answer).strip()

    if not parsed_claims:
        return VerificationReport(
            cleaned_answer=cleaned_answer,
            claims=[],
            confidence=1.0 if abstained else 0.0,
            is_abstention=abstained,
            has_failures=False,
            contradicted_count=0,
            invalid_citation_count=0,
        )

    # Build a single batched list of (premise, hypothesis) pairs for the ML service.
    pairs: list[tuple[str, str]] = []
    claim_pair_slices: dict[int, tuple[int, int]] = {}
    evidence_premises: dict[int, list[str]] = {}

    for idx, item in enumerate(evidence, start=1):
        evidence_premises[idx] = build_nli_premises(item.parent_text, chunk_type=item.type)

    for claim in parsed_claims:
        if not claim.valid_citations:
            continue
        hypothesis = _CITATION_TAG_RE.sub("", claim.text).strip()
        start_i = len(pairs)
        for cit_num in claim.valid_citations:
            for premise in evidence_premises.get(cit_num, []):
                pairs.append((premise, hypothesis))
        claim_pair_slices[claim.index] = (start_i, len(pairs))

    nli_results = await ml_client.verify_pairs(pairs) if pairs else []

    verified_claims: list[VerifiedClaim] = []
    supported_count = 0
    contradicted_count = 0
    invalid_cit_total = 0

    for claim in parsed_claims:
        invalid_cit_total += len(claim.invalid_citations)
        citations = [
            VerifiedCitation(
                chunk_id=evidence[num - 1].chunk_id,
                citation_num=num,
                page=evidence[num - 1].page,
                snippet=evidence[num - 1].snippet[:400],
                bboxes=evidence[num - 1].bboxes,
            )
            for num in claim.valid_citations
        ]

        if not claim.valid_citations:
            label: ClaimLabel = "unsupported" if claim.invalid_citations else "uncited"
            verified_claims.append(
                VerifiedClaim(
                    index=claim.index,
                    text=claim.text,
                    label=label,
                    score=None,
                    citations=[],
                    invalid_citations=claim.invalid_citations,
                )
            )
            continue

        start_i, end_i = claim_pair_slices.get(claim.index, (0, 0))
        scores = nli_results[start_i:end_i]
        if not scores:
            verified_claims.append(
                VerifiedClaim(
                    index=claim.index,
                    text=claim.text,
                    label="unsupported",
                    score=0.0,
                    citations=citations,
                    invalid_citations=claim.invalid_citations,
                )
            )
            continue

        best_entail = max(s.entailment for s in scores)
        best_contra = max(s.contradiction for s in scores)

        if best_entail >= ENTAILMENT_THRESHOLD and best_entail >= best_contra:
            label = "supported"
            score = best_entail
            supported_count += 1
        elif best_contra >= CONTRADICTION_THRESHOLD:
            label = "contradicted"
            score = best_contra
            contradicted_count += 1
        else:
            label = "unsupported"
            score = best_entail

        verified_claims.append(
            VerifiedClaim(
                index=claim.index,
                text=claim.text,
                label=label,
                score=round(score, 4),
                citations=citations,
                invalid_citations=claim.invalid_citations,
            )
        )

    confidence = round(supported_count / len(verified_claims), 4)
    has_failures = any(
        c.label in ("unsupported", "contradicted", "uncited") or bool(c.invalid_citations)
        for c in verified_claims
    )
    return VerificationReport(
        cleaned_answer=cleaned_answer,
        claims=verified_claims,
        confidence=confidence,
        is_abstention=abstained,
        has_failures=has_failures,
        contradicted_count=contradicted_count,
        invalid_citation_count=invalid_cit_total,
    )
