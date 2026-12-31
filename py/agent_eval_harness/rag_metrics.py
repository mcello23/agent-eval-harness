from __future__ import annotations

import re

from .models import GoldenCaseModel, RagAnswer, RagMetricsResult
from .rag_pipeline import tokenize


def split_checkable_claims(answer: str) -> list[str]:
    stripped = re.sub(r"\[kb-[a-z0-9\-]+\]", "", answer)
    parts = [seg.strip() for seg in re.split(r"(?<=[.!;])\s+", stripped) if seg.strip()]
    return [p for p in parts if len(tokenize(p)) >= 3]


def extract_numbers(text: str) -> set[str]:
    return set(re.findall(r"\b\d+(?:\.\d+)?%?\b", text))


def is_claim_supported(claim: str, combined_context: str) -> bool:
    claim_tokens = tokenize(claim)
    if not claim_tokens:
        return True

    ctx_tokens = set(tokenize(combined_context))
    token_overlap = sum(1 for tok in claim_tokens if tok in ctx_tokens) / len(claim_tokens)

    # Every numeric literal in a claim (days, EUR amounts, ports, percentages) must exist in context
    claim_nums = extract_numbers(claim)
    ctx_nums = extract_numbers(combined_context)
    numbers_grounded = claim_nums.issubset(ctx_nums)

    return token_overlap >= 0.55 and numbers_grounded


def score_rag_answer(answer: RagAnswer, case: GoldenCaseModel) -> RagMetricsResult:
    abstention_accuracy = 1.0 if (answer.abstained == case.mustAbstain) else 0.0

    if case.mustAbstain:
        citation_validity = 1.0 if (len(answer.citations) == 0 and answer.abstained) else 0.0
        faithfulness = 1.0 if answer.abstained else 0.0
        return RagMetricsResult(
            case_id=case.id,
            faithfulness=faithfulness,
            hallucination_rate=round(1.0 - faithfulness, 4),
            context_precision=1.0,
            context_recall=1.0,
            citation_validity=citation_validity,
            abstention_accuracy=abstention_accuracy,
            fact_recall=abstention_accuracy,
        )

    if answer.abstained:
        return RagMetricsResult(
            case_id=case.id,
            faithfulness=0.0,
            hallucination_rate=1.0,
            context_precision=0.0,
            context_recall=0.0,
            citation_validity=0.0,
            abstention_accuracy=0.0,
            fact_recall=0.0,
        )

    combined_context = " ".join(chunk.text for chunk in answer.retrieved_chunks)
    claims = split_checkable_claims(answer.answer)
    if not claims:
        faithfulness = 0.0
    else:
        supported = sum(1 for c in claims if is_claim_supported(c, combined_context))
        faithfulness = round(supported / len(claims), 4)

    hallucination_rate = round(1.0 - faithfulness, 4)

    # Context recall: share of expected facts covered by retrieved chunks
    if not case.expectedFacts:
        context_recall = 1.0
        fact_recall = 1.0
    else:
        ctx_lower = combined_context.lower()
        ans_lower = answer.answer.lower()
        ctx_hits = sum(1 for f in case.expectedFacts if f.lower() in ctx_lower)
        ans_hits = sum(1 for f in case.expectedFacts if f.lower() in ans_lower)
        context_recall = round(ctx_hits / len(case.expectedFacts), 4)
        fact_recall = round(ans_hits / len(case.expectedFacts), 4)

    # Context precision: share of retrieved chunks relevant to expected citations or facts
    if not answer.retrieved_chunks:
        context_precision = 0.0
    else:
        expected_doc_set = set(case.expectedCitations)
        relevant_chunks = sum(
            1
            for ch in answer.retrieved_chunks
            if ch.doc_id in expected_doc_set
            or any(f.lower() in ch.text.lower() for f in case.expectedFacts)
        )
        context_precision = round(relevant_chunks / len(answer.retrieved_chunks), 4)

    retrieved_ids = {ch.doc_id for ch in answer.retrieved_chunks}
    all_citations_retrieved = all(cid in retrieved_ids for cid in answer.citations)
    all_expected_cited = all(cid in answer.citations for cid in case.expectedCitations)
    citation_validity = 1.0 if (all_citations_retrieved and all_expected_cited) else 0.0

    return RagMetricsResult(
        case_id=case.id,
        faithfulness=faithfulness,
        hallucination_rate=hallucination_rate,
        context_precision=context_precision,
        context_recall=context_recall,
        citation_validity=citation_validity,
        abstention_accuracy=abstention_accuracy,
        fact_recall=fact_recall,
    )
