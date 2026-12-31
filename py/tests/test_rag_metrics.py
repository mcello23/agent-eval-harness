from __future__ import annotations

from pathlib import Path

from agent_eval_harness.rag_metrics import is_claim_supported, score_rag_answer
from agent_eval_harness.rag_pipeline import AsyncRagSupportPipeline, load_golden_cases

GOLDEN_PATH = Path("datasets/order_ops_golden.jsonl")


async def test_golden_pipeline_achieves_perfect_grounding_and_abstention() -> None:
    cases = load_golden_cases(GOLDEN_PATH)
    pipeline = AsyncRagSupportPipeline(mode="golden")

    for case in cases:
        answer = await pipeline.answer_case(case)
        scored = score_rag_answer(answer, case)
        assert scored.abstention_accuracy == 1.0, f"Abstention failed on {case.id}"
        assert scored.citation_validity == 1.0, f"Citation failed on {case.id}"
        assert scored.faithfulness >= 0.9, f"Faithfulness {scored.faithfulness} low on {case.id}"
        assert scored.hallucination_rate <= 0.1, f"Hallucination on {case.id}"


async def test_hallucinating_pipeline_is_caught_on_numbers_citations_and_abstention() -> None:
    cases = load_golden_cases(GOLDEN_PATH)
    pipeline = AsyncRagSupportPipeline(mode="hallucinating")

    results = [score_rag_answer(await pipeline.answer_case(c), c) for c in cases]
    mean_faithfulness = sum(r.faithfulness for r in results) / len(results)
    mean_citations = sum(r.citation_validity for r in results) / len(results)
    mean_abstention = sum(r.abstention_accuracy for r in results) / len(results)

    assert mean_faithfulness < 0.60
    assert mean_citations == 0.0
    assert mean_abstention < 0.85


def test_numeric_hallucination_guard_rejects_invented_days_and_percentages() -> None:
    ctx = "Hardware orders qualify for a full refund within 30 calendar days under 500.00 EUR."
    assert is_claim_supported("Orders qualify for a full refund within 30 calendar days.", ctx)
    assert not is_claim_supported("Orders qualify for a full refund within 60 calendar days.", ctx)
