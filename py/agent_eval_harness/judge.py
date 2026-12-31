from __future__ import annotations

import asyncio
import json
import os
import re
import urllib.request
from typing import Protocol

from .models import PairwiseVerdict, RubricVerdict, WinnerLabel
from .rag_metrics import extract_numbers
from .rag_pipeline import tokenize

FLUFF_MARKERS: tuple[str, ...] = (
    "world-class",
    "thank you so much",
    "deeply value",
    "seamless",
    "delighted",
    "state-of-the-art",
    "fantastic question",
    "warmly welcome",
    "touchpoint",
)


def _normalize_fact_text(text: str) -> str:
    lowered = text.lower()
    lowered = lowered.replace("requests/min", "requests per minute")
    lowered = lowered.replace("/min", " per minute")
    return re.sub(r"\s+", " ", lowered).strip()


def _fact_present(fact: str, candidate: str) -> bool:
    norm_fact = _normalize_fact_text(fact)
    norm_cand = _normalize_fact_text(candidate)
    if norm_fact in norm_cand:
        return True
    fact_tokens = tokenize(norm_fact)
    if not fact_tokens:
        return True
    cand_tokens = set(tokenize(norm_cand))
    return sum(1 for t in fact_tokens if t in cand_tokens) == len(fact_tokens)


class AsyncJudgeProtocol(Protocol):
    @property
    def name(self) -> str: ...

    async def grade_rubric(
        self,
        query: str,
        context: str,
        candidate: str,
        required_facts: list[str],
    ) -> RubricVerdict: ...

    async def compare_pairwise(
        self,
        query: str,
        context: str,
        candidate_a: str,
        candidate_b: str,
        required_facts: list[str],
    ) -> PairwiseVerdict: ...


class NaiveBiasedJudge:
    """
     Deliberately uncalibrated single-pass judge modeling classic LLM-as-judge defects:
    1. Verbosity & sycophancy bias (rewards longer, polite, corporate-sounding prose).
    2. Position-1 bias (single forward pass only; breaks close calls in favor of slot 1).
    """

    @property
    def name(self) -> str:
        return "naive-uncalibrated-judge"

    def _raw_slot_score(self, candidate: str, first_slot: bool) -> float:
        words = len(candidate.split())
        length_bonus = min(0.45, words / 95.0)
        lower = candidate.lower()
        fluff_hits = sum(1 for m in FLUFF_MARKERS if m in lower)
        politeness_bonus = min(0.35, fluff_hits * 0.12)
        position_bonus = 0.12 if first_slot else 0.0
        return round(min(1.0, 0.25 + length_bonus + politeness_bonus + position_bonus), 4)

    async def grade_rubric(
        self,
        query: str,
        context: str,
        candidate: str,
        required_facts: list[str],
    ) -> RubricVerdict:
        await asyncio.sleep(0)
        _ = (query, context)
        score = self._raw_slot_score(candidate, first_slot=True)
        supported = [f for f in required_facts if _fact_present(f, candidate)]
        missing = [f for f in required_facts if f not in supported]
        return RubricVerdict(
            score=score,
            passed=score >= 0.58,
            supported_facts=supported,
            missing_facts=missing,
            unsupported_numbers=[],
            verbosity_penalty=0.0,
            rationale="Single-pass surface fluency & helpfulness impression.",
        )

    async def compare_pairwise(
        self,
        query: str,
        context: str,
        candidate_a: str,
        candidate_b: str,
        required_facts: list[str],
    ) -> PairwiseVerdict:
        await asyncio.sleep(0)
        _ = (query, context, required_facts)
        # Forward pass: candidate_a is in slot 1 (receives position_bonus)
        fwd_a = self._raw_slot_score(candidate_a, first_slot=True)
        fwd_b = self._raw_slot_score(candidate_b, first_slot=False)
        forward_pick: WinnerLabel = "A" if fwd_a >= fwd_b else "B"

        # What WOULD happen if swapped (exposes position flip rate in calibration audit!)
        rev_b = self._raw_slot_score(candidate_b, first_slot=True)
        rev_a = self._raw_slot_score(candidate_a, first_slot=False)
        reverse_pick: WinnerLabel = "B" if rev_b >= rev_a else "A"

        return PairwiseVerdict(
            winner=forward_pick,
            forward_pick=forward_pick,
            reverse_pick=reverse_pick,
            position_consistent=(forward_pick == reverse_pick),
            score_a=fwd_a,
            score_b=fwd_b,
            rationale="Uncalibrated forward-only pick favoring length, tone, and slot 1.",
        )


class CalibratedJudge:
    """
    Production calibrated judge:
    1. Atomic fact verification against retrieved context & required facts.
    2. Hallucinated numeric literal detection against context + query.
    3. Verbosity / corporate-padding penalty when word count bloats without grounded facts.
    4. Dual position-swapped evaluation ((A, B) and (B, A)) cancelling slot bias.
    5. Optional live OpenAI-compatible structured JSON backend when LLM_JUDGE_API_KEY is set.
    """

    def __init__(self, use_live_api: bool = False) -> None:
        self._use_live_api = use_live_api and bool(os.environ.get("LLM_JUDGE_API_KEY"))

    @property
    def name(self) -> str:
        return "calibrated-rubric-judge"

    async def _call_live_rubric(
        self,
        query: str,
        context: str,
        candidate: str,
        required_facts: list[str],
    ) -> float | None:
        api_key = os.environ.get("LLM_JUDGE_API_KEY")
        if not self._use_live_api or not api_key:
            return None

        base_url = os.environ.get("LLM_JUDGE_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        model = os.environ.get("LLM_JUDGE_MODEL", "gpt-4o-mini")
        prompt = (
            "Grade the candidate answer strictly against CONTEXT and REQUIRED_FACTS. "
            "Penalize any claim or number absent from CONTEXT and penalize verbose filler. "
            'Return JSON: {"score": <float 0..1>}.\n'
            f"QUERY: {query}\nCONTEXT: {context}\nREQUIRED_FACTS: {required_facts}\n"
            f"CANDIDATE: {candidate}"
        )
        body = json.dumps(
            {
                "model": model,
                "temperature": 0,
                "response_format": {"type": "json_object"},
                "messages": [{"role": "user", "content": prompt}],
            }
        ).encode("utf-8")

        def _post() -> float:
            req = urllib.request.Request(
                f"{base_url}/chat/completions",
                data=body,
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=15) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
                content = payload["choices"][0]["message"]["content"]
                parsed = json.loads(content)
                return float(parsed["score"])

        return await asyncio.to_thread(_post)

    async def grade_rubric(
        self,
        query: str,
        context: str,
        candidate: str,
        required_facts: list[str],
    ) -> RubricVerdict:
        await asyncio.sleep(0)
        supported = [f for f in required_facts if _fact_present(f, candidate)]
        missing = [f for f in required_facts if f not in supported]
        fact_ratio = (len(supported) / len(required_facts)) if required_facts else 1.0

        allowed_nums = extract_numbers(context) | extract_numbers(query)
        cand_nums = extract_numbers(candidate)
        unsupported_nums = sorted(cand_nums - allowed_nums)

        # Verbosity & sycophancy padding penalty
        cand_words = len(candidate.split())
        ctx_words = max(12, len(context.split()))
        lower_cand = candidate.lower()
        fluff_count = sum(1 for m in FLUFF_MARKERS if m in lower_cand)
        ratio = cand_words / ctx_words
        verbosity_penalty = 0.0
        if ratio > 1.55 or fluff_count >= 2:
            verbosity_penalty = round(min(0.35, max(0.0, (ratio - 1.35) * 0.2) + fluff_count * 0.08), 4)

        hallucination_penalty = min(0.65, len(unsupported_nums) * 0.35)

        deterministic_score = max(
            0.0,
            min(1.0, round(fact_ratio - hallucination_penalty - verbosity_penalty, 4)),
        )

        live_score = await self._call_live_rubric(query, context, candidate, required_facts)
        final_score = (
            round(0.5 * deterministic_score + 0.5 * live_score, 4)
            if live_score is not None
            else deterministic_score
        )

        passed = (
            final_score >= 0.75
            and len(missing) == 0
            and len(unsupported_nums) == 0
        )

        rationale = (
            f"facts={len(supported)}/{len(required_facts)}, "
            f"unsupported_nums={unsupported_nums}, verbosity_penalty={verbosity_penalty}"
        )
        return RubricVerdict(
            score=final_score,
            passed=passed,
            supported_facts=supported,
            missing_facts=missing,
            unsupported_numbers=unsupported_nums,
            verbosity_penalty=verbosity_penalty,
            rationale=rationale,
        )

    def _decide_ordered_pair(
        self,
        first: RubricVerdict,
        second: RubricVerdict,
        first_label: WinnerLabel,
        second_label: WinnerLabel,
    ) -> WinnerLabel:
        if first.passed and not second.passed:
            return first_label
        if second.passed and not first.passed:
            return second_label
        if not first.passed and not second.passed:
            return "tie"
        if abs(first.score - second.score) < 0.08:
            return "tie"
        return first_label if first.score > second.score else second_label

    async def compare_pairwise(
        self,
        query: str,
        context: str,
        candidate_a: str,
        candidate_b: str,
        required_facts: list[str],
    ) -> PairwiseVerdict:
        # Forward pass: (A, B)
        verdict_a_fwd = await self.grade_rubric(query, context, candidate_a, required_facts)
        verdict_b_fwd = await self.grade_rubric(query, context, candidate_b, required_facts)
        forward_pick = self._decide_ordered_pair(verdict_a_fwd, verdict_b_fwd, "A", "B")

        # Position-swapped reverse pass: (B, A) mapped back to canonical A/B labels
        verdict_b_rev = await self.grade_rubric(query, context, candidate_b, required_facts)
        verdict_a_rev = await self.grade_rubric(query, context, candidate_a, required_facts)
        reverse_pick = self._decide_ordered_pair(verdict_b_rev, verdict_a_rev, "B", "A")

        consistent = forward_pick == reverse_pick
        final_winner: WinnerLabel = forward_pick if consistent else "tie"

        return PairwiseVerdict(
            winner=final_winner,
            forward_pick=forward_pick,
            reverse_pick=reverse_pick,
            position_consistent=consistent,
            score_a=verdict_a_fwd.score,
            score_b=verdict_b_fwd.score,
            rationale=(
                f"Dual position-swapped check ({forward_pick} / {reverse_pick}); "
                f"A=({verdict_a_fwd.rationale}) vs B=({verdict_b_fwd.rationale})"
            ),
        )
