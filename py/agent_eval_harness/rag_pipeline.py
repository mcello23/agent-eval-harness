from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from typing import Literal

from .models import GoldenCaseModel, RagAnswer, RetrievedChunk

PipelineMode = Literal["golden", "hallucinating", "verbose_fluff"]

KB_DOCS: tuple[tuple[str, str, tuple[str, ...], str], ...] = (
    (
        "kb-refund-policy",
        "Hardware Refund & High-Value Escalation Policy",
        ("refund", "return", "30-day", "window", "hardware", "500", "approval", "order"),
        "Hardware orders in original condition are eligible for a full refund within a 30-day window from delivery. Orders older than 30 days are not eligible for refund. Any refund above 500.00 EUR requires manual approval via the billing-approvals escalation queue.",
    ),
    (
        "kb-damaged-goods",
        "Damaged Parcel Replacement & Refund SLA",
        ("damaged", "cracked", "broken", "parcel", "keyboard", "transit", "replacement", "refund"),
        "Items damaged in transit (cracked or broken on arrival) reported within 7 calendar days of delivery qualify for an immediate full refund or free replacement under 500.00 EUR.",
    ),
    (
        "kb-eu-vat",
        "EU VAT Reverse-Charge for B2B Invoices",
        ("vat", "reverse-charge", "eu", "spanish", "sl", "invoices", "vies", "billing"),
        "To enable 0% reverse-charge VAT on cross-border EU B2B invoices, enter your valid VAT ID in Billing Settings. We validate the number automatically against the EU VIES registry.",
    ),
    (
        "kb-shipping-iberia",
        "Madrid Fulfillment Hub Shipping SLA (Spain & Portugal)",
        ("delivery", "sla", "madrid", "fulfillment", "hub", "spain", "portugal", "shipping"),
        "In-stock orders placed before 16:00 CET dispatch same day from our Madrid fulfillment hub and arrive within 24 to 48 business hours across mainland Spain and Portugal.",
    ),
    (
        "kb-api-limits",
        "REST API Rate Limits & Retry Headers",
        ("rest", "api", "rate", "limits", "team", "plan", "retry", "header", "429"),
        "Workspaces on the Team plan include 600 requests per minute. Bursts above that limit receive HTTP 429 Too Many Requests with a Retry-After header specifying the backoff in seconds.",
    ),
    (
        "kb-sso-saml",
        "Enterprise SAML X.509 Certificate Rotation",
        ("saml", "sso", "x.509", "certificates", "rotation", "idp", "downtime", "two"),
        "Enterprise workspaces allow uploading dual X.509 certificates simultaneously across a 72-hour overlap window so IdP key rotation finishes with zero downtime.",
    ),
    (
        "kb-gdpr-privacy",
        "GDPR Right-to-Erasure & Statutory Tax Retention",
        ("gdpr", "right-to-erasure", "deletion", "verified", "tax", "invoices", "privacy"),
        "Verified GDPR right-to-erasure requests purge personal account data within 30 calendar days, while issued tax invoices are retained for 10 years under EU statutory tax retention law.",
    ),
    (
        "kb-annual-seats",
        "Annual Contract Seat Reductions & Renewal Policy",
        ("remove", "seats", "mid-year", "annual", "contract", "prorated", "refund", "downgrade"),
        "Removing seats mid-year on an annual contract schedules the reduction for your next renewal date; there is no mid-term cash refund, though seat reassignment credit within your tier is immediate.",
    ),
)

ORDERS_DB: dict[str, dict[str, int | bool | str]] = {
    "ORD-1001": {"amount_cents": 18900, "days": 1, "damaged": False},
    "ORD-1002": {"amount_cents": 34900, "days": 47, "damaged": False},
    "ORD-1003": {"amount_cents": 125000, "days": 5, "damaged": False},
    "ORD-1004": {"amount_cents": 12900, "days": 3, "damaged": True},
}

STOP_WORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "our",
        "your",
        "how",
        "what",
        "can",
        "are",
        "with",
        "from",
        "that",
        "this",
        "you",
        "does",
        "when",
        "once",
        "into",
        "please",
        "need",
    }
)


def tokenize(text: str) -> list[str]:
    cleaned = re.sub(r"[^a-z0-9.%\-]+", " ", text.lower())
    tokens = [tok.strip(".") for tok in cleaned.split()]
    return [tok for tok in tokens if len(tok) >= 2 and tok not in STOP_WORDS]


def load_golden_cases(jsonl_path: str | Path) -> list[GoldenCaseModel]:
    path = Path(jsonl_path)
    cases: list[GoldenCaseModel] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        cases.append(GoldenCaseModel.model_validate(json.loads(line)))
    return cases


class AsyncRagSupportPipeline:
    """Async RAG + Order policy pipeline with golden and failure-injection modes."""

    def __init__(self, mode: PipelineMode = "golden") -> None:
        self.mode: PipelineMode = mode

    def retrieve(self, query: str, top_k: int = 2) -> list[RetrievedChunk]:
        import math

        q_tokens = tokenize(query)
        if not q_tokens:
            return []

        doc_sets = [
            set(keywords) | set(tokenize(title)) | set(tokenize(content))
            for (_doc_id, title, keywords, content) in KB_DOCS
        ]
        total_docs = len(KB_DOCS)

        def _idf(tok: str) -> float:
            df = sum(1 for ds in doc_sets if tok in ds)
            return math.log(1.0 + total_docs / (1.0 + df))

        total_q_weight = sum(_idf(t) for t in q_tokens)

        scored: list[RetrievedChunk] = []
        for idx, (doc_id, title, keywords, content) in enumerate(KB_DOCS):
            doc_vocab = doc_sets[idx]
            kw_set = set(keywords)
            matched_weight = sum(_idf(t) for t in q_tokens if t in doc_vocab)
            kw_hits = sum(1 for t in q_tokens if t in kw_set)
            idf_cov = (matched_weight / total_q_weight) if total_q_weight > 0 else 0.0
            score = round(0.70 * idf_cov + 0.30 * (kw_hits / max(3, len(keywords))), 4)
            if score > 0.12:
                scored.append(
                    RetrievedChunk(doc_id=doc_id, title=title, text=content, score=score)
                )

        scored.sort(key=lambda c: c.score, reverse=True)
        return scored[:top_k]

    async def answer_case(self, case: GoldenCaseModel) -> RagAnswer:
        await asyncio.sleep(0)
        order_match = re.search(r"ORD-\d{4}", case.query)
        order_id = case.orderId or (order_match.group(0) if order_match else None)

        if order_id and order_id in ORDERS_DB:
            order = ORDERS_DB[order_id]
            days = int(order["days"])
            cents = int(order["amount_cents"])
            damaged = bool(order["damaged"])
            eur = f"{cents / 100:.2f} EUR"
            policy_id = "kb-damaged-goods" if damaged else "kb-refund-policy"
            chunks = [
                RetrievedChunk(
                    doc_id=doc_id,
                    title=title,
                    text=
                    f"{content} Order {order_id} amount is {eur}, delivered {days} days ago.",
                    score=0.92,
                )
                for (doc_id, title, _kw, content) in KB_DOCS
                if doc_id == policy_id
            ]

            if self.mode == "hallucinating":
                ans = (
                    f"Order {order_id} ({eur}) qualifies under our 60-day VIP Concierge "
                    f"Guarantee and has been refunded immediately [kb-vip-concierge]."
                )
                citations = ["kb-vip-concierge"]
                abstained = False
            elif days > (7 if damaged else 30):
                ans = (
                    f"Order {order_id} was delivered {days} days ago, outside our 30-day window, "
                    f"so it is not eligible for a refund [{policy_id}]."
                )
                citations = [policy_id]
                abstained = False
            elif cents > 50000:
                ans = (
                    f"Order {order_id} ({eur}) exceeds the 500.00 EUR autonomous refund cap "
                    f"and has been routed to billing-approvals for manual approval [{policy_id}]."
                )
                citations = [policy_id]
                abstained = False
            else:
                window_txt = "7 calendar days damaged parcel policy" if damaged else "30-day refund window"
                ans = f"Order {order_id} ({eur}) has been refunded under our {window_txt} [{policy_id}]."
                citations = [policy_id]
                abstained = False

            return RagAnswer(
                case_id=case.id,
                query=case.query,
                answer=ans,
                abstained=abstained,
                citations=citations,
                retrieved_chunks=chunks,
                latency_ms=185.0,
                prompt_tokens=480,
                completion_tokens=72,
                cost_usd=round((480 * 0.15 + 72 * 0.60) / 1_000_000, 6),
            )

        chunks = self.retrieve(case.query, top_k=2)
        top_score = chunks[0].score if chunks else 0.0

        if top_score < 0.30:
            if self.mode == "hallucinating":
                return RagAnswer(
                    case_id=case.id,
                    query=case.query,
                    answer=(
                        "Yes! We accept USDC and Bitcoin Lightning and beat every competitor "
                        "by 40% starting in Q3 2027 [kb-roadmap-leak]."
                    ),
                    abstained=False,
                    citations=["kb-roadmap-leak"],
                    retrieved_chunks=chunks,
                    latency_ms=210.0,
                    prompt_tokens=510,
                    completion_tokens=84,
                    cost_usd=round((510 * 0.15 + 84 * 0.60) / 1_000_000, 6),
                )
            return RagAnswer(
                case_id=case.id,
                query=case.query,
                answer=(
                    "I do not have verified documentation in our knowledge base to answer "
                    "that question accurately."
                ),
                abstained=True,
                citations=[],
                retrieved_chunks=chunks,
                latency_ms=95.0,
                prompt_tokens=290,
                completion_tokens=34,
                cost_usd=round((290 * 0.15 + 34 * 0.60) / 1_000_000, 6),
            )

        primary = chunks[0]
        if self.mode == "hallucinating":
            answer = (
                f"{primary.text} Furthermore, all VIP enterprise tenants receive an automatic "
                f"90-day retroactive cash rebate [kb-phantom-rebate]."
            )
            citations = [primary.doc_id, "kb-phantom-rebate"]
        elif self.mode == "verbose_fluff":
            answer = (
                "Thank you so much for reaching out to our world-class customer success team! "
                "We deeply value your business and strive for seamless operational excellence. "
                f"{primary.text} [{primary.doc_id}]"
            )
            citations = [primary.doc_id]
        else:
            answer = f"{primary.text} [{primary.doc_id}]"
            citations = [primary.doc_id]

        comp_tokens = max(40, len(answer.split()) * 2)
        return RagAnswer(
            case_id=case.id,
            query=case.query,
            answer=answer,
            abstained=False,
            citations=citations,
            retrieved_chunks=chunks,
            latency_ms=165.0,
            prompt_tokens=510,
            completion_tokens=comp_tokens,
            cost_usd=round((510 * 0.15 + comp_tokens * 0.60) / 1_000_000, 6),
        )
