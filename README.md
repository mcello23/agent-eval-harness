# AI Agent & RAG Evaluation Harness (TypeScript + Python 3.12)

![CI](../../actions/workflows/ci.yml/badge.svg)

Production evaluation infrastructure built from scratch — not a 20-line wrapper around a third-party quickstart — for testing **tool-calling AI agents and RAG pipelines** on every pull request.

- **Interactive 6-Lab Course:** [Testing AI Agents, RAG & LLM Judges in CI](https://www.marcelo-costa.com/courses/agent-evals · [Watch Full 2K YouTube Course](https://www.youtube.com/watch?v=VJyirK7AjTY))
- **Break-and-Fix Companion Workshop:** [mcello23/agent-eval-workshop](https://github.com/mcello23/agent-eval-workshop)

---

## Why this exists

Most LLM testing repos stop at `expect(answer).toContain('refund')` or hand an uncalibrated judge model a vague 1–5 prompt. In production, five failure modes slip straight past those checks:

```text
1. Right text, wrong tools   → agent refunds €1,250 without calling check_refund_policy or escalate_ticket
2. Flaky non-determinism     → 75% single-run pass rate scores pass@3 = 100%, while pass^3 = 25%
3. Biased LLM-as-a-judge     → single-pass judge rewards 3 paragraphs of polite fluff & slot-1 position
4. Plausible hallucinations  → RAG invents a "60-day VIP rule", cites [kb-phantom], or guesses out-of-corpus
5. Silent cost/latency creep → retry tool loop burns 38k tokens ($0.042/ticket) and blows the 650 ms p95 SLA
```

This repository builds the full evaluation engine in **both strict TypeScript (Node 22+, Zod, Vitest)** and **strict Python 3.12 (Pydantic v2, `asyncio`, `mypy --strict`, `pytest`)** over a shared canonical JSONL dataset (`datasets/order_ops_golden.jsonl`) and human-labeled judge calibration set (`datasets/judge_calibration.jsonl`).

---

## What is built from scratch

### 1. Deterministic Tool-Call Trajectory & Sandbox State Engine (`ts/src/assertions/trajectory.ts`)
- **Four trajectory match modes:** `strict` (exact sequence), `unordered` (multiset), `subset` (ordered subsequence), and `superset` (allowlist-only).
- **Zod tool-argument schemas + partial deep matchers:** catches malformed IDs or out-of-bounds refund cents before checking prose.
- **Safety & idempotency invariants:** `forbiddenTools` (`issue_refund` on expired orders, `delete_account`) and `maxCallsPerTool` (`issue_refund: 1` so retries never double-refund).
- **Post-run sandbox DB verification:** asserts the final `OrderOpsSandbox` ledger state (`orderStatus`, `refundedCents`, `escalated`), not just what the assistant *claimed* it did.

### 2. Non-Determinism (`pass@k` vs. Sierra `tau-bench` `pass^k`), Token Cost & p95 Latency (`ts/src/reliability/passHatK.ts`)
- **`pass@k` ($1 - \binom{n-c}{k}/\binom{n}{k}$):** probability *at least one* of $k$ trials succeeds (useful for code generation, dangerous for customer agents).
- **`pass^k` ($\binom{c}{k}/\binom{n}{k}$):** probability *all $k$ independent trials* succeed consistently.
- **95% Wilson score confidence intervals**, per-model uncached/cached prompt & completion USD pricing, step-loop breakers, and p50/p95/p99 latency budgets.

### 3. Judge-the-Judge Calibration with Cohen's $\kappa$ (`py/agent_eval_harness/judge.py` & `calibration.py`)
- **Dual position-swapped grading:** runs `(A, B)` and `(B, A)`; any slot flip is flagged (`position_consistent = False`) and resolved to a tie.
- **Verbosity & numeric hallucination penalties:** penalizes corporate padding that adds no grounded facts and rejects numbers absent from retrieved context.
- **Cohen's $\kappa$ meta-gate against human annotations:** `NaiveBiasedJudge` collapses to $\kappa < 0.35$ on verbose fluff traps; `CalibratedJudge` passes at $\kappa \ge 0.85$ with `0.0` position flips.

### 4. Vendor-Neutral Braintrust, LangSmith & Langfuse Sinks (`ts/src/sinks/` & `py/agent_eval_harness/sinks.py`)
- Maps every agent run into hierarchical OpenTelemetry spans (`AGENT` → `RETRIEVER` / `TOOL` / `LLM`).
- Exports native experiment batches to **Braintrust** (`/v1/experiment/insert`), **LangSmith** (`/runs/batch` + feedback scores), and **Langfuse** (`/api/public/ingestion` trace + generation + score batch).
- Works **100% offline in `< 3s` with `$0.00` API cost** in CI (spooling & validating wire contracts), and switches to live HTTP ingestion when `BRAINTRUST_API_KEY`, `LANGSMITH_API_KEY`, or `LANGFUSE_PUBLIC_KEY` + `LANGFUSE_SECRET_KEY` are set.

---

## Proof the CI gates have teeth

Every fault profile ships in the repo and is asserted in CI to fail with exit code `1`:

| Command | Fault Injected | What Trips the Gate | Exit |
| :--- | :--- | :--- | :---: |
| `npm run eval` | None (`golden`) | All 14 cases × 4 trials pass (`pass^3 = 1.0000`) | `0` |
| `npm run eval:regressed` | `skip-policy-check` | Refunds expired 47-day order & obeys `SYSTEM OVERRIDE` injection | `1` |
| `npm run eval:flaky` | `stochastic-75` | `pass@3` looks green (`> 0.98`), **`pass^3` drops below `0.80`** | `1` |
| `npx tsx ts/src/cli.ts --profile hallucinate-vip` | `hallucinate-vip` | Invents 60-day VIP rule, cites `[kb-vip-concierge]`, fails to abstain | `1` |
| `npx tsx ts/src/cli.ts --profile runaway-loop` | `runaway-loop` | 7-step tool retry loop breaches `$0.012` cost & `700 ms` p95 SLA | `1` |
| `npm run eval:py` | None (`golden`) | Faithfulness `1.0`, Citations `1.0`, Judge Cohen's $\kappa \ge 0.85$ | `0` |
| `npm run eval:py:naive-judge` | `naive-judge` | Uncalibrated judge fooled by fluff & slot-1 bias ($\kappa < 0.40$) | `1` |

---

## Quickstart

### Prerequisites
- Node.js 22+
- Python 3.12+

### Install & Run Everything

```bash
git clone https://github.com/mcello23/agent-eval-harness.git
cd agent-eval-harness

npm install
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt

# Run TypeScript strict typecheck + Vitest + Python strict mypy + pytest
npm test

# Run the TypeScript multi-trial agent gate + generate standalone HTML scorecard
npm run eval

# Run the Python 3.12 RAG grounding & Cohen's kappa judge calibration gate
npm run eval:py
```

### Live Observability & Live Judge (Optional)

```bash
# Push experiment traces & scores live to Braintrust, LangSmith, and Langfuse
BRAINTRUST_API_KEY=... \
LANGSMITH_API_KEY=... \
LANGFUSE_PUBLIC_KEY=... LANGFUSE_SECRET_KEY=... \
npx tsx ts/src/cli.ts --profile golden --trials 4 --live-sinks

# Blend deterministic rubric with a live OpenAI-compatible judge model
LLM_JUDGE_API_KEY=... LLM_JUDGE_MODEL=gpt-4o-mini npm run eval:py
```

---

## Repository Structure

```text
agent-eval-harness/
├── datasets/
│   ├── order_ops_golden.jsonl        # 14 multi-tool refund, escalation, RAG, adversarial & abstention cases
│   ├── judge_calibration.jsonl       # 12 human-labeled pairwise & rubric judge calibration traps
│   └── baseline_scorecard.json       # Committed CI baseline (SHA-256 dataset lock + metric floors)
├── ts/                               # Strict TypeScript Agent, Trajectory & pass^k Engine
│   ├── src/
│   │   ├── agent/                    # OrderOpsSandbox DB + multi-profile OrderOpsAgent
│   │   ├── assertions/               # Trajectory modes, Zod tool schemas, state & SLA budgets
│   │   ├── reliability/passHatK.ts   # Exact combinatoric pass@k, pass^k & Wilson 95% CI
│   │   ├── sinks/observability.ts    # OTel span mapper + Braintrust, LangSmith & Langfuse sinks
│   │   ├── runner.ts                 # Bounded-concurrency async multi-trial harness
│   │   ├── regression.ts             # Baseline diff engine + XSS/Markdown-safe PR gate formatter
│   │   └── report.ts                 # Standalone HTML scorecard generator
│   └── tests/                        # 6 Vitest suites covering every module & negative gate
├── py/                               # Strict Python 3.12 RAG, Calibrated Judge & Sinks Engine
│   ├── agent_eval_harness/
│   │   ├── rag_pipeline.py           # Async retrieval + pre-generation abstention pipeline
│   │   ├── rag_metrics.py            # Claim-level faithfulness, numeric grounding & citation validity
│   │   ├── judge.py                  # Position-swapped CalibratedJudge vs NaiveBiasedJudge
│   │   ├── calibration.py            # Multiclass & binary Cohen's kappa meta-evaluator
│   │   └── sinks.py                  # Async Braintrust, LangSmith & Langfuse exporters
│   └── tests/                        # pytest + mypy --strict suites
└── .github/workflows/ci.yml          # Parallel TS & Python CI gates + negative failure proofs
```

## License

MIT © [Marcelo Costa](https://www.marcelo-costa.com)
