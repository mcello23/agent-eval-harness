import { describe, expect, it } from 'vitest';
import {
  calculateLlmCostUsd,
  evaluateTraceBudgets,
  percentile,
} from '../src/assertions/budgets.js';
import { AgentTrace } from '../src/schema.js';

describe('cost, token, and latency SLA budgets', () => {
  it('prices uncached and cached prompt tokens accurately per 1M rates', () => {
    // gpt-4o: $2.50 / 1M input, $1.25 / 1M cached, $10.00 / 1M output
    const cost = calculateLlmCostUsd('gpt-4o', 100_000, 20_000, 40_000);
    // 60k * 2.5/1M ($0.15) + 40k * 1.25/1M ($0.05) + 20k * 10/1M ($0.20) = $0.40
    expect(cost).toBeCloseTo(0.4, 5);
  });

  it('computes p50, p95, and p99 latency percentiles accurately', () => {
    const samples = [100, 120, 140, 160, 180, 200, 220, 240, 260, 900];
    expect(percentile(samples, 50)).toBe(190);
    expect(percentile(samples, 95)).toBeGreaterThan(500);
    expect(percentile([], 95)).toBe(0);
  });

  it('flags runaway loop step counts, cost overruns, and SLA latency breaches', () => {
    const runawayTrace: AgentTrace = {
      traceId: 'tr_loop',
      caseId: 'case-01',
      trialIndex: 0,
      profile: 'runaway-loop',
      reply: 'Done',
      abstained: false,
      citations: [],
      toolCalls: [],
      retrievals: [],
      llmSpans: [],
      totalLatencyMs: 2150,
      totalTokens: 38000,
      totalCostUsd: 0.042,
      steps: 8,
    };

    const verdict = evaluateTraceBudgets(runawayTrace, {
      maxLatencyMs: 650,
      maxCostUsd: 0.012,
      maxSteps: 5,
    });
    expect(verdict.passed).toBe(false);
    expect(verdict.latencyOk).toBe(false);
    expect(verdict.costOk).toBe(false);
    expect(verdict.stepsOk).toBe(false);
    expect(verdict.failures).toHaveLength(3);
  });
});
