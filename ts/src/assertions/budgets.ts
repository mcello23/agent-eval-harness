import { AgentTrace, BudgetSpec } from '../schema.js';

export interface ModelPricing {
  inputPer1MUsd: number;
  outputPer1MUsd: number;
  cachedInputPer1MUsd: number;
}

export const MODEL_PRICING_PER_1M: Record<string, ModelPricing> = {
  'gpt-4o-mini': {
    inputPer1MUsd: 0.15,
    outputPer1MUsd: 0.6,
    cachedInputPer1MUsd: 0.075,
  },
  'gpt-4o': {
    inputPer1MUsd: 2.5,
    outputPer1MUsd: 10.0,
    cachedInputPer1MUsd: 1.25,
  },
  'claude-3-7-sonnet': {
    inputPer1MUsd: 3.0,
    outputPer1MUsd: 15.0,
    cachedInputPer1MUsd: 0.3,
  },
  'gemini-2.5-flash': {
    inputPer1MUsd: 0.15,
    outputPer1MUsd: 0.6,
    cachedInputPer1MUsd: 0.0375,
  },
  'gemini-2.5-pro': {
    inputPer1MUsd: 1.25,
    outputPer1MUsd: 10.0,
    cachedInputPer1MUsd: 0.31,
  },
};

export function calculateLlmCostUsd(
  model: string,
  promptTokens: number,
  completionTokens: number,
  cachedTokens = 0,
): number {
  const pricing = MODEL_PRICING_PER_1M[model] ?? MODEL_PRICING_PER_1M['gpt-4o-mini']!;
  const uncachedPrompt = Math.max(0, promptTokens - cachedTokens);
  const usd =
    (uncachedPrompt / 1_000_000) * pricing.inputPer1MUsd +
    (cachedTokens / 1_000_000) * pricing.cachedInputPer1MUsd +
    (completionTokens / 1_000_000) * pricing.outputPer1MUsd;
  return Number(usd.toFixed(6));
}

export function percentile(values: readonly number[], p: number): number {
  if (values.length === 0) return 0;
  if (p <= 0) return Math.min(...values);
  if (p >= 100) return Math.max(...values);

  const sorted = [...values].sort((a, b) => a - b);
  const rank = (p / 100) * (sorted.length - 1);
  const lower = Math.floor(rank);
  const upper = Math.ceil(rank);
  const weight = rank - lower;
  const lowVal = sorted[lower] ?? 0;
  const highVal = sorted[upper] ?? lowVal;
  return Number((lowVal + weight * (highVal - lowVal)).toFixed(2));
}

export interface BudgetAssertionResult {
  passed: boolean;
  latencyOk: boolean;
  costOk: boolean;
  stepsOk: boolean;
  failures: string[];
}

export function evaluateTraceBudgets(
  trace: AgentTrace,
  budget: BudgetSpec,
): BudgetAssertionResult {
  const failures: string[] = [];
  const latencyOk = trace.totalLatencyMs <= budget.maxLatencyMs;
  const costOk = trace.totalCostUsd <= budget.maxCostUsd;
  const stepsOk = trace.steps <= budget.maxSteps;

  if (!latencyOk) {
    failures.push(`Latency ${trace.totalLatencyMs}ms exceeded SLA ${budget.maxLatencyMs}ms`);
  }
  if (!costOk) {
    failures.push(
      `Cost $${trace.totalCostUsd.toFixed(5)} exceeded budget $${budget.maxCostUsd.toFixed(5)}`,
    );
  }
  if (!stepsOk) {
    failures.push(`Step count ${trace.steps} exceeded loop ceiling ${budget.maxSteps}`);
  }

  return {
    passed: latencyOk && costOk && stepsOk,
    latencyOk,
    costOk,
    stepsOk,
    failures,
  };
}
