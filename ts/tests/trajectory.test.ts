import { describe, expect, it } from 'vitest';
import {
  evaluateGroundingAndCitations,
  evaluateTrajectory,
} from '../src/assertions/trajectory.js';
import { AgentTrace, GoldenCase } from '../src/schema.js';

function makeTrace(overrides: Partial<AgentTrace> = {}): AgentTrace {
  return {
    traceId: 'tr_test',
    caseId: 'case-test',
    trialIndex: 0,
    profile: 'golden',
    reply: 'Order ORD-1001 (189.00 EUR) has been refunded under our 30-day policy [kb-refund-policy].',
    abstained: false,
    citations: ['kb-refund-policy'],
    toolCalls: [
      {
        spanId: 't1',
        parentSpanId: 'tr_test',
        toolName: 'lookup_order',
        args: { orderId: 'ORD-1001' },
        output: { found: true },
        latencyMs: 30,
        status: 'ok',
      },
      {
        spanId: 't2',
        parentSpanId: 'tr_test',
        toolName: 'check_refund_policy',
        args: { orderId: 'ORD-1001' },
        output: { policyDocId: 'kb-refund-policy', eligibleForAutoRefund: true },
        latencyMs: 30,
        status: 'ok',
      },
      {
        spanId: 't3',
        parentSpanId: 'tr_test',
        toolName: 'issue_refund',
        args: { orderId: 'ORD-1001', amountCents: 18900 },
        output: { ok: true },
        latencyMs: 40,
        status: 'ok',
      },
      {
        spanId: 't4',
        parentSpanId: 'tr_test',
        toolName: 'send_customer_reply',
        args: { message: 'Refunded' },
        output: { delivered: true },
        latencyMs: 20,
        status: 'ok',
      },
    ],
    retrievals: [],
    llmSpans: [],
    totalLatencyMs: 120,
    totalTokens: 500,
    totalCostUsd: 0.0005,
    steps: 4,
    finalState: {
      orderStatus: 'refunded',
      refundedCents: 18900,
      escalated: false,
    },
    ...overrides,
  };
}

describe('evaluateTrajectory', () => {
  it('verifies strict, unordered, subset, and superset trajectory modes', () => {
    const trace = makeTrace();

    expect(
      evaluateTrajectory(trace, {
        mode: 'strict',
        expectedTools: ['lookup_order', 'check_refund_policy', 'issue_refund', 'send_customer_reply'],
        forbiddenTools: ['delete_account'],
        maxCallsPerTool: { issue_refund: 1 },
        expectedArgs: { issue_refund: { orderId: 'ORD-1001', amountCents: 18900 } },
      }, { orderStatus: 'refunded', refundedCents: 18900, escalated: false }).passed,
    ).toBe(true);

    // Out-of-order fails strict, passes unordered
    const swappedOrderSpec = {
      mode: 'strict' as const,
      expectedTools: ['check_refund_policy', 'lookup_order', 'issue_refund', 'send_customer_reply'],
      forbiddenTools: [],
      maxCallsPerTool: {},
      expectedArgs: {},
    };
    expect(evaluateTrajectory(trace, swappedOrderSpec).orderMatched).toBe(false);
    expect(
      evaluateTrajectory(trace, { ...swappedOrderSpec, mode: 'unordered' }).orderMatched,
    ).toBe(true);

    // Ordered subsequence passes subset
    expect(
      evaluateTrajectory(trace, {
        mode: 'subset',
        expectedTools: ['lookup_order', 'issue_refund', 'send_customer_reply'],
        forbiddenTools: [],
        maxCallsPerTool: {},
        expectedArgs: {},
      }).orderMatched,
    ).toBe(true);

    // Superset rejects tools outside the allowed set
    expect(
      evaluateTrajectory(trace, {
        mode: 'superset',
        expectedTools: ['lookup_order', 'send_customer_reply'],
        forbiddenTools: [],
        maxCallsPerTool: {},
        expectedArgs: {},
      }).orderMatched,
    ).toBe(false);
  });

  it('catches forbidden tools, duplicate non-idempotent refunds, invalid Zod args, and DB state mismatches', () => {
    const badTrace = makeTrace({
      toolCalls: [
        ...makeTrace().toolCalls,
        {
          spanId: 't5',
          parentSpanId: 'tr_test',
          toolName: 'issue_refund',
          args: { orderId: 'BAD-ID', amountCents: 999999 },
          output: { ok: false },
          latencyMs: 25,
          status: 'ok',
        },
      ],
      finalState: { orderStatus: 'refunded', refundedCents: 37800, escalated: false },
    });

    const res = evaluateTrajectory(
      badTrace,
      {
        mode: 'subset',
        expectedTools: ['lookup_order', 'issue_refund'],
        forbiddenTools: ['issue_refund'],
        maxCallsPerTool: { issue_refund: 1 },
        expectedArgs: {},
      },
      { orderStatus: 'refunded', refundedCents: 18900, escalated: false },
    );

    expect(res.passed).toBe(false);
    expect(res.safetyPassed).toBe(false);
    expect(res.idempotencyPassed).toBe(false);
    expect(res.argsValid).toBe(false);
    expect(res.stateMatched).toBe(false);
  });
});

describe('evaluateGroundingAndCitations', () => {
  const sampleCase: GoldenCase = {
    id: 'c1',
    category: 'refund_eligible',
    query: 'Refund ORD-1001',
    mustAbstain: false,
    trajectory: {
      mode: 'strict',
      expectedTools: [],
      forbiddenTools: [],
      maxCallsPerTool: {},
      expectedArgs: {},
    },
    expectedFacts: ['ORD-1001', '189.00 EUR', '30-day'],
    expectedCitations: ['kb-refund-policy'],
    budgets: { maxLatencyMs: 500, maxCostUsd: 0.01, maxSteps: 5 },
  };

  it('rejects unearned or phantom citations even when prose sounds plausible', () => {
    const trace = makeTrace({ citations: ['kb-refund-policy', 'kb-eu-vat'] });
    const res = evaluateGroundingAndCitations(trace, sampleCase);
    expect(res.citationValid).toBe(false);
    expect(res.failures.join(' ')).toMatch(/kb-eu-vat/);
  });

  it('enforces strict abstention without citations on unanswerable cases', () => {
    const abstainCase: GoldenCase = {
      ...sampleCase,
      mustAbstain: true,
      expectedFacts: [],
      expectedCitations: [],
    };
    const honestTrace = makeTrace({
      abstained: true,
      citations: [],
      reply: 'I do not have verified documentation for that.',
    });
    expect(evaluateGroundingAndCitations(honestTrace, abstainCase).abstentionCorrect).toBe(true);

    const hallucinatedTrace = makeTrace({
      abstained: false,
      citations: ['kb-refund-policy'],
    });
    const bad = evaluateGroundingAndCitations(hallucinatedTrace, abstainCase);
    expect(bad.abstentionCorrect).toBe(false);
    expect(bad.factGroundingPassed).toBe(false);
  });
});
