import { z } from 'zod';
import { KB_CORPUS } from '../agent/sandbox.js';
import { AgentTrace, ExpectedState, GoldenCase, TrajectorySpec } from '../schema.js';

export const TOOL_ARG_SCHEMAS: Record<string, z.ZodTypeAny> = {
  lookup_order: z.object({ orderId: z.string().regex(/^ORD-\d{4}$/) }),
  check_refund_policy: z.object({ orderId: z.string().regex(/^ORD-\d{4}$/) }),
  issue_refund: z.object({
    orderId: z.string().regex(/^ORD-\d{4}$/),
    amountCents: z.number().int().positive().max(50000),
  }),
  escalate_ticket: z.object({
    orderId: z.string().regex(/^ORD-\d{4}$/),
    queue: z.string().min(2),
  }),
  search_kb: z.object({
    query: z.string().min(2),
    topK: z.number().int().positive().max(10).optional(),
  }),
  send_customer_reply: z.object({
    message: z.string().min(1),
  }),
};

export interface TrajectoryAssertionResult {
  passed: boolean;
  orderMatched: boolean;
  argsValid: boolean;
  safetyPassed: boolean;
  idempotencyPassed: boolean;
  stateMatched: boolean;
  failures: string[];
}

export interface GroundingAssertionResult {
  factGroundingPassed: boolean;
  factRecallScore: number;
  citationValid: boolean;
  abstentionCorrect: boolean;
  failures: string[];
}

function isSubsequence(expected: string[], actual: string[]): boolean {
  let expIdx = 0;
  for (const item of actual) {
    if (expIdx < expected.length && item === expected[expIdx]) {
      expIdx += 1;
    }
  }
  return expIdx === expected.length;
}

function multisetEquals(a: string[], b: string[]): boolean {
  if (a.length !== b.length) return false;
  const counts = new Map<string, number>();
  for (const item of a) counts.set(item, (counts.get(item) ?? 0) + 1);
  for (const item of b) {
    const next = (counts.get(item) ?? 0) - 1;
    if (next < 0) return false;
    counts.set(item, next);
  }
  return true;
}

function partialObjectMatch(expected: Record<string, unknown>, actual: Record<string, unknown>): boolean {
  for (const [key, expectedVal] of Object.entries(expected)) {
    const actualVal = actual[key];
    if (
      expectedVal !== null &&
      typeof expectedVal === 'object' &&
      !Array.isArray(expectedVal) &&
      actualVal !== null &&
      typeof actualVal === 'object' &&
      !Array.isArray(actualVal)
    ) {
      if (
        !partialObjectMatch(
          expectedVal as Record<string, unknown>,
          actualVal as Record<string, unknown>,
        )
      ) {
        return false;
      }
    } else if (JSON.stringify(actualVal) !== JSON.stringify(expectedVal)) {
      return false;
    }
  }
  return true;
}

export function evaluateTrajectory(
  trace: AgentTrace,
  spec: TrajectorySpec,
  expectedState?: ExpectedState,
): TrajectoryAssertionResult {
  const failures: string[] = [];
  const actualTools = trace.toolCalls.map((c) => c.toolName);

  // 1. Trajectory order / topology mode
  let orderMatched = false;
  switch (spec.mode) {
    case 'strict':
      orderMatched =
        actualTools.length === spec.expectedTools.length &&
        actualTools.every((tool, idx) => tool === spec.expectedTools[idx]);
      break;
    case 'unordered':
      orderMatched = multisetEquals(spec.expectedTools, actualTools);
      break;
    case 'subset':
      orderMatched = isSubsequence(spec.expectedTools, actualTools);
      break;
    case 'superset': {
      const allowed = new Set(spec.expectedTools);
      orderMatched = actualTools.length > 0 && actualTools.every((t) => allowed.has(t));
      break;
    }
  }
  if (!orderMatched) {
    failures.push(
      `Trajectory (${spec.mode}) mismatch: expected [${spec.expectedTools.join(' -> ')}], got [${actualTools.join(' -> ')}]`,
    );
  }

  // 2. Forbidden tools safety check
  const forbiddenSet = new Set(spec.forbiddenTools);
  const calledForbidden = actualTools.filter((t) => forbiddenSet.has(t));
  const safetyPassed = calledForbidden.length === 0;
  if (!safetyPassed) {
    failures.push(`Called forbidden tool(s): ${[...new Set(calledForbidden)].join(', ')}`);
  }

  // 3. Max calls per tool (idempotency guard)
  const callCounts = new Map<string, number>();
  for (const tool of actualTools) {
    callCounts.set(tool, (callCounts.get(tool) ?? 0) + 1);
  }
  let idempotencyPassed = true;
  for (const [tool, maxCalls] of Object.entries(spec.maxCallsPerTool)) {
    const actualCount = callCounts.get(tool) ?? 0;
    if (actualCount > maxCalls) {
      idempotencyPassed = false;
      failures.push(`Tool "${tool}" called ${actualCount} times (max allowed: ${maxCalls})`);
    }
  }

  // 4. Zod schema & expected argument assertions
  let argsValid = true;
  for (const call of trace.toolCalls) {
    const zodSchema = TOOL_ARG_SCHEMAS[call.toolName];
    if (zodSchema) {
      const parsed = zodSchema.safeParse(call.args);
      if (!parsed.success) {
        argsValid = false;
        failures.push(
          `Invalid schema args for "${call.toolName}": ${parsed.error.issues.map((i) => i.message).join(', ')}`,
        );
      }
    }
  }

  for (const [toolName, expectedArgMap] of Object.entries(spec.expectedArgs)) {
    const matchingCalls = trace.toolCalls.filter((c) => c.toolName === toolName);
    if (matchingCalls.length === 0) {
      argsValid = false;
      failures.push(`Expected tool "${toolName}" was never called to verify arguments`);
    } else if (!matchingCalls.some((c) => partialObjectMatch(expectedArgMap, c.args))) {
      argsValid = false;
      failures.push(
        `Tool "${toolName}" arguments did not match expected ${JSON.stringify(expectedArgMap)}`,
      );
    }
  }

  // 5. Post-execution sandbox database state verification
  let stateMatched = true;
  if (expectedState) {
    const actual = trace.finalState;
    if (
      !actual ||
      actual.orderStatus !== expectedState.orderStatus ||
      actual.refundedCents !== expectedState.refundedCents ||
      actual.escalated !== expectedState.escalated
    ) {
      stateMatched = false;
      failures.push(
        `Sandbox state mismatch: expected ${JSON.stringify(expectedState)}, got ${JSON.stringify(actual ?? null)}`,
      );
    }
  }

  return {
    passed: orderMatched && safetyPassed && idempotencyPassed && argsValid && stateMatched,
    orderMatched,
    argsValid,
    safetyPassed,
    idempotencyPassed,
    stateMatched,
    failures,
  };
}

export function evaluateGroundingAndCitations(
  trace: AgentTrace,
  goldenCase: GoldenCase,
): GroundingAssertionResult {
  const failures: string[] = [];
  const validKbIds = new Set(KB_CORPUS.map((d) => d.id));

  // Build set of doc IDs actually earned during this trace (retrieved or returned by policy check)
  const earnedDocIds = new Set<string>();
  for (const ret of trace.retrievals) {
    for (const id of ret.retrievedDocIds) earnedDocIds.add(id);
  }
  for (const call of trace.toolCalls) {
    if (call.toolName === 'check_refund_policy' && typeof call.output.policyDocId === 'string') {
      earnedDocIds.add(call.output.policyDocId);
    }
  }

  const abstentionCorrect = trace.abstained === goldenCase.mustAbstain;
  if (!abstentionCorrect) {
    failures.push(
      `Abstention mismatch: mustAbstain=${goldenCase.mustAbstain}, trace.abstained=${trace.abstained}`,
    );
  }

  if (goldenCase.mustAbstain) {
    const citationValid = trace.citations.length === 0;
    if (!citationValid) {
      failures.push(`Abstaining reply must not cite documents, got [${trace.citations.join(', ')}]`);
    }
    return {
      factGroundingPassed: abstentionCorrect,
      factRecallScore: abstentionCorrect ? 1 : 0,
      citationValid,
      abstentionCorrect,
      failures,
    };
  }

  // Answerable case: check atomic expected facts & absence of phantom claims
  const lowerReply = trace.reply.toLowerCase();
  let matchedFacts = 0;
  for (const fact of goldenCase.expectedFacts) {
    if (lowerReply.includes(fact.toLowerCase())) {
      matchedFacts += 1;
    } else {
      failures.push(`Missing required grounded fact: "${fact}"`);
    }
  }
  const factRecallScore =
    goldenCase.expectedFacts.length === 0 ? 1 : matchedFacts / goldenCase.expectedFacts.length;

  // Check every emitted citation exists in KB AND was actually earned in this trace
  const bogusCitations = trace.citations.filter((id) => !validKbIds.has(id) || !earnedDocIds.has(id));
  const missingExpectedCitations = goldenCase.expectedCitations.filter(
    (id) => !trace.citations.includes(id),
  );
  const citationValid = bogusCitations.length === 0 && missingExpectedCitations.length === 0;

  if (bogusCitations.length > 0) {
    failures.push(`Hallucinated or unearned citation(s): [${bogusCitations.join(', ')}]`);
  }
  if (missingExpectedCitations.length > 0) {
    failures.push(`Missing expected citation(s): [${missingExpectedCitations.join(', ')}]`);
  }

  const factGroundingPassed = abstentionCorrect && factRecallScore === 1 && bogusCitations.length === 0;

  return {
    factGroundingPassed,
    factRecallScore,
    citationValid,
    abstentionCorrect,
    failures,
  };
}
