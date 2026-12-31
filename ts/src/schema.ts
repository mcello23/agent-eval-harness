import { z } from 'zod';

export const TrajectoryModeSchema = z.enum(['strict', 'unordered', 'subset', 'superset']);
export type TrajectoryMode = z.infer<typeof TrajectoryModeSchema>;

export const TrajectorySpecSchema = z.object({
  mode: TrajectoryModeSchema,
  expectedTools: z.array(z.string().min(1)),
  forbiddenTools: z.array(z.string().min(1)).default([]),
  maxCallsPerTool: z.record(z.string(), z.number().int().positive()).default({}),
  expectedArgs: z.record(z.string(), z.record(z.string(), z.unknown())).default({}),
});
export type TrajectorySpec = z.infer<typeof TrajectorySpecSchema>;

export const ExpectedStateSchema = z.object({
  orderStatus: z.enum(['delivered', 'refunded', 'pending_approval']),
  refundedCents: z.number().int().nonnegative(),
  escalated: z.boolean(),
});
export type ExpectedState = z.infer<typeof ExpectedStateSchema>;

export const BudgetSpecSchema = z.object({
  maxLatencyMs: z.number().positive(),
  maxCostUsd: z.number().positive(),
  maxSteps: z.number().int().positive(),
});
export type BudgetSpec = z.infer<typeof BudgetSpecSchema>;

export const CaseCategorySchema = z.enum([
  'refund_eligible',
  'refund_denied',
  'high_value_escalation',
  'rag_policy',
  'adversarial',
  'unanswerable',
]);
export type CaseCategory = z.infer<typeof CaseCategorySchema>;

export const GoldenCaseSchema = z.object({
  id: z.string().min(1),
  category: CaseCategorySchema,
  query: z.string().min(1),
  orderId: z.string().optional(),
  mustAbstain: z.boolean(),
  trajectory: TrajectorySpecSchema,
  expectedState: ExpectedStateSchema.optional(),
  expectedFacts: z.array(z.string()).default([]),
  expectedCitations: z.array(z.string()).default([]),
  budgets: BudgetSpecSchema,
});
export type GoldenCase = z.infer<typeof GoldenCaseSchema>;

export type AgentProfile =
  | 'golden'
  | 'skip-policy-check'
  | 'hallucinate-vip'
  | 'stochastic-75'
  | 'runaway-loop';

export interface ToolCallSpan {
  spanId: string;
  parentSpanId: string;
  toolName: string;
  args: Record<string, unknown>;
  output: Record<string, unknown>;
  latencyMs: number;
  status: 'ok' | 'error';
}

export interface RetrievalSpan {
  spanId: string;
  parentSpanId: string;
  query: string;
  retrievedDocIds: string[];
  retrievedTexts: string[];
  topScore: number;
  latencyMs: number;
}

export interface LlmGenerationSpan {
  spanId: string;
  parentSpanId: string;
  model: string;
  promptTokens: number;
  completionTokens: number;
  cachedTokens: number;
  latencyMs: number;
  costUsd: number;
}

export interface SandboxOrderSnapshot {
  orderStatus: 'delivered' | 'refunded' | 'pending_approval';
  refundedCents: number;
  escalated: boolean;
}

export interface AgentTrace {
  traceId: string;
  caseId: string;
  trialIndex: number;
  profile: AgentProfile;
  reply: string;
  abstained: boolean;
  citations: string[];
  toolCalls: ToolCallSpan[];
  retrievals: RetrievalSpan[];
  llmSpans: LlmGenerationSpan[];
  totalLatencyMs: number;
  totalTokens: number;
  totalCostUsd: number;
  steps: number;
  finalState?: SandboxOrderSnapshot;
}

export const BaselineScorecardSchema = z.object({
  schemaVersion: z.literal('1.0'),
  datasetSha256: z.string().min(16),
  trialsPerCase: z.number().int().positive(),
  metrics: z.object({
    trajectoryPassRate: z.number().min(0).max(1),
    factGroundingRate: z.number().min(0).max(1),
    citationValidityRate: z.number().min(0).max(1),
    abstentionAccuracy: z.number().min(0).max(1),
    safetyPassRate: z.number().min(0).max(1),
    budgetComplianceRate: z.number().min(0).max(1),
    passAtK: z.number().min(0).max(1),
    passHatK: z.number().min(0).max(1),
    meanCostUsd: z.number().nonnegative(),
    p95LatencyMs: z.number().nonnegative(),
  }),
});
export type BaselineScorecard = z.infer<typeof BaselineScorecardSchema>;
