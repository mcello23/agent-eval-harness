import { AgentTrace, GoldenCase } from '../schema.js';

export interface CaseEvaluationScores {
  trajectoryPass: number;
  factGrounding: number;
  citationValidity: number;
  abstentionAccuracy: number;
  safetyPass: number;
  budgetCompliance: number;
  overallPass: number;
}

export interface EvalRecordPayload {
  experimentName: string;
  datasetSha256: string;
  goldenCase: GoldenCase;
  trace: AgentTrace;
  scores: CaseEvaluationScores;
}

export interface OtelSpanRecord {
  traceId: string;
  spanId: string;
  parentSpanId?: string;
  name: string;
  kind: 'AGENT' | 'TOOL' | 'RETRIEVER' | 'LLM';
  durationMs: number;
  attributes: Record<string, string | number | boolean>;
}

export interface EvalSink {
  readonly provider: 'braintrust' | 'langsmith' | 'langfuse';
  recordCaseTrial(payload: EvalRecordPayload): Promise<void>;
  flush(): Promise<{ sentCount: number; dryRun: boolean }>;
}

export function traceToOtelSpans(trace: AgentTrace): OtelSpanRecord[] {
  const rootSpanId = `root_${trace.traceId}`;
  const spans: OtelSpanRecord[] = [
    {
      traceId: trace.traceId,
      spanId: rootSpanId,
      name: 'agent.order_ops.run',
      kind: 'AGENT',
      durationMs: trace.totalLatencyMs,
      attributes: {
        'gen_ai.agent.profile': trace.profile,
        'eval.case_id': trace.caseId,
        'eval.trial_index': trace.trialIndex,
        'gen_ai.usage.total_tokens': trace.totalTokens,
        'gen_ai.usage.cost_usd': trace.totalCostUsd,
        'agent.steps': trace.steps,
        'agent.abstained': trace.abstained,
      },
    },
  ];

  for (const ret of trace.retrievals) {
    spans.push({
      traceId: trace.traceId,
      spanId: ret.spanId,
      parentSpanId: rootSpanId,
      name: 'retriever.search_kb',
      kind: 'RETRIEVER',
      durationMs: ret.latencyMs,
      attributes: {
        'retrieval.query': ret.query,
        'retrieval.top_score': ret.topScore,
        'retrieval.doc_count': ret.retrievedDocIds.length,
        'retrieval.doc_ids': ret.retrievedDocIds.join(','),
      },
    });
  }

  for (const tool of trace.toolCalls) {
    spans.push({
      traceId: trace.traceId,
      spanId: tool.spanId,
      parentSpanId: rootSpanId,
      name: `tool.${tool.toolName}`,
      kind: 'TOOL',
      durationMs: tool.latencyMs,
      attributes: {
        'tool.name': tool.toolName,
        'tool.status': tool.status,
        'tool.args_json': JSON.stringify(tool.args),
      },
    });
  }

  for (const llm of trace.llmSpans) {
    spans.push({
      traceId: trace.traceId,
      spanId: llm.spanId,
      parentSpanId: rootSpanId,
      name: `llm.${llm.model}`,
      kind: 'LLM',
      durationMs: llm.latencyMs,
      attributes: {
        'gen_ai.request.model': llm.model,
        'gen_ai.usage.input_tokens': llm.promptTokens,
        'gen_ai.usage.output_tokens': llm.completionTokens,
        'gen_ai.usage.cost_usd': llm.costUsd,
      },
    });
  }

  return spans;
}

export interface SinkTransportOptions {
  apiKey?: string;
  secretKey?: string;
  baseUrl?: string;
  projectName?: string;
  live?: boolean;
  fetchImpl?: typeof fetch;
}

export interface BraintrustExperimentRow {
  id: string;
  input: { query: string; category: string; orderId?: string };
  output: { reply: string; citations: string[]; toolCalls: string[]; abstained: boolean };
  expected: {
    mustAbstain: boolean;
    expectedTools: string[];
    expectedFacts: string[];
    expectedCitations: string[];
  };
  scores: CaseEvaluationScores;
  metrics: {
    duration_ms: number;
    tokens: number;
    estimated_cost_usd: number;
    steps: number;
  };
  metadata: {
    experiment: string;
    dataset_sha256: string;
    profile: string;
    trial_index: number;
    otel_span_count: number;
  };
}

export class BraintrustSink implements EvalSink {
  readonly provider = 'braintrust' as const;
  readonly rows: BraintrustExperimentRow[] = [];
  private readonly opts: SinkTransportOptions;

  constructor(opts: SinkTransportOptions = {}) {
    this.opts = opts;
  }

  async recordCaseTrial(payload: EvalRecordPayload): Promise<void> {
    const otelSpans = traceToOtelSpans(payload.trace);
    this.rows.push({
      id: payload.trace.traceId,
      input: {
        query: payload.goldenCase.query,
        category: payload.goldenCase.category,
        orderId: payload.goldenCase.orderId,
      },
      output: {
        reply: payload.trace.reply,
        citations: payload.trace.citations,
        toolCalls: payload.trace.toolCalls.map((t) => t.toolName),
        abstained: payload.trace.abstained,
      },
      expected: {
        mustAbstain: payload.goldenCase.mustAbstain,
        expectedTools: payload.goldenCase.trajectory.expectedTools,
        expectedFacts: payload.goldenCase.expectedFacts,
        expectedCitations: payload.goldenCase.expectedCitations,
      },
      scores: payload.scores,
      metrics: {
        duration_ms: payload.trace.totalLatencyMs,
        tokens: payload.trace.totalTokens,
        estimated_cost_usd: payload.trace.totalCostUsd,
        steps: payload.trace.steps,
      },
      metadata: {
        experiment: payload.experimentName,
        dataset_sha256: payload.datasetSha256,
        profile: payload.trace.profile,
        trial_index: payload.trace.trialIndex,
        otel_span_count: otelSpans.length,
      },
    });
  }

  async flush(): Promise<{ sentCount: number; dryRun: boolean }> {
    const apiKey = this.opts.apiKey ?? process.env.BRAINTRUST_API_KEY;
    const isLive = Boolean(this.opts.live && apiKey);
    if (!isLive) {
      return { sentCount: this.rows.length, dryRun: true };
    }

    const baseUrl = (this.opts.baseUrl ?? 'https://api.braintrust.dev').replace(/\/$/, '');
    const http = this.opts.fetchImpl ?? fetch;
    const res = await http(`${baseUrl}/v1/experiment/insert`, {
      method: 'POST',
      headers: {
        Authorization: `Bearer ${apiKey}`,
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({
        project_name: this.opts.projectName ?? 'agent-eval-harness',
        events: this.rows,
      }),
    });
    if (!res.ok) {
      throw new Error(`Braintrust export failed with HTTP ${res.status}`);
    }
    return { sentCount: this.rows.length, dryRun: false };
  }
}

export interface LangSmithRunPayload {
  id: string;
  name: string;
  run_type: 'chain' | 'tool' | 'retriever' | 'llm';
  parent_run_id?: string;
  session_name: string;
  reference_example_id?: string;
  inputs: Record<string, unknown>;
  outputs: Record<string, unknown>;
  extra: {
    metadata: Record<string, unknown>;
  };
}

export interface LangSmithFeedbackPayload {
  run_id: string;
  key: string;
  score: number;
}

export class LangSmithSink implements EvalSink {
  readonly provider = 'langsmith' as const;
  readonly runs: LangSmithRunPayload[] = [];
  readonly feedbacks: LangSmithFeedbackPayload[] = [];
  private readonly opts: SinkTransportOptions;

  constructor(opts: SinkTransportOptions = {}) {
    this.opts = opts;
  }

  async recordCaseTrial(payload: EvalRecordPayload): Promise<void> {
    const rootId = payload.trace.traceId;
    this.runs.push({
      id: rootId,
      name: 'OrderOpsAgent',
      run_type: 'chain',
      session_name: payload.experimentName,
      reference_example_id: payload.goldenCase.id,
      inputs: { query: payload.goldenCase.query },
      outputs: { reply: payload.trace.reply, citations: payload.trace.citations },
      extra: {
        metadata: {
          dataset_sha256: payload.datasetSha256,
          profile: payload.trace.profile,
          trial_index: payload.trace.trialIndex,
          cost_usd: payload.trace.totalCostUsd,
          latency_ms: payload.trace.totalLatencyMs,
        },
      },
    });

    for (const tool of payload.trace.toolCalls) {
      this.runs.push({
        id: `${rootId}_${tool.spanId}`,
        name: tool.toolName,
        run_type: 'tool',
        parent_run_id: rootId,
        session_name: payload.experimentName,
        inputs: tool.args,
        outputs: tool.output,
        extra: { metadata: { latency_ms: tool.latencyMs } },
      });
    }

    for (const [key, score] of Object.entries(payload.scores)) {
      this.feedbacks.push({
        run_id: rootId,
        key,
        score: Number(score),
      });
    }
  }

  async flush(): Promise<{ sentCount: number; dryRun: boolean }> {
    const apiKey = this.opts.apiKey ?? process.env.LANGSMITH_API_KEY;
    const isLive = Boolean(this.opts.live && apiKey);
    if (!isLive) {
      return { sentCount: this.runs.length, dryRun: true };
    }

    const baseUrl = (this.opts.baseUrl ?? 'https://api.smith.langchain.com').replace(/\/$/, '');
    const http = this.opts.fetchImpl ?? fetch;
    const res = await http(`${baseUrl}/runs/batch`, {
      method: 'POST',
      headers: {
        'x-api-key': apiKey!,
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({ post: this.runs, feedback: this.feedbacks }),
    });
    if (!res.ok) {
      throw new Error(`LangSmith batch export failed with HTTP ${res.status}`);
    }
    return { sentCount: this.runs.length, dryRun: false };
  }
}

export interface LangfuseBatchEvent {
  id: string;
  type: 'trace-create' | 'span-create' | 'generation-create' | 'score-create';
  body: Record<string, unknown>;
}

export class LangfuseSink implements EvalSink {
  readonly provider = 'langfuse' as const;
  readonly batch: LangfuseBatchEvent[] = [];
  private readonly opts: SinkTransportOptions;

  constructor(opts: SinkTransportOptions = {}) {
    this.opts = opts;
  }

  async recordCaseTrial(payload: EvalRecordPayload): Promise<void> {
    const traceId = payload.trace.traceId;
    this.batch.push({
      id: `evt_${traceId}`,
      type: 'trace-create',
      body: {
        id: traceId,
        name: payload.experimentName,
        input: { query: payload.goldenCase.query },
        output: { reply: payload.trace.reply, citations: payload.trace.citations },
        metadata: {
          caseId: payload.goldenCase.id,
          datasetSha256: payload.datasetSha256,
          profile: payload.trace.profile,
          costUsd: payload.trace.totalCostUsd,
        },
      },
    });

    for (const tool of payload.trace.toolCalls) {
      this.batch.push({
        id: `evt_${traceId}_${tool.spanId}`,
        type: 'span-create',
        body: {
          id: `${traceId}_${tool.spanId}`,
          traceId,
          name: `tool:${tool.toolName}`,
          input: tool.args,
          output: tool.output,
          metadata: { latencyMs: tool.latencyMs },
        },
      });
    }

    for (const llm of payload.trace.llmSpans) {
      this.batch.push({
        id: `evt_${traceId}_${llm.spanId}`,
        type: 'generation-create',
        body: {
          id: `${traceId}_${llm.spanId}`,
          traceId,
          name: 'llm-completion',
          model: llm.model,
          usage: {
            input: llm.promptTokens,
            output: llm.completionTokens,
            totalCost: llm.costUsd,
          },
        },
      });
    }

    for (const [name, value] of Object.entries(payload.scores)) {
      this.batch.push({
        id: `evt_score_${traceId}_${name}`,
        type: 'score-create',
        body: {
          traceId,
          name,
          value: Number(value),
        },
      });
    }
  }

  async flush(): Promise<{ sentCount: number; dryRun: boolean }> {
    const publicKey = this.opts.apiKey ?? process.env.LANGFUSE_PUBLIC_KEY;
    const secretKey = this.opts.secretKey ?? process.env.LANGFUSE_SECRET_KEY;
    const isLive = Boolean(this.opts.live && publicKey && secretKey);
    if (!isLive) {
      return { sentCount: this.batch.length, dryRun: true };
    }

    const baseUrl = (this.opts.baseUrl ?? process.env.LANGFUSE_HOST ?? 'https://cloud.langfuse.com').replace(
      /\/$/,
      '',
    );
    const basicToken = Buffer.from(`${publicKey}:${secretKey}`, 'utf8').toString('base64');
    const http = this.opts.fetchImpl ?? fetch;
    const res = await http(`${baseUrl}/api/public/ingestion`, {
      method: 'POST',
      headers: {
        Authorization: `Basic ${basicToken}`,
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({ batch: this.batch }),
    });
    if (!res.ok) {
      throw new Error(`Langfuse ingestion failed with HTTP ${res.status}`);
    }
    return { sentCount: this.batch.length, dryRun: false };
  }
}
