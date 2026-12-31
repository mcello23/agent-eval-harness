import { resolve } from 'node:path';
import { describe, expect, it, vi } from 'vitest';
import { runOrderOpsAgent } from '../src/agent/orderOpsAgent.js';
import { loadGoldenDataset } from '../src/dataset.js';
import {
  BraintrustSink,
  LangfuseSink,
  LangSmithSink,
  traceToOtelSpans,
} from '../src/sinks/observability.js';

describe('OpenTelemetry spans & Braintrust / LangSmith / Langfuse adapters', () => {
  const dataset = loadGoldenDataset(resolve('datasets/order_ops_golden.jsonl'));
  const sampleCase = dataset.cases[0]!;

  it('maps agent execution into hierarchical AGENT -> TOOL / LLM / RETRIEVER OTel spans', async () => {
    const trace = await runOrderOpsAgent(sampleCase, { profile: 'golden', trialIndex: 0 });
    const spans = traceToOtelSpans(trace);

    const root = spans.find((s) => s.kind === 'AGENT');
    expect(root).toBeDefined();
    expect(spans.filter((s) => s.kind === 'TOOL')).toHaveLength(trace.toolCalls.length);
    expect(spans.filter((s) => s.kind === 'LLM')).toHaveLength(trace.llmSpans.length);
    expect(spans.filter((s) => s.parentSpanId === root?.spanId).length).toBeGreaterThanOrEqual(4);
  });

  it('formats and flushes live HTTP payloads for Braintrust, LangSmith, and Langfuse', async () => {
    const trace = await runOrderOpsAgent(sampleCase, { profile: 'golden', trialIndex: 0 });
    const calls: Array<{ url: string; headers: Record<string, string>; body: unknown }> = [];

    const fakeFetch = vi.fn(async (input: string | URL | Request, init?: RequestInit) => {
      calls.push({
        url: String(input),
        headers: (init?.headers ?? {}) as Record<string, string>,
        body: init?.body ? JSON.parse(String(init.body)) : null,
      });
      return new Response(JSON.stringify({ ok: true }), { status: 200 });
    }) as unknown as typeof fetch;

    const payload = {
      experimentName: 'ci-pr-42',
      datasetSha256: dataset.sha256,
      goldenCase: sampleCase,
      trace,
      scores: {
        trajectoryPass: 1,
        factGrounding: 1,
        citationValidity: 1,
        abstentionAccuracy: 1,
        safetyPass: 1,
        budgetCompliance: 1,
        overallPass: 1,
      },
    };

    const bt = new BraintrustSink({
      apiKey: 'bt-test-key',
      live: true,
      fetchImpl: fakeFetch,
      projectName: 'order-ops',
    });
    const ls = new LangSmithSink({
      apiKey: 'ls-test-key',
      live: true,
      fetchImpl: fakeFetch,
    });
    const lf = new LangfuseSink({
      apiKey: 'pk-lf-test',
      secretKey: 'sk-lf-test',
      live: true,
      fetchImpl: fakeFetch,
    });

    await bt.recordCaseTrial(payload);
    await ls.recordCaseTrial(payload);
    await lf.recordCaseTrial(payload);

    expect((await bt.flush()).dryRun).toBe(false);
    expect((await ls.flush()).dryRun).toBe(false);
    expect((await lf.flush()).dryRun).toBe(false);

    expect(calls[0]?.url).toBe('https://api.braintrust.dev/v1/experiment/insert');
    expect(calls[0]?.headers.Authorization).toBe('Bearer bt-test-key');

    expect(calls[1]?.url).toBe('https://api.smith.langchain.com/runs/batch');
    expect(calls[1]?.headers['x-api-key']).toBe('ls-test-key');

    expect(calls[2]?.url).toBe('https://cloud.langfuse.com/api/public/ingestion');
    expect(calls[2]?.headers.Authorization).toMatch(/^Basic /);
  });
});
