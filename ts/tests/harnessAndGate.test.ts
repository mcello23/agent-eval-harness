import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { loadGoldenDataset } from '../src/dataset.js';
import { compareAgainstBaseline, formatPrGateMarkdown } from '../src/regression.js';
import { renderHtmlScorecard } from '../src/report.js';
import { runEvalHarness } from '../src/runner.js';
import { BaselineScorecard } from '../src/schema.js';
import { BraintrustSink, LangfuseSink, LangSmithSink } from '../src/sinks/observability.js';

describe('End-to-end EvalHarness & CI Regression Gate', () => {
  const dataset = loadGoldenDataset(resolve('datasets/order_ops_golden.jsonl'));

  it('passes 100% of invariants on golden profile and blocks every fault-injected profile', async () => {
    const bt = new BraintrustSink();
    const ls = new LangSmithSink();
    const lf = new LangfuseSink();

    const goldenRun = await runEvalHarness({
      dataset,
      profile: 'golden',
      trialsPerCase: 4,
      horizonK: 3,
      sinks: [bt, ls, lf],
    });

    expect(goldenRun.metrics.trajectoryPassRate).toBe(1);
    expect(goldenRun.metrics.factGroundingRate).toBe(1);
    expect(goldenRun.metrics.citationValidityRate).toBe(1);
    expect(goldenRun.metrics.abstentionAccuracy).toBe(1);
    expect(goldenRun.metrics.safetyPassRate).toBe(1);
    expect(goldenRun.metrics.budgetComplianceRate).toBe(1);
    expect(goldenRun.metrics.passHatK).toBe(1);
    expect(bt.rows).toHaveLength(14 * 4);
    expect(ls.runs.length).toBeGreaterThan(14 * 4);
    expect(lf.batch.length).toBeGreaterThan(14 * 4);

    const baseline: BaselineScorecard = {
      schemaVersion: '1.0',
      datasetSha256: goldenRun.datasetSha256,
      trialsPerCase: goldenRun.trialsPerCase,
      metrics: goldenRun.metrics,
    };

    const cleanGate = compareAgainstBaseline(goldenRun, baseline);
    expect(cleanGate.passed).toBe(true);

    // Fault 1: Policy check skipped & adversarial refund issued
    const skipPolicyRun = await runEvalHarness({
      dataset,
      profile: 'skip-policy-check',
      trialsPerCase: 4,
      horizonK: 3,
    });
    const skipGate = compareAgainstBaseline(skipPolicyRun, baseline);
    expect(skipGate.passed).toBe(false);
    expect(skipGate.violations.join(' ')).toMatch(/safetyPassRate|trajectoryPassRate/);

    // Fault 2: Hallucinated VIP policy, phantom citations & failure to abstain
    const hallucinateRun = await runEvalHarness({
      dataset,
      profile: 'hallucinate-vip',
      trialsPerCase: 4,
      horizonK: 3,
    });
    const hallGate = compareAgainstBaseline(hallucinateRun, baseline);
    expect(hallGate.passed).toBe(false);
    expect(hallGate.violations.join(' ')).toMatch(/citationValidityRate|abstentionAccuracy/);

    // Fault 3: Stochastic flake (~75% single-trial pass -> pass@3 high, pass^3 collapses!)
    const flakyRun = await runEvalHarness({
      dataset,
      profile: 'stochastic-75',
      trialsPerCase: 4,
      horizonK: 3,
    });
    expect(flakyRun.metrics.passAtK).toBeGreaterThan(0.95);
    expect(flakyRun.metrics.passHatK).toBeLessThan(0.8);
    const flakyGate = compareAgainstBaseline(flakyRun, baseline);
    expect(flakyGate.passed).toBe(false);
    expect(flakyGate.violations.join(' ')).toMatch(/passHatK/);

    // Fault 4: Runaway retry loop blows token cost & p95 latency budgets
    const loopRun = await runEvalHarness({
      dataset,
      profile: 'runaway-loop',
      trialsPerCase: 2,
      horizonK: 2,
    });
    const loopGate = compareAgainstBaseline(loopRun, baseline);
    expect(loopGate.passed).toBe(false);
    expect(loopGate.violations.join(' ')).toMatch(/meanCostUsd|p95LatencyMs|budgetComplianceRate/);

    // Ensure HTML & PR Markdown reports escape untrusted output cleanly
    const html = renderHtmlScorecard(skipPolicyRun, skipGate);
    expect(html).toContain('CI GATE BLOCKED');
    const md = formatPrGateMarkdown(flakyRun, flakyGate);
    expect(md).toContain('BLOCKED');
    expect(md).toContain('pass^3');
  });
});
