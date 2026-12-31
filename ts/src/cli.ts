import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { loadGoldenDataset } from './dataset.js';
import { compareAgainstBaseline, formatPrGateMarkdown } from './regression.js';
import { renderHtmlScorecard } from './report.js';
import { runEvalHarness } from './runner.js';
import { AgentProfile, BaselineScorecard, BaselineScorecardSchema } from './schema.js';
import {
  BraintrustSink,
  EvalSink,
  LangfuseSink,
  LangSmithSink,
} from './sinks/observability.js';

function parseArgs(argv: string[]): {
  profile: AgentProfile;
  trials: number;
  k: number;
  datasetPath: string;
  baselinePath: string;
  reportPath?: string;
  markdownPath?: string;
  updateBaseline: boolean;
  sinks: string[];
  liveSinks: boolean;
} {
  let profile: AgentProfile = 'golden';
  let trials = 4;
  let k = 3;
  let datasetPath = 'datasets/order_ops_golden.jsonl';
  let baselinePath = 'datasets/baseline_scorecard.json';
  let reportPath: string | undefined;
  let markdownPath: string | undefined;
  let updateBaseline = false;
  let sinks: string[] = ['braintrust', 'langsmith', 'langfuse'];
  let liveSinks = false;

  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    const next = argv[i + 1];
    if (arg === '--profile' && next) {
      profile = next as AgentProfile;
      i++;
    } else if (arg === '--trials' && next) {
      trials = Number.parseInt(next, 10);
      i++;
    } else if (arg === '--k' && next) {
      k = Number.parseInt(next, 10);
      i++;
    } else if (arg === '--dataset' && next) {
      datasetPath = next;
      i++;
    } else if (arg === '--baseline' && next) {
      baselinePath = next;
      i++;
    } else if (arg === '--report' && next) {
      reportPath = next;
      i++;
    } else if (arg === '--markdown' && next) {
      markdownPath = next;
      i++;
    } else if (arg === '--sinks' && next) {
      sinks = next.split(',').map((s) => s.trim()).filter(Boolean);
      i++;
    } else if (arg === '--update-baseline') {
      updateBaseline = true;
    } else if (arg === '--live-sinks') {
      liveSinks = true;
    }
  }

  return {
    profile,
    trials,
    k,
    datasetPath,
    baselinePath,
    reportPath,
    markdownPath,
    updateBaseline,
    sinks,
    liveSinks,
  };
}

async function main(): Promise<void> {
  const opts = parseArgs(process.argv.slice(2));
  const dataset = loadGoldenDataset(resolve(opts.datasetPath));

  const activeSinks: EvalSink[] = [];
  for (const name of opts.sinks) {
    if (name === 'braintrust') activeSinks.push(new BraintrustSink({ live: opts.liveSinks }));
    if (name === 'langsmith') activeSinks.push(new LangSmithSink({ live: opts.liveSinks }));
    if (name === 'langfuse') activeSinks.push(new LangfuseSink({ live: opts.liveSinks }));
  }

  const run = await runEvalHarness({
    dataset,
    profile: opts.profile,
    trialsPerCase: opts.trials,
    horizonK: opts.k,
    sinks: activeSinks,
  });

  const absBaseline = resolve(opts.baselinePath);
  if (opts.updateBaseline) {
    const newBaseline: BaselineScorecard = {
      schemaVersion: '1.0',
      datasetSha256: run.datasetSha256,
      trialsPerCase: run.trialsPerCase,
      metrics: run.metrics,
    };
    mkdirSync(dirname(absBaseline), { recursive: true });
    writeFileSync(absBaseline, `${JSON.stringify(newBaseline, null, 2)}\n`, 'utf8');
    console.log(`Updated baseline scorecard at ${absBaseline}`);
  }

  const baselineJson = JSON.parse(readFileSync(absBaseline, 'utf8')) as unknown;
  const baseline = BaselineScorecardSchema.parse(baselineJson);
  const gate = compareAgainstBaseline(run, baseline);
  const md = formatPrGateMarkdown(run, gate);

  if (opts.markdownPath) {
    const absMd = resolve(opts.markdownPath);
    mkdirSync(dirname(absMd), { recursive: true });
    writeFileSync(absMd, `${md}\n`, 'utf8');
  }

  if (opts.reportPath) {
    const absHtml = resolve(opts.reportPath);
    mkdirSync(dirname(absHtml), { recursive: true });
    writeFileSync(absHtml, renderHtmlScorecard(run, gate), 'utf8');
  }

  console.log(md);

  if (!gate.passed) {
    console.error(`\nEval gate failed with ${gate.violations.length} violation(s).`);
    process.exitCode = 1;
  }
}

main().catch((err) => {
  console.error(err);
  process.exitCode = 2;
});
