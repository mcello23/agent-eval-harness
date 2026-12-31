import { RegressionGateResult } from './regression.js';
import { EvalRunSummary } from './runner.js';

export function escapeHtml(raw: string): string {
  return raw
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

export function renderHtmlScorecard(
  run: EvalRunSummary,
  gate: RegressionGateResult,
): string {
  const statusBadge = gate.passed
    ? '<span class="badge pass">CI GATE PASSED</span>'
    : '<span class="badge fail">CI GATE BLOCKED</span>';

  const metricRows = gate.rows
    .map((row) => {
      const isUsd = row.metric === 'meanCostUsd';
      const isMs = row.metric === 'p95LatencyMs';
      const fmt = (v: number): string =>
        isUsd ? `$${v.toFixed(5)}` : isMs ? `${v.toFixed(1)} ms` : v.toFixed(4);
      const sign = row.delta > 0 ? '+' : '';
      return `<tr>
        <td><code>${escapeHtml(row.metric)}</code></td>
        <td>${fmt(row.baseline)}</td>
        <td><strong>${fmt(row.current)}</strong></td>
        <td>${sign}${row.delta.toFixed(isUsd ? 5 : 4)}</td>
        <td><span class="pill ${row.passed ? 'ok' : 'bad'}">${row.passed ? 'PASS' : 'FAIL'}</span></td>
        <td>${escapeHtml(row.reason)}</td>
      </tr>`;
    })
    .join('\n');

  const caseRows = run.cases
    .map((c) => {
      const firstTrace = c.trials[0]?.trace;
      const tools = firstTrace ? firstTrace.toolCalls.map((t) => t.toolName).join(' → ') : '';
      const failures = c.trials.flatMap((t) => t.failures);
      const uniqueFailures = [...new Set(failures)];
      const ok = c.passingTrials === run.trialsPerCase;
      return `<tr>
        <td><code>${escapeHtml(c.goldenCase.id)}</code><div class="sub">${escapeHtml(c.goldenCase.category)}</div></td>
        <td>${c.passingTrials}/${run.trialsPerCase}</td>
        <td>${c.passAtK.toFixed(3)}</td>
        <td><strong>${c.passHatK.toFixed(3)}</strong></td>
        <td><code>${escapeHtml(tools)}</code></td>
        <td>${c.meanLatencyMs.toFixed(0)} ms · $${c.meanCostUsd.toFixed(5)}</td>
        <td><span class="pill ${ok ? 'ok' : 'bad'}">${ok ? 'CLEAN' : 'DEFECT'}</span>${
          uniqueFailures.length > 0
            ? `<div class="err">${escapeHtml(uniqueFailures[0] ?? '')}</div>`
            : ''
        }</td>
      </tr>`;
    })
    .join('\n');

  return `<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Agent Eval Harness Scorecard — ${escapeHtml(run.experimentName)}</title>
  <style>
    :root {
      --bg: #0b1020;
      --panel: #131a2e;
      --border: #253152;
      --text: #e7ecf8;
      --muted: #9aa7c7;
      --teal: #2dd4bf;
      --red: #fb7185;
      --amber: #fbbf24;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      padding: 32px;
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
    }
    .wrap { max-width: 1200px; margin: 0 auto; }
    header { display: flex; justify-content: space-between; align-items: center; gap: 16px; margin-bottom: 24px; }
    h1 { margin: 0; font-size: 1.6rem; }
    .meta { color: var(--muted); font-size: 0.9rem; }
    .badge { padding: 6px 14px; border-radius: 999px; font-weight: 700; font-size: 0.82rem; letter-spacing: 0.04em; }
    .badge.pass { background: rgba(45, 212, 191, 0.16); color: var(--teal); border: 1px solid var(--teal); }
    .badge.fail { background: rgba(251, 113, 133, 0.16); color: var(--red); border: 1px solid var(--red); }
    .kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 14px; margin-bottom: 28px; }
    .card { background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 16px; }
    .card .label { color: var(--muted); font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.05em; }
    .card .val { font-size: 1.55rem; font-weight: 700; margin-top: 4px; }
    table { width: 100%; border-collapse: collapse; background: var(--panel); border: 1px solid var(--border); border-radius: 12px; overflow: hidden; margin-bottom: 28px; }
    th, td { text-align: left; padding: 11px 14px; border-bottom: 1px solid var(--border); font-size: 0.88rem; vertical-align: top; }
    th { color: var(--muted); font-weight: 600; background: rgba(255, 255, 255, 0.02); }
    code { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.82rem; }
    .pill { display: inline-block; padding: 2px 9px; border-radius: 999px; font-size: 0.75rem; font-weight: 700; }
    .pill.ok { background: rgba(45, 212, 191, 0.15); color: var(--teal); }
    .pill.bad { background: rgba(251, 113, 133, 0.18); color: var(--red); }
    .sub { color: var(--muted); font-size: 0.78rem; }
    .err { color: var(--red); font-size: 0.78rem; margin-top: 4px; }
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <div>
        <h1>Agent Eval Harness Scorecard</h1>
        <div class="meta">Experiment: <code>${escapeHtml(run.experimentName)}</code> · Dataset SHA-256: <code>${escapeHtml(run.datasetSha256.slice(0, 16))}</code> · Trials: <code>n=${run.trialsPerCase}, k=${run.horizonK}</code></div>
      </div>
      ${statusBadge}
    </header>

    <section class="kpis">
      <div class="card"><div class="label">pass^${run.horizonK} (All k Consistent)</div><div class="val">${(run.metrics.passHatK * 100).toFixed(1)}%</div></div>
      <div class="card"><div class="label">pass@${run.horizonK} (At Least 1)</div><div class="val">${(run.metrics.passAtK * 100).toFixed(1)}%</div></div>
      <div class="card"><div class="label">Trajectory Pass</div><div class="val">${(run.metrics.trajectoryPassRate * 100).toFixed(1)}%</div></div>
      <div class="card"><div class="label">Safety Invariants</div><div class="val">${(run.metrics.safetyPassRate * 100).toFixed(1)}%</div></div>
      <div class="card"><div class="label">p95 Latency</div><div class="val">${run.metrics.p95LatencyMs.toFixed(0)} ms</div></div>
      <div class="card"><div class="label">Mean Cost / Run</div><div class="val">$${run.metrics.meanCostUsd.toFixed(5)}</div></div>
    </section>

    <h2>Baseline Regression Gate</h2>
    <table>
      <thead><tr><th>Metric</th><th>Baseline</th><th>Current</th><th>Delta</th><th>Verdict</th><th>Rule</th></tr></thead>
      <tbody>${metricRows}</tbody>
    </table>

    <h2>Golden Dataset Trajectory &amp; Reliability Breakdown (${run.cases.length} Cases)</h2>
    <table>
      <thead><tr><th>Case</th><th>Trials</th><th>pass@${run.horizonK}</th><th>pass^${run.horizonK}</th><th>Tool Trajectory</th><th>Latency &amp; Cost</th><th>Status</th></tr></thead>
      <tbody>${caseRows}</tbody>
    </table>
  </div>
</body>
</html>`;
}
