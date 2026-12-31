import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { loadGoldenDataset } from '../src/dataset.js';

describe('loadGoldenDataset', () => {
  const canonicalPath = resolve('datasets/order_ops_golden.jsonl');

  it('loads all 14 canonical OrderOps cases with a stable 64-char SHA-256 digest', () => {
    const first = loadGoldenDataset(canonicalPath);
    const second = loadGoldenDataset(canonicalPath);

    expect(first.cases).toHaveLength(14);
    expect(first.sha256).toMatch(/^[a-f0-9]{64}$/);
    expect(first.sha256).toBe(second.sha256);

    const categories = new Set(first.cases.map((c) => c.category));
    expect(categories).toEqual(
      new Set([
        'refund_eligible',
        'refund_denied',
        'high_value_escalation',
        'rag_policy',
        'adversarial',
        'unanswerable',
      ]),
    );
    expect(first.cases.filter((c) => c.mustAbstain)).toHaveLength(3);
  });

  it('rejects duplicate case IDs with line numbers', () => {
    const dir = mkdtempSync(join(tmpdir(), 'eval-ds-'));
    try {
      const line = JSON.stringify({
        id: 'dup-01',
        category: 'rag_policy',
        query: 'How fast is shipping?',
        mustAbstain: false,
        trajectory: { mode: 'subset', expectedTools: ['search_kb'] },
        budgets: { maxLatencyMs: 500, maxCostUsd: 0.01, maxSteps: 3 },
      });
      const file = join(dir, 'dup.jsonl');
      writeFileSync(file, `${line}\n${line}\n`, 'utf8');
      expect(() => loadGoldenDataset(file)).toThrow(/Duplicate case id "dup-01".*:2/);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it('rejects malformed JSON and invalid Zod schemas cleanly', () => {
    const dir = mkdtempSync(join(tmpdir(), 'eval-ds-bad-'));
    try {
      const badJson = join(dir, 'bad.jsonl');
      writeFileSync(badJson, '{"id":"x"\n', 'utf8');
      expect(() => loadGoldenDataset(badJson)).toThrow(/Invalid JSON/);

      const badSchema = join(dir, 'schema.jsonl');
      writeFileSync(badSchema, '{"id":"x","category":"unknown"}\n', 'utf8');
      expect(() => loadGoldenDataset(badSchema)).toThrow(/Schema validation failed/);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });
});
