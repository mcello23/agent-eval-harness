import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { GoldenCase, GoldenCaseSchema } from './schema.js';

export interface LoadedDataset {
  cases: GoldenCase[];
  sha256: string;
  sourcePath: string;
}

export function loadGoldenDataset(filePath: string): LoadedDataset {
  const raw = readFileSync(filePath, 'utf8');
  const normalized = raw.replace(/\r\n/g, '\n').trim();
  if (!normalized) {
    throw new Error(`Golden dataset at ${filePath} is empty.`);
  }

  const sha256 = createHash('sha256').update(normalized, 'utf8').digest('hex');
  const lines = normalized.split('\n');
  const seenIds = new Set<string>();
  const cases: GoldenCase[] = [];

  for (let idx = 0; idx < lines.length; idx++) {
    const line = lines[idx]?.trim();
    if (!line) continue;

    let parsedJson: unknown;
    try {
      parsedJson = JSON.parse(line);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      throw new Error(`Invalid JSON in ${filePath}:${idx + 1}: ${msg}`);
    }

    const result = GoldenCaseSchema.safeParse(parsedJson);
    if (!result.success) {
      const issues = result.error.issues
        .map((issue) => `${issue.path.join('.') || '<root>'}: ${issue.message}`)
        .join('; ');
      throw new Error(`Schema validation failed in ${filePath}:${idx + 1}: ${issues}`);
    }

    if (seenIds.has(result.data.id)) {
      throw new Error(`Duplicate case id "${result.data.id}" in ${filePath}:${idx + 1}`);
    }
    seenIds.add(result.data.id);
    cases.push(result.data);
  }

  return {
    cases,
    sha256,
    sourcePath: filePath,
  };
}
