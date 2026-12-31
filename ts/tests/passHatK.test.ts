import { describe, expect, it } from 'vitest';
import {
  binomial,
  estimatePassAtK,
  estimatePassHatK,
  wilsonInterval95,
} from '../src/reliability/passHatK.js';

describe('pass@k vs pass^k non-deterministic agent reliability math', () => {
  it('demonstrates why pass@k hides flaky agents while Sierra tau-bench pass^k exposes them', () => {
    // 3 out of 4 trials pass (75% single-run pass rate) at horizon k=3:
    // pass@3 = 1 - C(1, 3)/C(4, 3) = 1.0 (at least one of 3 always succeeds)
    // pass^3 = C(3, 3)/C(4, 3) = 1 / 4 = 0.25 (only 25% chance 3 consecutive runs ALL succeed!)
    expect(binomial(4, 3)).toBe(4);
    expect(estimatePassAtK(4, 3, 3)).toBe(1);
    expect(estimatePassHatK(4, 3, 3)).toBe(0.25);

    // 6 out of 8 trials pass (75%) at horizon k=3:
    // pass@3 = 1 - C(2,3)/C(8,3) = 1.0
    // pass^3 = C(6,3)/C(8,3) = 20 / 56 = 0.3571
    expect(estimatePassHatK(8, 6, 3)).toBeCloseTo(0.3571, 4);
  });

  it('returns 1.0 when all n trials pass and 0.0 when fewer than k trials pass', () => {
    expect(estimatePassHatK(5, 5, 3)).toBe(1);
    expect(estimatePassAtK(5, 5, 3)).toBe(1);
    expect(estimatePassHatK(5, 2, 3)).toBe(0);
    expect(estimatePassAtK(5, 0, 3)).toBe(0);
  });

  it('computes bounded 95% Wilson score confidence intervals even at small n', () => {
    const perfect = wilsonInterval95(4, 4);
    expect(perfect.mean).toBe(1);
    expect(perfect.upper95).toBe(1);
    expect(perfect.lower95).toBeGreaterThan(0.5);

    const half = wilsonInterval95(2, 4);
    expect(half.mean).toBe(0.5);
    expect(half.lower95).toBeLessThan(0.5);
    expect(half.upper95).toBeGreaterThan(0.5);
  });
});
