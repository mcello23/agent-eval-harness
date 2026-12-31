/**
 * Non-deterministic agent reliability estimators:
 *  - pass@k (Codex / HumanEval): P(at least 1 of k trials succeeds) = 1 - C(n - c, k) / C(n, k)
 *  - pass^k (Sierra tau-bench):  P(all k independent trials succeed) = C(c, k) / C(n, k)
 *  - Wilson 95% score confidence interval for small trial counts n
 */

export function binomial(n: number, k: number): number {
  if (k < 0 || k > n) return 0;
  if (k === 0 || k === n) return 1;
  const symK = Math.min(k, n - k);
  let result = 1;
  for (let i = 1; i <= symK; i++) {
    result = (result * (n - symK + i)) / i;
  }
  return Math.round(result);
}

export function estimatePassAtK(n: number, c: number, k: number): number {
  if (n <= 0 || k <= 0) throw new Error(`Invalid n=${n}, k=${k}: both must be positive.`);
  if (k > n) throw new Error(`Cannot compute unbiased pass@k when k (${k}) > n (${n}).`);
  if (c <= 0) return 0;
  if (n - c < k) return 1;
  return Number((1 - binomial(n - c, k) / binomial(n, k)).toFixed(4));
}

export function estimatePassHatK(n: number, c: number, k: number): number {
  if (n <= 0 || k <= 0) throw new Error(`Invalid n=${n}, k=${k}: both must be positive.`);
  if (k > n) throw new Error(`Cannot compute unbiased pass^k when k (${k}) > n (${n}).`);
  if (c < k) return 0;
  if (c === n) return 1;
  return Number((binomial(c, k) / binomial(n, k)).toFixed(4));
}

export interface WilsonConfidenceInterval {
  mean: number;
  lower95: number;
  upper95: number;
}

export function wilsonInterval95(c: number, n: number): WilsonConfidenceInterval {
  if (n <= 0) return { mean: 0, lower95: 0, upper95: 0 };
  const z = 1.959964; // 95% two-sided normal quantile
  const z2 = z * z;
  const p = c / n;
  const denom = 1 + z2 / n;
  const center = (p + z2 / (2 * n)) / denom;
  const halfWidth = (z * Math.sqrt((p * (1 - p) + z2 / (4 * n)) / n)) / denom;
  return {
    mean: Number(p.toFixed(4)),
    lower95: Number(Math.max(0, center - halfWidth).toFixed(4)),
    upper95: Number(Math.min(1, center + halfWidth).toFixed(4)),
  };
}
