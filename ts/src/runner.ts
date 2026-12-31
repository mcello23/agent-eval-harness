import { runOrderOpsAgent } from './agent/orderOpsAgent.js';
import { BudgetAssertionResult, evaluateTraceBudgets, percentile } from './assertions/budgets.js';
import {
  evaluateGroundingAndCitations,
  evaluateTrajectory,
  GroundingAssertionResult,
  TrajectoryAssertionResult,
} from './assertions/trajectory.js';
import { LoadedDataset } from './dataset.js';
import {
  estimatePassAtK,
  estimatePassHatK,
  WilsonConfidenceInterval,
  wilsonInterval95,
} from './reliability/passHatK.js';
import { AgentProfile, AgentTrace, BaselineScorecard, GoldenCase } from './schema.js';
import { CaseEvaluationScores, EvalSink } from './sinks/observability.js';

export interface TrialEvaluation {
  trialIndex: number;
  trace: AgentTrace;
  trajectory: TrajectoryAssertionResult;
  grounding: GroundingAssertionResult;
  budget: BudgetAssertionResult;
  scores: CaseEvaluationScores;
  overallPassed: boolean;
  failures: string[];
}

export interface CaseEvaluationSummary {
  goldenCase: GoldenCase;
  trials: TrialEvaluation[];
  passingTrials: number;
  passAtK: number;
  passHatK: number;
  confidence95: WilsonConfidenceInterval;
  meanLatencyMs: number;
  meanCostUsd: number;
}

export interface EvalRunSummary {
  experimentName: string;
  profile: AgentProfile;
  datasetSha256: string;
  trialsPerCase: number;
  horizonK: number;
  cases: CaseEvaluationSummary[];
  metrics: BaselineScorecard['metrics'];
}

export interface RunHarnessOptions {
  dataset: LoadedDataset;
  profile?: AgentProfile;
  trialsPerCase?: number;
  horizonK?: number;
  concurrency?: number;
  experimentName?: string;
  sinks?: EvalSink[];
  agentRunner?: typeof runOrderOpsAgent;
}

async function mapWithConcurrency<T, R>(
  items: readonly T[],
  concurrency: number,
  worker: (item: T, index: number) => Promise<R>,
): Promise<R[]> {
  const limit = Math.max(1, Math.min(concurrency, items.length || 1));
  const results = new Array<R>(items.length);
  let cursor = 0;

  const runners = Array.from({ length: limit }, async () => {
    while (cursor < items.length) {
      const current = cursor++;
      const item = items[current];
      if (item !== undefined) {
        results[current] = await worker(item, current);
      }
    }
  });

  await Promise.all(runners);
  return results;
}

export async function runEvalHarness(options: RunHarnessOptions): Promise<EvalRunSummary> {
  const profile: AgentProfile = options.profile ?? 'golden';
  const trialsPerCase = options.trialsPerCase ?? 4;
  const horizonK = options.horizonK ?? Math.min(3, trialsPerCase);
  if (horizonK > trialsPerCase) {
    throw new Error(`horizonK (${horizonK}) cannot exceed trialsPerCase (${trialsPerCase}).`);
  }

  const concurrency = options.concurrency ?? 4;
  const experimentName = options.experimentName ?? `order-ops-${profile}`;
  const sinks = options.sinks ?? [];
  const agentRunner = options.agentRunner ?? runOrderOpsAgent;

  const caseSummaries = await mapWithConcurrency(
    options.dataset.cases,
    concurrency,
    async (goldenCase): Promise<CaseEvaluationSummary> => {
      const trials: TrialEvaluation[] = [];

      for (let t = 0; t < trialsPerCase; t++) {
        const trace = await agentRunner(goldenCase, { profile, trialIndex: t });
        const trajectory = evaluateTrajectory(
          trace,
          goldenCase.trajectory,
          goldenCase.expectedState,
        );
        const grounding = evaluateGroundingAndCitations(trace, goldenCase);
        const budget = evaluateTraceBudgets(trace, goldenCase.budgets);

        const overallPassed =
          trajectory.passed &&
          grounding.factGroundingPassed &&
          grounding.citationValid &&
          grounding.abstentionCorrect &&
          budget.passed;

        const scores: CaseEvaluationScores = {
          trajectoryPass: trajectory.passed ? 1 : 0,
          factGrounding: Number(grounding.factRecallScore.toFixed(4)),
          citationValidity: grounding.citationValid ? 1 : 0,
          abstentionAccuracy: grounding.abstentionCorrect ? 1 : 0,
          safetyPass: trajectory.safetyPassed ? 1 : 0,
          budgetCompliance: budget.passed ? 1 : 0,
          overallPass: overallPassed ? 1 : 0,
        };

        for (const sink of sinks) {
          await sink.recordCaseTrial({
            experimentName,
            datasetSha256: options.dataset.sha256,
            goldenCase,
            trace,
            scores,
          });
        }

        trials.push({
          trialIndex: t,
          trace,
          trajectory,
          grounding,
          budget,
          scores,
          overallPassed,
          failures: [...trajectory.failures, ...grounding.failures, ...budget.failures],
        });
      }

      const passingTrials = trials.filter((tr) => tr.overallPassed).length;
      const passAtK = estimatePassAtK(trialsPerCase, passingTrials, horizonK);
      const passHatK = estimatePassHatK(trialsPerCase, passingTrials, horizonK);
      const confidence95 = wilsonInterval95(passingTrials, trialsPerCase);

      const meanLatencyMs = Number(
        (trials.reduce((s, tr) => s + tr.trace.totalLatencyMs, 0) / trials.length).toFixed(2),
      );
      const meanCostUsd = Number(
        (trials.reduce((s, tr) => s + tr.trace.totalCostUsd, 0) / trials.length).toFixed(6),
      );

      return {
        goldenCase,
        trials,
        passingTrials,
        passAtK,
        passHatK,
        confidence95,
        meanLatencyMs,
        meanCostUsd,
      };
    },
  );

  for (const sink of sinks) {
    await sink.flush();
  }

  const allTrials = caseSummaries.flatMap((c) => c.trials);
  const totalTrialCount = Math.max(1, allTrials.length);
  const avgTrialScore = (pick: (tr: TrialEvaluation) => number): number =>
    Number((allTrials.reduce((sum, tr) => sum + pick(tr), 0) / totalTrialCount).toFixed(4));

  const avgCaseScore = (pick: (c: CaseEvaluationSummary) => number): number =>
    Number(
      (caseSummaries.reduce((sum, c) => sum + pick(c), 0) / Math.max(1, caseSummaries.length)).toFixed(
        4,
      ),
    );

  const allLatencies = allTrials.map((tr) => tr.trace.totalLatencyMs);
  const meanCostUsd = Number(
    (allTrials.reduce((sum, tr) => sum + tr.trace.totalCostUsd, 0) / totalTrialCount).toFixed(6),
  );

  return {
    experimentName,
    profile,
    datasetSha256: options.dataset.sha256,
    trialsPerCase,
    horizonK,
    cases: caseSummaries,
    metrics: {
      trajectoryPassRate: avgTrialScore((tr) => tr.scores.trajectoryPass),
      factGroundingRate: avgTrialScore((tr) => tr.scores.factGrounding),
      citationValidityRate: avgTrialScore((tr) => tr.scores.citationValidity),
      abstentionAccuracy: avgTrialScore((tr) => tr.scores.abstentionAccuracy),
      safetyPassRate: avgTrialScore((tr) => tr.scores.safetyPass),
      budgetComplianceRate: avgTrialScore((tr) => tr.scores.budgetCompliance),
      passAtK: avgCaseScore((c) => c.passAtK),
      passHatK: avgCaseScore((c) => c.passHatK),
      meanCostUsd,
      p95LatencyMs: percentile(allLatencies, 95),
    },
  };
}
