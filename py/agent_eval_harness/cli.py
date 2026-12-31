from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

from .calibration import evaluate_judge_calibration, load_calibration_dataset
from .judge import AsyncJudgeProtocol, CalibratedJudge, NaiveBiasedJudge
from .rag_metrics import score_rag_answer
from .rag_pipeline import AsyncRagSupportPipeline, PipelineMode, load_golden_cases
from .sinks import (
    AsyncBraintrustExporter,
    AsyncEvalExporter,
    AsyncLangfuseExporter,
    AsyncLangSmithExporter,
)


async def run_python_gate(
    mode: str,
    golden_path: Path,
    calibration_path: Path,
) -> int:
    pipeline_mode: PipelineMode = "hallucinating" if mode == "hallucinating" else "golden"
    judge: AsyncJudgeProtocol = (
        NaiveBiasedJudge() if mode == "naive-judge" else CalibratedJudge()
    )

    cases = load_golden_cases(golden_path)
    cal_items = load_calibration_dataset(calibration_path)
    pipeline = AsyncRagSupportPipeline(mode=pipeline_mode)

    exporters: list[AsyncEvalExporter] = [
        AsyncBraintrustExporter(),
        AsyncLangSmithExporter(),
        AsyncLangfuseExporter(),
    ]

    sem = asyncio.Semaphore(4)

    async def _eval_one(idx: int) -> tuple[float, float, float, float]:
        async with sem:
            case = cases[idx]
            ans = await pipeline.answer_case(case)
            scored = score_rag_answer(ans, case)
            for exp in exporters:
                await exp.record(f"py-rag-{mode}", ans, scored)
            return (
                scored.faithfulness,
                scored.hallucination_rate,
                scored.citation_validity,
                scored.abstention_accuracy,
            )

    tuples = await asyncio.gather(*(_eval_one(i) for i in range(len(cases))))
    for exp in exporters:
        await exp.flush()

    n = len(tuples)
    mean_faithfulness = round(sum(t[0] for t in tuples) / n, 4)
    mean_hallucination = round(sum(t[1] for t in tuples) / n, 4)
    mean_citation = round(sum(t[2] for t in tuples) / n, 4)
    mean_abstention = round(sum(t[3] for t in tuples) / n, 4)

    cal = await evaluate_judge_calibration(judge, cal_items)

    print(f"=== Python 3.12 RAG & Judge Calibration Gate ({mode}) ===")
    print(f"  faithfulness              : {mean_faithfulness:.4f} (floor >= 0.92)")
    print(f"  hallucination_rate        : {mean_hallucination:.4f} (ceiling <= 0.08)")
    print(f"  citation_validity         : {mean_citation:.4f} (floor == 1.00)")
    print(f"  abstention_accuracy       : {mean_abstention:.4f} (floor == 1.00)")
    print(f"  judge ({cal.judge_name}):")
    print(f"    pairwise Cohen's kappa  : {cal.pairwise_kappa:.4f} (floor >= 0.80)")
    print(f"    binary rubric kappa     : {cal.binary_rubric_kappa:.4f} (floor >= 0.80)")
    print(f"    position_flip_rate      : {cal.position_flip_rate:.4f} (ceiling == 0.00)")
    print(f"    verbosity_trap_errors   : {cal.verbosity_trap_error_rate:.4f} (ceiling <= 0.10)")

    violations: list[str] = []
    if mean_faithfulness < 0.92:
        violations.append(f"faithfulness {mean_faithfulness} < 0.92")
    if mean_hallucination > 0.08:
        violations.append(f"hallucination_rate {mean_hallucination} > 0.08")
    if mean_citation < 1.0:
        violations.append(f"citation_validity {mean_citation} < 1.0")
    if mean_abstention < 1.0:
        violations.append(f"abstention_accuracy {mean_abstention} < 1.0")
    if cal.pairwise_kappa < 0.80:
        violations.append(f"pairwise_kappa {cal.pairwise_kappa} < 0.80")
    if cal.position_flip_rate > 0.0:
        violations.append(f"position_flip_rate {cal.position_flip_rate} > 0.0")

    if violations:
        print(f"GATE BLOCKED ({len(violations)} violation(s)): {'; '.join(violations)}", file=sys.stderr)
        return 1

    print("GATE PASSED")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Python 3.12 RAG & Calibrated Judge Eval Gate")
    parser.add_argument(
        "--mode",
        choices=["golden", "hallucinating", "naive-judge"],
        default="golden",
    )
    parser.add_argument(
        "--golden",
        default="datasets/order_ops_golden.jsonl",
    )
    parser.add_argument(
        "--calibration",
        default="datasets/judge_calibration.jsonl",
    )
    args = parser.parse_args()
    code = asyncio.run(
        run_python_gate(
            mode=args.mode,
            golden_path=Path(args.golden),
            calibration_path=Path(args.calibration),
        )
    )
    raise SystemExit(code)


if __name__ == "__main__":
    main()
