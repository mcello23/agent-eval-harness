from __future__ import annotations

from pathlib import Path

from agent_eval_harness.calibration import (
    evaluate_judge_calibration,
    load_calibration_dataset,
    multiclass_cohens_kappa,
)
from agent_eval_harness.judge import CalibratedJudge, NaiveBiasedJudge

CAL_PATH = Path("datasets/judge_calibration.jsonl")


def test_multiclass_cohens_kappa_bounds() -> None:
    labels = ["A", "B", "tie", "A", "B", "B"]
    assert multiclass_cohens_kappa(labels, labels) == 1.0
    inverted = ["B", "A", "A", "B", "A", "A"]
    assert multiclass_cohens_kappa(labels, inverted) < 0.0


async def test_naive_judge_fails_verbosity_and_position_calibration() -> None:
    items = load_calibration_dataset(CAL_PATH)
    naive_report = await evaluate_judge_calibration(NaiveBiasedJudge(), items)

    assert naive_report.total_items == 12
    assert naive_report.pairwise_kappa < 0.40
    assert naive_report.verbosity_trap_error_rate >= 0.50
    assert naive_report.position_flip_rate > 0.0


async def test_calibrated_judge_exceeds_0_85_cohens_kappa_with_zero_position_flips() -> None:
    items = load_calibration_dataset(CAL_PATH)
    calibrated_report = await evaluate_judge_calibration(CalibratedJudge(), items)

    assert calibrated_report.pairwise_kappa >= 0.85
    assert calibrated_report.binary_rubric_kappa >= 0.85
    assert calibrated_report.position_flip_rate == 0.0
    assert calibrated_report.verbosity_trap_error_rate == 0.0
