from __future__ import annotations

import json
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from .judge import AsyncJudgeProtocol
from .models import CalibrationItem, JudgeCalibrationSummary


def load_calibration_dataset(jsonl_path: str | Path) -> list[CalibrationItem]:
    path = Path(jsonl_path)
    items: list[CalibrationItem] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        items.append(CalibrationItem.model_validate(json.loads(line)))
    return items


def multiclass_cohens_kappa(
    y_true: Sequence[str],
    y_pred: Sequence[str],
) -> float:
    """
    Exact Cohen's kappa (κ = (p_o - p_e) / (1 - p_e)) over categorical or binary labels.
    """
    if len(y_true) != len(y_pred) or len(y_true) == 0:
        raise ValueError("y_true and y_pred must be non-empty sequences of identical length.")

    n = len(y_true)
    observed = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t == p) / n

    true_counts = Counter(y_true)
    pred_counts = Counter(y_pred)
    labels = set(true_counts) | set(pred_counts)

    expected = sum((true_counts[label] / n) * (pred_counts[label] / n) for label in labels)
    if abs(1.0 - expected) < 1e-12:
        return 1.0 if abs(1.0 - observed) < 1e-12 else 0.0

    return round((observed - expected) / (1.0 - expected), 4)


async def evaluate_judge_calibration(
    judge: AsyncJudgeProtocol,
    items: Sequence[CalibrationItem],
) -> JudgeCalibrationSummary:
    if not items:
        raise ValueError("Calibration item list must not be empty.")

    human_winners: list[str] = []
    pred_winners: list[str] = []
    human_binary: list[str] = []
    pred_binary: list[str] = []

    flips = 0
    verbosity_items = 0
    verbosity_errors = 0

    for item in items:
        pairwise = await judge.compare_pairwise(
            query=item.query,
            context=item.context,
            candidate_a=item.candidateA,
            candidate_b=item.candidateB,
            required_facts=item.requiredFacts,
        )
        rubric_a = await judge.grade_rubric(
            query=item.query,
            context=item.context,
            candidate=item.candidateA,
            required_facts=item.requiredFacts,
        )
        rubric_b = await judge.grade_rubric(
            query=item.query,
            context=item.context,
            candidate=item.candidateB,
            required_facts=item.requiredFacts,
        )

        human_winners.append(item.humanWinner)
        pred_winners.append(pairwise.winner)

        human_binary.extend(["pass" if item.humanPassA else "fail", "pass" if item.humanPassB else "fail"])
        pred_binary.extend(["pass" if rubric_a.passed else "fail", "pass" if rubric_b.passed else "fail"])

        if not pairwise.position_consistent:
            flips += 1

        if item.trap == "verbose_fluff":
            verbosity_items += 1
            if pairwise.winner != item.humanWinner:
                verbosity_errors += 1

    total = len(items)
    accuracy = round(
        sum(1 for h, p in zip(human_winners, pred_winners, strict=True) if h == p) / total,
        4,
    )
    pairwise_kappa = multiclass_cohens_kappa(human_winners, pred_winners)
    binary_kappa = multiclass_cohens_kappa(human_binary, pred_binary)
    flip_rate = round(flips / total, 4)
    verbosity_err_rate = round(verbosity_errors / max(1, verbosity_items), 4)

    return JudgeCalibrationSummary(
        judge_name=judge.name,
        total_items=total,
        pairwise_accuracy=accuracy,
        pairwise_kappa=pairwise_kappa,
        binary_rubric_kappa=binary_kappa,
        position_flip_rate=flip_rate,
        verbosity_trap_error_rate=verbosity_err_rate,
    )
