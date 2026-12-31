from __future__ import annotations

from pathlib import Path

from agent_eval_harness.cli import run_python_gate

GOLDEN = Path("datasets/order_ops_golden.jsonl")
CALIBRATION = Path("datasets/judge_calibration.jsonl")


async def test_cli_gate_exit_codes() -> None:
    assert await run_python_gate("golden", GOLDEN, CALIBRATION) == 0
    assert await run_python_gate("hallucinating", GOLDEN, CALIBRATION) == 1
    assert await run_python_gate("naive-judge", GOLDEN, CALIBRATION) == 1
