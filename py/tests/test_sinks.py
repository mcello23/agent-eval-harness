from __future__ import annotations

from pathlib import Path

from agent_eval_harness.rag_metrics import score_rag_answer
from agent_eval_harness.rag_pipeline import AsyncRagSupportPipeline, load_golden_cases
from agent_eval_harness.sinks import (
    AsyncBraintrustExporter,
    AsyncLangfuseExporter,
    AsyncLangSmithExporter,
)


async def test_observability_exporters_spool_valid_wire_events_offline() -> None:
    case = load_golden_cases(Path("datasets/order_ops_golden.jsonl"))[4]
    pipeline = AsyncRagSupportPipeline(mode="golden")
    ans = await pipeline.answer_case(case)
    metrics = score_rag_answer(ans, case)

    bt = AsyncBraintrustExporter()
    ls = AsyncLangSmithExporter()
    lf = AsyncLangfuseExporter()

    for exporter in (bt, ls, lf):
        await exporter.record("exp-01", ans, metrics)

    bt_res = await bt.flush()
    ls_res = await ls.flush()
    lf_res = await lf.flush()

    assert bt_res == {"provider": "braintrust", "sent": 1, "dry_run": True}
    assert bt.events[0]["scores"]["faithfulness"] == 1.0

    assert ls_res == {"provider": "langsmith", "sent": 1, "dry_run": True}
    assert len(ls.feedback) == 4

    assert lf_res["provider"] == "langfuse"
    assert lf_res["dry_run"] is True
    event_types = {e["type"] for e in lf.batch}
    assert event_types == {"trace-create", "generation-create", "score-create"}
