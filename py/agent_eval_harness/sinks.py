from __future__ import annotations

import asyncio
import base64
import json
import os
import urllib.request
from typing import Any, Protocol

from .models import RagAnswer, RagMetricsResult


class AsyncEvalExporter(Protocol):
    @property
    def provider(self) -> str: ...

    async def record(
        self,
        experiment_name: str,
        answer: RagAnswer,
        metrics: RagMetricsResult,
    ) -> None: ...

    async def flush(self) -> dict[str, Any]: ...


def _post_json(url: str, headers: dict[str, str], payload: dict[str, Any]) -> int:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=15) as resp:
        return int(resp.status)


class AsyncBraintrustExporter:
    def __init__(
        self,
        project_name: str = "agent-eval-harness-py",
        api_key: str | None = None,
        live: bool = False,
        base_url: str = "https://api.braintrust.dev",
    ) -> None:
        self.project_name = project_name
        self.api_key = api_key or os.environ.get("BRAINTRUST_API_KEY")
        self.live = live
        self.base_url = base_url.rstrip("/")
        self.events: list[dict[str, Any]] = []

    @property
    def provider(self) -> str:
        return "braintrust"

    async def record(
        self,
        experiment_name: str,
        answer: RagAnswer,
        metrics: RagMetricsResult,
    ) -> None:
        await asyncio.sleep(0)
        self.events.append(
            {
                "id": f"bt_{experiment_name}_{answer.case_id}",
                "input": {"query": answer.query, "case_id": answer.case_id},
                "output": {
                    "answer": answer.answer,
                    "abstained": answer.abstained,
                    "citations": answer.citations,
                },
                "scores": {
                    "faithfulness": metrics.faithfulness,
                    "citation_validity": metrics.citation_validity,
                    "abstention_accuracy": metrics.abstention_accuracy,
                    "context_recall": metrics.context_recall,
                    "context_precision": metrics.context_precision,
                },
                "metrics": {
                    "duration_ms": answer.latency_ms,
                    "prompt_tokens": answer.prompt_tokens,
                    "completion_tokens": answer.completion_tokens,
                    "estimated_cost_usd": answer.cost_usd,
                },
                "metadata": {"experiment": experiment_name},
            }
        )

    async def flush(self) -> dict[str, Any]:
        if not (self.live and self.api_key):
            return {"provider": self.provider, "sent": len(self.events), "dry_run": True}

        status = await asyncio.to_thread(
            _post_json,
            f"{self.base_url}/v1/experiment/insert",
            {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            {"project_name": self.project_name, "events": self.events},
        )
        return {"provider": self.provider, "sent": len(self.events), "dry_run": False, "status": status}


class AsyncLangSmithExporter:
    def __init__(
        self,
        api_key: str | None = None,
        live: bool = False,
        base_url: str = "https://api.smith.langchain.com",
    ) -> None:
        self.api_key = api_key or os.environ.get("LANGSMITH_API_KEY")
        self.live = live
        self.base_url = base_url.rstrip("/")
        self.runs: list[dict[str, Any]] = []
        self.feedback: list[dict[str, Any]] = []

    @property
    def provider(self) -> str:
        return "langsmith"

    async def record(
        self,
        experiment_name: str,
        answer: RagAnswer,
        metrics: RagMetricsResult,
    ) -> None:
        await asyncio.sleep(0)
        run_id = f"ls_{experiment_name}_{answer.case_id}"
        self.runs.append(
            {
                "id": run_id,
                "name": "AsyncRagSupportPipeline",
                "run_type": "chain",
                "session_name": experiment_name,
                "reference_example_id": answer.case_id,
                "inputs": {"query": answer.query},
                "outputs": {"answer": answer.answer, "citations": answer.citations},
                "extra": {
                    "metadata": {
                        "latency_ms": answer.latency_ms,
                        "cost_usd": answer.cost_usd,
                    }
                },
            }
        )
        for key in ("faithfulness", "citation_validity", "abstention_accuracy", "fact_recall"):
            self.feedback.append(
                {
                    "run_id": run_id,
                    "key": key,
                    "score": float(getattr(metrics, key)),
                }
            )

    async def flush(self) -> dict[str, Any]:
        if not (self.live and self.api_key):
            return {"provider": self.provider, "sent": len(self.runs), "dry_run": True}

        status = await asyncio.to_thread(
            _post_json,
            f"{self.base_url}/runs/batch",
            {
                "x-api-key": self.api_key,
                "Content-Type": "application/json",
            },
            {"post": self.runs, "feedback": self.feedback},
        )
        return {"provider": self.provider, "sent": len(self.runs), "dry_run": False, "status": status}


class AsyncLangfuseExporter:
    def __init__(
        self,
        public_key: str | None = None,
        secret_key: str | None = None,
        live: bool = False,
        base_url: str = "https://cloud.langfuse.com",
    ) -> None:
        self.public_key = public_key or os.environ.get("LANGFUSE_PUBLIC_KEY")
        self.secret_key = secret_key or os.environ.get("LANGFUSE_SECRET_KEY")
        self.live = live
        self.base_url = (os.environ.get("LANGFUSE_HOST") or base_url).rstrip("/")
        self.batch: list[dict[str, Any]] = []

    @property
    def provider(self) -> str:
        return "langfuse"

    async def record(
        self,
        experiment_name: str,
        answer: RagAnswer,
        metrics: RagMetricsResult,
    ) -> None:
        await asyncio.sleep(0)
        trace_id = f"lf_{experiment_name}_{answer.case_id}"
        self.batch.append(
            {
                "id": f"evt_{trace_id}",
                "type": "trace-create",
                "body": {
                    "id": trace_id,
                    "name": experiment_name,
                    "input": {"query": answer.query},
                    "output": {"answer": answer.answer, "citations": answer.citations},
                },
            }
        )
        self.batch.append(
            {
                "id": f"gen_{trace_id}",
                "type": "generation-create",
                "body": {
                    "id": f"gen_span_{trace_id}",
                    "traceId": trace_id,
                    "name": "rag-generation",
                    "usage": {
                        "input": answer.prompt_tokens,
                        "output": answer.completion_tokens,
                        "totalCost": answer.cost_usd,
                    },
                },
            }
        )
        for score_name in ("faithfulness", "hallucination_rate", "citation_validity", "abstention_accuracy"):
            self.batch.append(
                {
                    "id": f"score_{trace_id}_{score_name}",
                    "type": "score-create",
                    "body": {
                        "traceId": trace_id,
                        "name": score_name,
                        "value": float(getattr(metrics, score_name)),
                    },
                }
            )

    async def flush(self) -> dict[str, Any]:
        if not (self.live and self.public_key and self.secret_key):
            return {"provider": self.provider, "sent": len(self.batch), "dry_run": True}

        raw_token = f"{self.public_key}:{self.secret_key}".encode("utf-8")
        basic = base64.b64encode(raw_token).decode("ascii")
        status = await asyncio.to_thread(
            _post_json,
            f"{self.base_url}/api/public/ingestion",
            {
                "Authorization": f"Basic {basic}",
                "Content-Type": "application/json",
            },
            {"batch": self.batch},
        )
        return {"provider": self.provider, "sent": len(self.batch), "dry_run": False, "status": status}
