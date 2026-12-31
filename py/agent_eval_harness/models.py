from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class TrajectorySpecModel(BaseModel):
    model_config = ConfigDict(frozen=True)

    mode: Literal["strict", "unordered", "subset", "superset"]
    expectedTools: list[str]
    forbiddenTools: list[str] = Field(default_factory=list)


class BudgetSpecModel(BaseModel):
    model_config = ConfigDict(frozen=True)

    maxLatencyMs: float
    maxCostUsd: float
    maxSteps: int


class GoldenCaseModel(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    category: str
    query: str
    orderId: str | None = None
    mustAbstain: bool
    trajectory: TrajectorySpecModel
    expectedFacts: list[str] = Field(default_factory=list)
    expectedCitations: list[str] = Field(default_factory=list)
    budgets: BudgetSpecModel


class RetrievedChunk(BaseModel):
    model_config = ConfigDict(frozen=True)

    doc_id: str
    title: str
    text: str
    score: float


class RagAnswer(BaseModel):
    model_config = ConfigDict(frozen=True)

    case_id: str
    query: str
    answer: str
    abstained: bool
    citations: list[str]
    retrieved_chunks: list[RetrievedChunk]
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float


class RagMetricsResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    case_id: str
    faithfulness: float = Field(ge=0.0, le=1.0)
    hallucination_rate: float = Field(ge=0.0, le=1.0)
    context_precision: float = Field(ge=0.0, le=1.0)
    context_recall: float = Field(ge=0.0, le=1.0)
    citation_validity: float = Field(ge=0.0, le=1.0)
    abstention_accuracy: float = Field(ge=0.0, le=1.0)
    fact_recall: float = Field(ge=0.0, le=1.0)


class RubricVerdict(BaseModel):
    model_config = ConfigDict(frozen=True)

    score: float = Field(ge=0.0, le=1.0)
    passed: bool
    supported_facts: list[str]
    missing_facts: list[str]
    unsupported_numbers: list[str]
    verbosity_penalty: float = Field(ge=0.0, le=0.5)
    rationale: str


WinnerLabel = Literal["A", "B", "tie"]


class PairwiseVerdict(BaseModel):
    model_config = ConfigDict(frozen=True)

    winner: WinnerLabel
    forward_pick: WinnerLabel
    reverse_pick: WinnerLabel
    position_consistent: bool
    score_a: float = Field(ge=0.0, le=1.0)
    score_b: float = Field(ge=0.0, le=1.0)
    rationale: str


class CalibrationItem(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    trap: str
    query: str
    context: str
    requiredFacts: list[str]
    candidateA: str
    candidateB: str
    humanWinner: WinnerLabel
    humanPassA: bool
    humanPassB: bool


class JudgeCalibrationSummary(BaseModel):
    model_config = ConfigDict(frozen=True)

    judge_name: str
    total_items: int
    pairwise_accuracy: float
    pairwise_kappa: float
    binary_rubric_kappa: float
    position_flip_rate: float
    verbosity_trap_error_rate: float
