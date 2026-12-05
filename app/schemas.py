from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class Intent(str, Enum):
    general_qa = "general_qa"
    doc_qa = "doc_qa"
    coding = "coding"
    math = "math"
    vision = "vision"


class Risk(str, Enum):
    low = "low"
    mid = "mid"
    high = "high"


class Modality(str, Enum):
    text = "text"
    pdf = "pdf"
    image = "image"


class Status(str, Enum):
    answered = "answered"
    low_confidence = "low_confidence"
    abstained = "abstained"
    error = "error"


class ModelRole(str, Enum):
    S = "S"
    M = "M"
    L = "L"
    V = "V"
    VLM = "VLM"


class Analysis(BaseModel):
    intent: Intent
    modality: Modality
    risk: Risk
    needs_rag: bool
    needs_tool: bool
    needs_vision: bool
    complexity: float
    p_correct_S: float
    analyzer_source: str


class NodeSpec(BaseModel):
    node_id: str
    kind: str
    model_role: ModelRole | None = None
    depends_on: list[str] = Field(default_factory=list)
    timeout_s: float = 30.0


class Plan(BaseModel):
    plan_id: str
    rung: int
    nodes: list[NodeSpec]
    hedge_with: str | None = None
    est_cost_usd: float
    est_latency_ms: int


class NodeResult(BaseModel):
    node_id: str
    kind: str
    model_name: str | None = None
    ok: bool
    output_text: str | None = None
    latency_ms: int
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    error: str | None = None
    extra: dict[str, Any] = Field(default_factory=dict)


class ConfidenceReport(BaseModel):
    hard_check: int | None = None
    consistency: float | None = None
    verifier_score: float | None = None
    grounding: float | None = None
    logprob_mean: float | None = None
    p_correct_prior: float
    confidence: float
    calibrated: bool


class RungTrace(BaseModel):
    rung: int
    plan_id: str
    nodes: list[NodeResult]
    confidence: ConfidenceReport
    passed_gate: bool
    cancelled: bool = False


class RouteResponse(BaseModel):
    request_id: str
    answer: str | None = None
    status: Status
    needs_human_review: bool
    analysis: Analysis
    tau: float
    final_confidence: float
    final_plan_id: str
    cache_hit: bool
    rungs: list[RungTrace]
    total_latency_ms: int
    total_cost_usd: float
    total_tokens_in: int
    total_tokens_out: int
    citations: list[dict[str, Any]] = Field(default_factory=list)


class RouteOptions(BaseModel):
    system: str = "neuroroute"
    force_plan: str | None = None
    disable_cache: bool = False


class RouteRequest(BaseModel):
    query: str
    documents: list[str] = Field(default_factory=list)
    image_b64: str | None = None
    options: RouteOptions = Field(default_factory=RouteOptions)


class FeedbackRequest(BaseModel):
    request_id: str
    thumbs: int
    note: str = ""
