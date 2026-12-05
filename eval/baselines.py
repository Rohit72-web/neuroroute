from __future__ import annotations

import time
import uuid
from pathlib import Path
from typing import Any

from app.config import get_config
from app.models.client import ModelClient
from app.schemas import (
    Analysis,
    ConfidenceReport,
    Intent,
    Modality,
    NodeResult,
    Risk,
    RouteResponse,
    RungTrace,
    Status,
)

DOCS_DIR = Path(__file__).resolve().parent.parent / "data" / "docs"


def _load_doc_context(doc_name: str | None) -> str:
    if not doc_name:
        return ""
    p = DOCS_DIR / doc_name
    if not p.exists():
        return ""
    return p.read_text(encoding="utf-8")[:6000]


async def run_fixed_model_baseline(
    system: str,
    role: str,
    query: str,
    client: ModelClient,
    doc_name: str | None = None,
) -> RouteResponse:
    """Run B1 (always S), B2 (always M), or B3 (always L)."""
    cfg = get_config()
    req_id = str(uuid.uuid4())
    t0 = time.perf_counter()

    doc_text = _load_doc_context(doc_name)
    if doc_text:
        messages = [
            {
                "role": "system",
                "content": (
                    "Answer only from the passages inside the DOCUMENT block. "
                    "Cite page markers like [PAGE 2] after each claim. "
                    'If not in the document, reply: "Not found in the provided document."'
                ),
            },
            {"role": "user", "content": f"<DOCUMENT>\n{doc_text}\n</DOCUMENT>\nQuestion: {query}"},
        ]
        intent = Intent.doc_qa
        modality = Modality.pdf
    else:
        messages = [
            {"role": "system", "content": "Answer the question accurately and concisely. If you are not sure, say so instead of guessing."},
            {"role": "user", "content": query},
        ]
        intent = Intent.general_qa
        modality = Modality.text

    node: NodeResult = await client.generate(role, messages, node_id=f"{system}_{role}", kind="llm")
    total_ms = max(1, int((time.perf_counter() - t0) * 1000))
    status = Status.answered if node.ok else Status.error

    return RouteResponse(
        request_id=req_id,
        answer=node.output_text,
        status=status,
        needs_human_review=False,
        analysis=Analysis(
            intent=intent,
            modality=modality,
            risk=Risk.low,
            needs_rag=bool(doc_text),
            needs_tool=False,
            needs_vision=False,
            complexity=0.5,
            p_correct_S=0.5,
            analyzer_source="baseline",
        ),
        tau=cfg.tiers["low"].tau,
        final_confidence=0.5,
        final_plan_id=f"{system}_{role}",
        cache_hit=False,
        rungs=[
            RungTrace(
                rung=0,
                plan_id=f"{system}_{role}",
                nodes=[node],
                confidence=ConfidenceReport(p_correct_prior=0.5, confidence=0.5, calibrated=False),
                passed_gate=node.ok,
            )
        ],
        total_latency_ms=total_ms,
        total_cost_usd=node.cost_usd,
        total_tokens_in=node.tokens_in,
        total_tokens_out=node.tokens_out,
    )
