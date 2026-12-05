from __future__ import annotations

import asyncio

from app.cache import SemanticCache
from app.confidence import fuse_confidence
from app.config import ModelConfig, get_config
from app.engine import route_request
from app.escalation import evaluate_gate
from app.models.client import ModelClient, RawModelOutput
from app.schemas import Risk, RouteRequest, RouteResponse, Status


def test_cache() -> None:
    cache = SemanticCache()
    stored_low = cache.store("What is the capital of France?", "Paris", 0.95, Risk.low, Status.answered)
    assert stored_low is True
    assert cache.lookup("What is the capital of France?") is not None
    assert cache.lookup("Explain quantum chromodynamics in detail") is None

    stored_high = cache.store("What dose of ibuprofen?", "Consult a doctor.", 0.99, Risk.high, Status.answered)
    assert stored_high is False


def test_confidence_override() -> None:
    c0 = fuse_confidence(hard_check=0, consistency=1.0, verifier_score=1.0, p_correct_prior=0.9, use_calibrator=False)
    assert c0.confidence == 0.0

    c1 = fuse_confidence(hard_check=1, consistency=0.2, p_correct_prior=0.2, use_calibrator=False)
    assert c1.confidence >= 0.90


def test_gate_and_stall() -> None:
    d_stall = evaluate_gate(
        confidence=0.52,
        risk=Risk.low,
        ladder=["S1", "M1", "L1_Vf"],
        current_rung_idx=1,
        rung_count=2,
        spent_cost_usd=0.0005,
        elapsed_ms=100,
        prev_confidences=[0.50, 0.51],
    )
    assert d_stall.action == "stop"

    d_max = evaluate_gate(
        confidence=0.60,
        risk=Risk.low,
        ladder=["S1", "M1", "L1_Vf"],
        current_rung_idx=2,
        rung_count=3,
        spent_cost_usd=0.001,
        elapsed_ms=100,
        prev_confidences=[0.40, 0.50],
    )
    assert d_max.action == "stop"

    d_cap = evaluate_gate(
        confidence=0.50,
        risk=Risk.low,
        ladder=["S1", "M1", "L1_Vf"],
        current_rung_idx=1,
        rung_count=2,
        spent_cost_usd=0.0019,
        elapsed_ms=100,
        prev_confidences=[0.40],
    )
    assert d_cap.action == "stop"


def test_api_contracts(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("app.confidence.load_calibrator", lambda: None)

    def fake_transport(mcfg: ModelConfig, messages, temperature, max_tokens, image_b64):
        if "classify user requests" in messages[0]["content"].lower():
            return RawModelOutput(
                text='{"intent": "general_qa", "risk": "low", "needs_tool": false, "complexity": 0.1}',
                tokens_in=10,
                tokens_out=15,
            )
        return RawModelOutput(text="Paris", tokens_in=10, tokens_out=3)

    cfg = get_config()
    client = ModelClient(config=cfg, transport_override=fake_transport)
    cache = SemanticCache()
    db = str(tmp_path / "api.db")

    resp = asyncio.run(
        route_request(
            RouteRequest(query="What is the capital of France?"),
            client=client,
            cache=cache,
            config=cfg,
            db_path=db,
        )
    )
    validated = RouteResponse.model_validate(resp.model_dump())
    assert validated.final_plan_id == "S1"
    assert validated.status == Status.answered

    # Second identical query hits semantic cache
    resp2 = asyncio.run(
        route_request(
            RouteRequest(query="What is the capital of France?"),
            client=client,
            cache=cache,
            config=cfg,
            db_path=db,
        )
    )
    assert resp2.cache_hit is True
    assert resp2.final_plan_id == "C"
