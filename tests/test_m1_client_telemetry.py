from __future__ import annotations

import asyncio

from app.config import ModelConfig, get_config
from app.models.client import ModelClient, RawModelOutput, compute_cost_usd, redact_pii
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
from app.telemetry import (
    get_analytics_summary,
    get_recent_requests,
    get_request_trace,
    init_db,
    log_node,
    log_request,
)


def test_cost_accounting() -> None:
    mcfg = ModelConfig(
        role="M",
        provider="openai_compatible",
        base_url="https://example.com/v1",
        api_key="test-key",
        model="test-m",
        max_tokens=512,
        price_in_per_mtok=0.50,
        price_out_per_mtok=1.50,
    )
    cost = compute_cost_usd(mcfg, tokens_in=2000, tokens_out=1000)
    expected = (2000 / 1e6) * 0.50 + (1000 / 1e6) * 1.50
    assert abs(cost - expected) < 1e-12


def test_pii_redaction() -> None:
    text = "Email me at alice@example.com, call 9876543210, Aadhaar 1234 5678 9012, card 4111-2222-3333-4444."
    redacted = redact_pii(text)
    assert "alice@example.com" not in redacted and "[EMAIL]" in redacted
    assert "9876543210" not in redacted and "[PHONE]" in redacted
    assert "1234 5678 9012" not in redacted and "[ID]" in redacted
    assert "4111-2222-3333-4444" not in redacted and "[CARD]" in redacted


def test_client_retry_and_cooldown() -> None:
    calls = {"n": 0}

    def fake_transport(mcfg, messages, temperature, max_tokens, image_b64):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("transient")
        return RawModelOutput(text="ok", tokens_in=10, tokens_out=5)

    cfg = get_config()
    client = ModelClient(config=cfg, transport_override=fake_transport)
    res = asyncio.run(client.generate("S", [{"role": "user", "content": "hi"}]))
    assert res.ok is True
    assert res.output_text == "ok"
    assert calls["n"] == 2

    def always_fail(mcfg, messages, temperature, max_tokens, image_b64):
        raise RuntimeError("down")

    client2 = ModelClient(config=cfg, transport_override=always_fail)
    res2 = asyncio.run(client2.generate("S", [{"role": "user", "content": "hi"}]))
    assert res2.ok is False
    assert not client2.is_available("S")


def test_telemetry_writes_request_and_nodes(tmp_path) -> None:
    db = str(tmp_path / "test.db")
    init_db(db)

    node = NodeResult(
        node_id="s1",
        kind="llm",
        model_name="qwen2.5:1.5b",
        ok=True,
        output_text="Paris",
        latency_ms=42,
        tokens_in=12,
        tokens_out=3,
        cost_usd=0.0,
    )
    log_node("req-node-only", 0, node, db_path=db)

    resp = RouteResponse(
        request_id="req-1",
        answer="Paris",
        status=Status.answered,
        needs_human_review=False,
        analysis=Analysis(
            intent=Intent.general_qa,
            modality=Modality.text,
            risk=Risk.low,
            needs_rag=False,
            needs_tool=False,
            needs_vision=False,
            complexity=0.1,
            p_correct_S=0.8,
            analyzer_source="rules",
        ),
        tau=0.70,
        final_confidence=0.9,
        final_plan_id="S1",
        cache_hit=False,
        rungs=[
            RungTrace(
                rung=0,
                plan_id="S1",
                nodes=[node],
                confidence=ConfidenceReport(
                    p_correct_prior=0.8,
                    confidence=0.9,
                    calibrated=False,
                ),
                passed_gate=True,
            )
        ],
        total_latency_ms=42,
        total_cost_usd=0.0,
        total_tokens_in=12,
        total_tokens_out=3,
    )
    log_request(resp, query="What is the capital of France?", db_path=db)

    recent = get_recent_requests(limit=10, db_path=db)
    assert len(recent) == 1
    assert recent[0]["request_id"] == "req-1"

    loaded = get_request_trace("req-1", db_path=db)
    assert loaded is not None
    assert loaded.final_plan_id == "S1"

    summary = get_analytics_summary(system="neuroroute", db_path=db)
    assert summary["n"] == 1
    assert summary["plan_usage"]["S1"] == 1
