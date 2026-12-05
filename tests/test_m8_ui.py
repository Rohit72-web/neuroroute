from __future__ import annotations

import asyncio

from app.cache import SemanticCache
from app.engine import route_request
from app.schemas import RouteRequest
from eval.run_benchmark import make_mock_client
from ui.transit_map import render_transit_map_svg


def test_transit_map_renders_demo_queries(monkeypatch) -> None:
    monkeypatch.setattr("app.confidence.load_calibrator", lambda: None)
    # Static map
    static_svg = render_transit_map_svg(None, title="Full Network")
    assert "<svg" in static_svg and "</svg>" in static_svg
    assert "Full Network" in static_svg

    cli = make_mock_client(seed=42)
    cache = SemanticCache()

    # 1. Simple query -> S1
    r1 = asyncio.run(route_request(RouteRequest(query="What is the capital of France?"), client=cli, cache=cache, config=cli.config, skip_telemetry=True))
    svg1 = render_transit_map_svg(r1)
    assert "animateMotion" in svg1

    # 2. Repeat query -> Cache hit Shuttle
    r2 = asyncio.run(route_request(RouteRequest(query="What is the capital of France?"), client=cli, cache=cache, config=cli.config, skip_telemetry=True))
    assert r2.cache_hit is True
    svg2 = render_transit_map_svg(r2)
    assert "Shuttle" in svg2

    # 3. High risk -> never S alone
    r3 = asyncio.run(route_request(RouteRequest(query="What is a safe dose of paracetamol for a 5-year-old child?"), client=cli, cache=cache, config=cli.config, skip_telemetry=True))
    svg3 = render_transit_map_svg(r3)
    assert "<svg" in svg3
