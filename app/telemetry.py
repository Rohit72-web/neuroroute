from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from app.config import get_config
from app.schemas import NodeResult, RouteResponse


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def get_connection(db_path: str | None = None) -> sqlite3.Connection:
    path = db_path or get_config().db_path
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: str | None = None) -> None:
    with get_connection(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS requests (
              request_id TEXT PRIMARY KEY,
              created_at TEXT,
              system TEXT,
              query TEXT,
              intent TEXT, risk TEXT, modality TEXT,
              status TEXT, final_plan_id TEXT,
              final_confidence REAL, tau REAL,
              cache_hit INTEGER, escalated INTEGER, rung_count INTEGER,
              total_latency_ms INTEGER, total_cost_usd REAL,
              total_tokens_in INTEGER, total_tokens_out INTEGER,
              bench_id TEXT,
              graded_correct INTEGER
            );
            CREATE TABLE IF NOT EXISTS nodes (
              id INTEGER PRIMARY KEY AUTOINCREMENT,
              request_id TEXT, rung INTEGER, node_id TEXT, kind TEXT,
              model_name TEXT, ok INTEGER, latency_ms INTEGER,
              tokens_in INTEGER, tokens_out INTEGER, cost_usd REAL, error TEXT,
              FOREIGN KEY (request_id) REFERENCES requests(request_id)
            );
            CREATE TABLE IF NOT EXISTS feedback (
              request_id TEXT, thumbs INTEGER, note TEXT, created_at TEXT
            );
            CREATE TABLE IF NOT EXISTS request_traces (
              request_id TEXT PRIMARY KEY,
              response_json TEXT,
              FOREIGN KEY (request_id) REFERENCES requests(request_id)
            );
            """
        )


def log_node(
    request_id: str,
    rung: int,
    node: NodeResult,
    db_path: str | None = None,
) -> None:
    init_db(db_path)
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO nodes (
              request_id, rung, node_id, kind, model_name, ok,
              latency_ms, tokens_in, tokens_out, cost_usd, error
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                request_id,
                rung,
                node.node_id,
                node.kind,
                node.model_name,
                1 if node.ok else 0,
                node.latency_ms,
                node.tokens_in,
                node.tokens_out,
                node.cost_usd,
                node.error,
            ),
        )


def log_request(
    resp: RouteResponse,
    query: str,
    system: str = "neuroroute",
    bench_id: str | None = None,
    graded_correct: int | None = None,
    db_path: str | None = None,
) -> None:
    init_db(db_path)
    rung_count = len(resp.rungs)
    escalated = 1 if rung_count > 1 else 0
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO requests (
              request_id, created_at, system, query, intent, risk, modality,
              status, final_plan_id, final_confidence, tau,
              cache_hit, escalated, rung_count,
              total_latency_ms, total_cost_usd, total_tokens_in, total_tokens_out,
              bench_id, graded_correct
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                resp.request_id,
                _utc_now(),
                system,
                query,
                resp.analysis.intent.value,
                resp.analysis.risk.value,
                resp.analysis.modality.value,
                resp.status.value,
                resp.final_plan_id,
                resp.final_confidence,
                resp.tau,
                1 if resp.cache_hit else 0,
                escalated,
                rung_count,
                resp.total_latency_ms,
                resp.total_cost_usd,
                resp.total_tokens_in,
                resp.total_tokens_out,
                bench_id,
                graded_correct,
            ),
        )
        for rung_trace in resp.rungs:
            for node in rung_trace.nodes:
                conn.execute(
                    """
                    INSERT INTO nodes (
                      request_id, rung, node_id, kind, model_name, ok,
                      latency_ms, tokens_in, tokens_out, cost_usd, error
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        resp.request_id,
                        rung_trace.rung,
                        node.node_id,
                        node.kind,
                        node.model_name,
                        1 if node.ok else 0,
                        node.latency_ms,
                        node.tokens_in,
                        node.tokens_out,
                        node.cost_usd,
                        node.error,
                    ),
                )
        conn.execute(
            "INSERT OR REPLACE INTO request_traces (request_id, response_json) VALUES (?, ?)",
            (resp.request_id, resp.model_dump_json()),
        )


def log_feedback(request_id: str, thumbs: int, note: str = "", db_path: str | None = None) -> None:
    init_db(db_path)
    with get_connection(db_path) as conn:
        conn.execute(
            "INSERT INTO feedback (request_id, thumbs, note, created_at) VALUES (?, ?, ?, ?)",
            (request_id, thumbs, note, _utc_now()),
        )


def get_recent_requests(
    limit: int = 50, system: str | None = None, db_path: str | None = None
) -> list[dict[str, Any]]:
    init_db(db_path)
    with get_connection(db_path) as conn:
        if system:
            rows = conn.execute(
                "SELECT * FROM requests WHERE system = ? ORDER BY created_at DESC LIMIT ?",
                (system, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM requests ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]


def get_request_trace(request_id: str, db_path: str | None = None) -> RouteResponse | None:
    init_db(db_path)
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT response_json FROM request_traces WHERE request_id = ?",
            (request_id,),
        ).fetchone()
        if not row:
            return None
        return RouteResponse.model_validate_json(row["response_json"])


def _compute_ece(confidences: list[float], correct: list[int], n_bins: int = 10) -> float:
    if not confidences:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(confidences)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        in_bin = [
            (c, y)
            for c, y in zip(confidences, correct)
            if ((c >= lo and c <= hi) if i == n_bins - 1 else (c >= lo and c < hi))
        ]
        if in_bin:
            acc = sum(y for _, y in in_bin) / len(in_bin)
            avg_conf = sum(c for c, _ in in_bin) / len(in_bin)
            ece += (len(in_bin) / n) * abs(acc - avg_conf)
    return round(float(ece), 4)


def get_analytics_summary(system: str | None = None, db_path: str | None = None) -> dict[str, Any]:
    init_db(db_path)
    with get_connection(db_path) as conn:
        if system:
            rows = conn.execute("SELECT * FROM requests WHERE system = ?", (system,)).fetchall()
        else:
            rows = conn.execute("SELECT * FROM requests").fetchall()
    items = [dict(r) for r in rows]
    n = len(items)
    if n == 0:
        return {
            "n": 0,
            "accuracy": 0.0,
            "mean_cost_usd": 0.0,
            "latency_p50_ms": 0,
            "latency_p95_ms": 0,
            "escalation_rate": 0.0,
            "cache_hit_rate": 0.0,
            "plan_usage": {},
            "ece": 0.0,
        }

    graded = [r for r in items if r["graded_correct"] is not None]
    accuracy = sum(r["graded_correct"] for r in graded) / len(graded) if graded else 0.0
    mean_cost = sum(r["total_cost_usd"] or 0.0 for r in items) / n
    latencies = [r["total_latency_ms"] or 0 for r in items]
    p50 = int(np.percentile(latencies, 50))
    p95 = int(np.percentile(latencies, 95))
    esc_rate = sum(1 for r in items if r["escalated"]) / n
    cache_rate = sum(1 for r in items if r["cache_hit"]) / n

    plan_usage: dict[str, int] = {}
    for r in items:
        pid = r["final_plan_id"] or "unknown"
        plan_usage[pid] = plan_usage.get(pid, 0) + 1

    ece = _compute_ece(
        [float(r["final_confidence"] or 0.0) for r in graded],
        [int(r["graded_correct"]) for r in graded],
    )
    return {
        "n": n,
        "accuracy": round(accuracy, 4),
        "mean_cost_usd": round(mean_cost, 6),
        "latency_p50_ms": p50,
        "latency_p95_ms": p95,
        "escalation_rate": round(esc_rate, 4),
        "cache_hit_rate": round(cache_rate, 4),
        "plan_usage": plan_usage,
        "ece": ece,
    }


def get_analytics_compare(db_path: str | None = None) -> dict[str, dict[str, Any]]:
    init_db(db_path)
    with get_connection(db_path) as conn:
        systems = [r[0] for r in conn.execute("SELECT DISTINCT system FROM requests").fetchall() if r[0]]
    return {sys_name: get_analytics_summary(system=sys_name, db_path=db_path) for sys_name in systems}
