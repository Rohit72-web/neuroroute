from __future__ import annotations

import asyncio
import uuid
from pathlib import Path

import httpx
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse

from app.config import ModelConfig, get_config
from app.engine import route_request
from app.pipelines.rag import ingest_document
from app.schemas import FeedbackRequest, RouteRequest, RouteResponse
from app.telemetry import (
    get_analytics_compare,
    get_analytics_summary,
    get_recent_requests,
    get_request_trace,
    init_db,
    log_feedback,
)

app = FastAPI(title="NeuroRoute-Lite", version="0.1.0")
_MAX_UPLOAD_BYTES = 10 * 1024 * 1024


@app.on_event("startup")
def _startup() -> None:
    init_db()


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
    req_id = getattr(request.state, "request_id", str(uuid.uuid4()))
    return JSONResponse(status_code=exc.status_code, content={"error": str(exc.detail), "request_id": req_id})


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    req_id = getattr(request.state, "request_id", str(uuid.uuid4()))
    return JSONResponse(status_code=500, content={"error": "Internal server error", "request_id": req_id})


def _probe_model_sync(cfg: ModelConfig) -> str:
    if not cfg.base_url or not cfg.model:
        return "down"
    if cfg.provider == "openai_compatible" and not cfg.api_key:
        return "down"
    try:
        url = cfg.base_url.rstrip("/").replace("://localhost", "://127.0.0.1")
        timeout = httpx.Timeout(connect=0.5, read=1.0, write=1.0, pool=1.0)
        with httpx.Client(timeout=timeout) as client:
            if cfg.provider == "ollama":
                resp = client.get(f"{url}/api/tags")
                if resp.status_code == 200:
                    tags = [m.get("name", "") for m in resp.json().get("models", [])]
                    if any(cfg.model == t or cfg.model.split(":")[0] == t.split(":")[0] for t in tags):
                        return "up"
                return "down"
            headers = {"Authorization": f"Bearer {cfg.api_key}"}
            resp = client.get(f"{url}/models", headers=headers)
            return "up" if resp.status_code < 400 else "down"
    except Exception:
        return "down"


@app.get("/healthz")
async def healthz() -> dict:
    cfg = get_config()

    async def _bounded_probe(mcfg: ModelConfig) -> str:
        try:
            return await asyncio.wait_for(asyncio.to_thread(_probe_model_sync, mcfg), timeout=2.0)
        except Exception:
            return "down"

    roles = list(cfg.models.keys())
    results = await asyncio.gather(*[_bounded_probe(cfg.models[r]) for r in roles])
    return {"ok": True, "models": dict(zip(roles, results))}


@app.post("/v1/route", response_model=RouteResponse)
async def v1_route(req: RouteRequest) -> RouteResponse:
    return await route_request(req)


@app.post("/v1/documents")
async def v1_documents(file: UploadFile = File(...)) -> dict:
    filename = Path(file.filename or "upload.txt").name
    ext = Path(filename).suffix.lower()
    if ext not in {".pdf", ".txt"}:
        raise HTTPException(status_code=400, detail="Only PDF and TXT files are supported")

    raw = await file.read()
    if len(raw) > _MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=400, detail="File exceeds 10 MB limit")
    if ext == ".pdf" and not raw.startswith(b"%PDF"):
        raise HTTPException(status_code=400, detail="Invalid PDF magic bytes")

    return ingest_document(raw, filename)


@app.get("/v1/requests")
async def v1_requests(limit: int = 50, system: str | None = None) -> list[dict]:
    return get_recent_requests(limit=limit, system=system)


@app.get("/v1/requests/{request_id}", response_model=RouteResponse)
async def v1_request_detail(request_id: str) -> RouteResponse:
    trace = get_request_trace(request_id)
    if trace is None:
        raise HTTPException(status_code=404, detail="Request not found")
    return trace


@app.get("/v1/analytics/summary")
async def v1_analytics_summary(system: str | None = None) -> dict:
    return get_analytics_summary(system=system)


@app.get("/v1/analytics/compare")
async def v1_analytics_compare() -> dict:
    return get_analytics_compare()


@app.post("/v1/feedback")
async def v1_feedback(body: FeedbackRequest) -> dict:
    log_feedback(body.request_id, body.thumbs, body.note)
    return {"ok": True}
