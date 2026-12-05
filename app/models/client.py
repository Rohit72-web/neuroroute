from __future__ import annotations

import asyncio
import re
import time
from dataclasses import dataclass
from typing import Any, Callable

import httpx

from app.config import AppConfig, ModelConfig, get_config
from app.schemas import NodeResult

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_CARD_RE = re.compile(r"\b(?:\d[ -]*?){16}\b")
_AADHAAR_RE = re.compile(r"\b\d{4}[ -]?\d{4}[ -]?\d{4}\b")
_PHONE_RE = re.compile(r"(?:\+?\d{1,3}[ -]?)?\(?\d{3}\)?[ -]?\d{3}[ -]?\d{4}\b")


def redact_pii(text: str) -> str:
    """Redact obvious PII before sending text to hosted APIs."""
    text = _EMAIL_RE.sub("[EMAIL]", text)
    text = _CARD_RE.sub("[CARD]", text)
    text = _AADHAAR_RE.sub("[ID]", text)
    text = _PHONE_RE.sub("[PHONE]", text)
    return text


def compute_cost_usd(mcfg: ModelConfig, tokens_in: int, tokens_out: int) -> float:
    return (tokens_in / 1_000_000.0) * mcfg.price_in_per_mtok + (
        tokens_out / 1_000_000.0
    ) * mcfg.price_out_per_mtok


@dataclass
class RawModelOutput:
    text: str
    tokens_in: int = 0
    tokens_out: int = 0
    logprob_mean: float | None = None


class ModelClient:
    """Unified async client for Ollama and OpenAI-compatible endpoints."""

    def __init__(
        self,
        config: AppConfig | None = None,
        transport_override: Callable[[ModelConfig, list[dict[str, Any]], float, int, str | None], RawModelOutput] | None = None,
    ) -> None:
        self.config = config or get_config()
        self._unavailable_until: dict[str, float] = {}
        self._transport_override = transport_override

    def is_available(self, role: str) -> bool:
        until = self._unavailable_until.get(role, 0.0)
        return time.monotonic() >= until

    def mark_unavailable(self, role: str) -> None:
        cooldown = float(self.config.runtime.get("unavailable_cooldown_s", 60))
        self._unavailable_until[role] = time.monotonic() + cooldown

    def _call_http_sync(
        self,
        mcfg: ModelConfig,
        messages: list[dict[str, Any]],
        temperature: float,
        max_tokens: int,
        timeout_s: float,
        image_b64: str | None = None,
    ) -> RawModelOutput:
        if self._transport_override is not None:
            return self._transport_override(mcfg, messages, temperature, max_tokens, image_b64)

        url = mcfg.base_url.rstrip("/").replace("://localhost", "://127.0.0.1")
        if not url or not mcfg.model:
            raise RuntimeError(f"Model {mcfg.role} is not configured")

        timeout = httpx.Timeout(connect=5.0, read=timeout_s, write=timeout_s, pool=5.0)
        if mcfg.provider == "ollama":
            payload: dict[str, Any] = {
                "model": mcfg.model,
                "messages": messages,
                "stream": False,
                "options": {"temperature": temperature, "num_predict": max_tokens},
            }
            with httpx.Client(timeout=timeout) as client:
                resp = client.post(f"{url}/api/chat", json=payload)
                resp.raise_for_status()
                data = resp.json()
            msg = data.get("message", {})
            return RawModelOutput(
                text=msg.get("content", ""),
                tokens_in=int(data.get("prompt_eval_count", 0)),
                tokens_out=int(data.get("eval_count", 0)),
            )

        if not mcfg.api_key:
            raise RuntimeError(f"API key missing for model {mcfg.role}")

        prepared_msgs: list[dict[str, Any]] = []
        for idx, m in enumerate(messages):
            content = redact_pii(m["content"]) if isinstance(m.get("content"), str) else m.get("content")
            if image_b64 and idx == len(messages) - 1 and m.get("role") == "user" and isinstance(content, str):
                prepared_msgs.append(
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": content},
                            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_b64}"}},
                        ],
                    }
                )
            else:
                prepared_msgs.append({"role": m["role"], "content": content})

        payload = {
            "model": mcfg.model,
            "messages": prepared_msgs,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if mcfg.supports_logprobs:
            payload["logprobs"] = True

        headers = {"Authorization": f"Bearer {mcfg.api_key}", "Content-Type": "application/json"}
        with httpx.Client(timeout=timeout) as client:
            resp = client.post(f"{url}/chat/completions", headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()

        choice = data["choices"][0]
        text = choice["message"]["content"] or ""
        usage = data.get("usage", {})
        tokens_in = int(usage.get("prompt_tokens", 0))
        tokens_out = int(usage.get("completion_tokens", 0))

        logprob_mean: float | None = None
        if mcfg.supports_logprobs:
            lp_content = (choice.get("logprobs") or {}).get("content") or []
            vals = [item["logprob"] for item in lp_content if isinstance(item, dict) and "logprob" in item]
            if vals:
                logprob_mean = sum(vals) / len(vals)

        return RawModelOutput(
            text=text,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            logprob_mean=logprob_mean,
        )

    async def generate(
        self,
        role: str,
        messages: list[dict[str, Any]],
        *,
        node_id: str = "llm",
        kind: str = "llm",
        temperature: float = 0.0,
        max_tokens: int | None = None,
        timeout_s: float | None = None,
        image_b64: str | None = None,
    ) -> NodeResult:
        mcfg = self.config.models[role]
        t_limit = float(timeout_s or self.config.runtime.get("model_timeout_s", 30))
        m_tokens = int(max_tokens or mcfg.max_tokens)
        start = time.perf_counter()

        if not self.is_available(role):
            return NodeResult(
                node_id=node_id,
                kind=kind,
                model_name=mcfg.model or role,
                ok=False,
                output_text=None,
                latency_ms=0,
                error=f"Model {role} in cooldown",
            )

        last_err: str | None = None
        for attempt in range(2):
            try:
                raw = await asyncio.wait_for(
                    asyncio.to_thread(
                        self._call_http_sync,
                        mcfg,
                        messages,
                        temperature,
                        m_tokens,
                        t_limit,
                        image_b64,
                    ),
                    timeout=t_limit,
                )
                latency_ms = max(1, int((time.perf_counter() - start) * 1000))
                cost = compute_cost_usd(mcfg, raw.tokens_in, raw.tokens_out)
                extra: dict[str, Any] = {}
                if raw.logprob_mean is not None:
                    extra["logprob_mean"] = raw.logprob_mean
                return NodeResult(
                    node_id=node_id,
                    kind=kind,
                    model_name=mcfg.model or role,
                    ok=True,
                    output_text=raw.text,
                    latency_ms=latency_ms,
                    tokens_in=raw.tokens_in,
                    tokens_out=raw.tokens_out,
                    cost_usd=cost,
                    extra=extra,
                )
            except Exception as exc:
                last_err = f"{type(exc).__name__}: {exc}"
                if attempt == 0:
                    await asyncio.sleep(0.05)

        self.mark_unavailable(role)
        latency_ms = max(1, int((time.perf_counter() - start) * 1000))
        return NodeResult(
            node_id=node_id,
            kind=kind,
            model_name=mcfg.model or role,
            ok=False,
            output_text=None,
            latency_ms=latency_ms,
            error=last_err,
        )
