from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")


class ModelConfig(BaseModel):
    role: str
    provider: str
    base_url: str
    api_key: str
    model: str
    max_tokens: int
    price_in_per_mtok: float
    price_out_per_mtok: float
    supports_logprobs: bool = False


class TierConfig(BaseModel):
    tau: float
    latency_budget_ms: int
    cost_cap_usd: float
    hard_latency_cap_ms: int


class AppConfig(BaseModel):
    models: dict[str, ModelConfig]
    embeddings: dict[str, Any]
    nli: dict[str, Any]
    cache: dict[str, Any]
    retrieval: dict[str, Any]
    tiers: dict[str, TierConfig]
    escalation: dict[str, Any]
    sandbox: dict[str, Any]
    runtime: dict[str, Any]
    db_path: str


def _resolve_model(role: str, raw: dict[str, Any]) -> ModelConfig:
    base_url = os.getenv(raw.get("base_url_env", ""), "").strip()
    if role == "S" and not base_url:
        base_url = "http://localhost:11434"
    api_key = os.getenv(raw.get("api_key_env", ""), "").strip() if raw.get("api_key_env") else ""
    model_name = raw.get("model") or ""
    if raw.get("model_env"):
        env_model = os.getenv(raw["model_env"], "").strip()
        if env_model:
            model_name = env_model
    return ModelConfig(
        role=role,
        provider=raw["provider"],
        base_url=base_url,
        api_key=api_key,
        model=model_name,
        max_tokens=int(raw.get("max_tokens", 512)),
        price_in_per_mtok=float(raw.get("price_in_per_mtok", 0.0)),
        price_out_per_mtok=float(raw.get("price_out_per_mtok", 0.0)),
        supports_logprobs=bool(raw.get("supports_logprobs", False)),
    )


@lru_cache(maxsize=1)
def get_config(registry_path: str | None = None) -> AppConfig:
    path = Path(registry_path) if registry_path else ROOT_DIR / "model_registry.yaml"
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    models = {role: _resolve_model(role, cfg) for role, cfg in raw["models"].items()}
    tiers = {name: TierConfig(**tcfg) for name, tcfg in raw["tiers"].items()}
    db_path = os.getenv("DB_PATH", "./neuroroute.db")

    return AppConfig(
        models=models,
        embeddings=raw["embeddings"],
        nli=raw["nli"],
        cache=raw["cache"],
        retrieval=raw["retrieval"],
        tiers=tiers,
        escalation=raw["escalation"],
        sandbox=raw["sandbox"],
        runtime=raw["runtime"],
        db_path=db_path,
    )
