from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from app.config import get_config
from app.pipelines.rag import _embed_texts_local
from app.schemas import Risk, Status


@dataclass
class CacheEntry:
    query: str
    embedding: np.ndarray
    answer: str
    confidence: float
    risk: Risk


@dataclass
class SemanticCache:
    entries: list[CacheEntry] = field(default_factory=list)

    def clear(self) -> None:
        self.entries.clear()

    def lookup(self, query: str, threshold: float | None = None) -> CacheEntry | None:
        if not self.entries:
            return None
        thresh = float(threshold if threshold is not None else get_config().cache.get("threshold", 0.92))
        q_emb = _embed_texts_local([query])[0]
        best_entry: CacheEntry | None = None
        best_sim = -1.0
        for entry in self.entries:
            sim = float(np.dot(entry.embedding, q_emb))
            if sim >= thresh and sim > best_sim:
                best_sim = sim
                best_entry = entry
        return best_entry

    def store(self, query: str, answer: str | None, confidence: float, risk: Risk, status: Status) -> bool:
        cfg = get_config().cache
        min_conf = float(cfg.get("min_confidence_to_store", 0.85))
        allowed = set(cfg.get("allowed_risks", ["low", "mid"]))
        if not answer or status == Status.abstained or risk.value not in allowed:
            return False
        if confidence < min_conf:
            return False
        q_emb = _embed_texts_local([query])[0]
        self.entries.append(
            CacheEntry(query=query, embedding=q_emb, answer=answer, confidence=confidence, risk=risk)
        )
        return True


GLOBAL_CACHE = SemanticCache()
