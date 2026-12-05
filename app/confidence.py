from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np

from app.schemas import ConfidenceReport

CALIBRATOR_PATH = Path(__file__).resolve().parent.parent / "data" / "models" / "confidence_calibrator.pkl"
_CACHED_CALIBRATOR: dict[str, Any] | None = None


def load_calibrator() -> dict[str, Any] | None:
    global _CACHED_CALIBRATOR
    if _CACHED_CALIBRATOR is not None:
        return _CACHED_CALIBRATOR
    if CALIBRATOR_PATH.exists():
        with CALIBRATOR_PATH.open("rb") as f:
            _CACHED_CALIBRATOR = pickle.load(f)
        return _CACHED_CALIBRATOR
    return None


def build_feature_vector(
    hard_check: int | None,
    consistency: float | None,
    verifier_score: float | None,
    grounding: float | None,
    logprob_mean: float | None,
    p_correct_prior: float,
) -> np.ndarray:
    vals = [hard_check, consistency, verifier_score, grounding, logprob_mean]
    imputed = [0.5 if v is None else float(v) for v in vals]
    missing = [1.0 if v is None else 0.0 for v in vals]
    return np.array(imputed + missing + [float(p_correct_prior)], dtype=np.float64).reshape(1, -1)


def fuse_confidence(
    *,
    hard_check: int | None = None,
    consistency: float | None = None,
    verifier_score: float | None = None,
    grounding: float | None = None,
    logprob_mean: float | None = None,
    p_correct_prior: float = 0.5,
    use_calibrator: bool = True,
) -> ConfidenceReport:
    calibrated = False
    cal = load_calibrator() if use_calibrator else None

    if cal is not None:
        x = build_feature_vector(hard_check, consistency, verifier_score, grounding, logprob_mean, p_correct_prior)
        prob = float(cal["logreg"].predict_proba(x)[0, 1])
        c = float(cal["isotonic"].predict([prob])[0])
        calibrated = True
    else:
        signals = [
            s
            for s in (consistency, verifier_score, grounding, p_correct_prior)
            if s is not None
        ]
        c = sum(signals) / len(signals) if signals else 0.5

    # Hard check overrides (ARCHITECTURE.md section 8)
    if hard_check == 0:
        c = 0.0
    elif hard_check == 1:
        c = max(c, 0.90)

    c = max(0.0, min(1.0, round(c, 4)))
    return ConfidenceReport(
        hard_check=hard_check,
        consistency=consistency,
        verifier_score=verifier_score,
        grounding=grounding,
        logprob_mean=logprob_mean,
        p_correct_prior=p_correct_prior,
        confidence=c,
        calibrated=calibrated,
    )
