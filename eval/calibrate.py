from __future__ import annotations

import argparse
import asyncio
import json
import pickle
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from app.confidence import CALIBRATOR_PATH, build_feature_vector
from app.config import get_config
from app.telemetry import _compute_ece
from eval.run_benchmark import RESULTS_DIR, run_split


def _load_rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


async def calibrate_and_tune(mock: bool = False) -> None:
    np.random.seed(42)
    train_path = await run_split("neuroroute", "train", mock=mock)
    train_rows = _load_rows(train_path)

    X_list: list[np.ndarray] = []
    y_list: list[int] = []
    for row in train_rows:
        resp = row["response"]
        y = 1 if row["correct"] else 0
        for rung in resp.get("rungs", []):
            if rung.get("cancelled"):
                continue
            conf = rung["confidence"]
            vec = build_feature_vector(
                conf.get("hard_check"),
                conf.get("consistency"),
                conf.get("verifier_score"),
                conf.get("grounding"),
                conf.get("logprob_mean"),
                conf.get("p_correct_prior", 0.5),
            )
            X_list.append(vec[0])
            y_list.append(y)

    X = np.array(X_list, dtype=np.float64)
    y = np.array(y_list, dtype=np.int32)

    if len(np.unique(y)) >= 2 and len(y) >= 10:
        split_idx = max(5, int(len(y) * 0.7))
        logreg = LogisticRegression(random_state=42, max_iter=500)
        logreg.fit(X[:split_idx], y[:split_idx])
        probs_cal = logreg.predict_proba(X[split_idx:])[:, 1] if split_idx < len(y) else logreg.predict_proba(X)[:, 1]
        y_cal = y[split_idx:] if split_idx < len(y) else y
        iso = IsotonicRegression(out_of_bounds="clip")
        iso.fit(probs_cal, y_cal)

        CALIBRATOR_PATH.parent.mkdir(parents=True, exist_ok=True)
        with CALIBRATOR_PATH.open("wb") as f:
            pickle.dump({"logreg": logreg, "isotonic": iso}, f)
        print(f"Saved calibrator on {len(y)} rung samples to {CALIBRATOR_PATH}")

    # Evaluate on val split and compute ECE + tune tau
    val_path = await run_split("neuroroute", "val", mock=mock)
    val_rows = _load_rows(val_path)

    confs = [float(r["response"]["final_confidence"]) for r in val_rows]
    corrects = [1 if r["correct"] else 0 for r in val_rows]
    ece = _compute_ece(confs, corrects, n_bins=10)

    cfg = get_config()
    tuned_tau = {name: t.tau for name, t in cfg.tiers.items()}
    target_err = {"low": 0.05, "mid": 0.03, "high": 0.01}

    for risk_name, max_err in target_err.items():
        tier_rows = [r for r in val_rows if r.get("risk") == risk_name]
        if not tier_rows:
            continue
        best_tau = tuned_tau[risk_name]
        for cand in [round(0.50 + 0.05 * i, 2) for i in range(10)]:
            accepted = [r for r in tier_rows if r["response"]["final_confidence"] >= cand]
            if accepted:
                err_rate = 1.0 - (sum(1 for r in accepted if r["correct"]) / len(accepted))
                if err_rate <= max_err:
                    best_tau = cand
                    break
        tuned_tau[risk_name] = best_tau

    manifest = {
        "date_utc": datetime.now(timezone.utc).isoformat(),
        "seed": 42,
        "mock": mock,
        "val_ece": ece,
        "tuned_tau": tuned_tau,
        "models": {
            role: {
                "model": m.model or role,
                "provider": m.provider,
                "price_in_per_mtok": m.price_in_per_mtok,
                "price_out_per_mtok": m.price_out_per_mtok,
            }
            for role, m in cfg.models.items()
        },
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = RESULTS_DIR / "run_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Val ECE={ece:.4f}, tuned_tau={tuned_tau} -> {manifest_path.name}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mock", action="store_true")
    args = parser.parse_args()
    asyncio.run(calibrate_and_tune(mock=args.mock))


if __name__ == "__main__":
    main()
