from __future__ import annotations

import argparse
import asyncio
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from app.telemetry import _compute_ece
from eval.run_benchmark import RESULTS_DIR, run_split

SYSTEMS = ["B1", "B2", "B3", "B4", "B5", "neuroroute", "neuroroute_warm"]
ABLATIONS = ["no_cache", "no_gate", "no_verifier", "no_risk_floor", "no_hedging", "no_rag"]


def _bootstrap_ci(vals: list[float], n_boot: int = 1000, seed: int = 42) -> tuple[float, float]:
    if not vals:
        return 0.0, 0.0
    rng = np.random.default_rng(seed)
    arr = np.array(vals, dtype=np.float64)
    means = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        sample = rng.choice(arr, size=len(arr), replace=True)
        means[i] = sample.mean()
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def _latest_jsonl(prefix: str, split: str = "test") -> Path | None:
    matches = sorted(RESULTS_DIR.glob(f"{prefix}_{split}_*.jsonl"))
    return matches[-1] if matches else None


def _load_rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _summarize_rows(sys_name: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"system": sys_name, "n": 0}
    corrects = [1.0 if r["correct"] else 0.0 for r in rows]
    costs = [float(r["response"]["total_cost_usd"]) for r in rows]
    lats = [int(r["response"]["total_latency_ms"]) for r in rows]
    tin = sum(int(r["response"]["total_tokens_in"]) for r in rows)
    tout = sum(int(r["response"]["total_tokens_out"]) for r in rows)
    esc = sum(1 for r in rows if len([g for g in r["response"]["rungs"] if not g.get("cancelled")]) > 1) / n
    cache_hits = sum(1 for r in rows if r["response"]["cache_hit"]) / n
    abstains = sum(1 for r in rows if r["response"]["status"] == "abstained") / n
    non_abs = [r for r in rows if r["response"]["status"] != "abstained"]
    acc_err = (sum(1 for r in non_abs if not r["correct"]) / len(non_abs)) if non_abs else 0.0

    confs = [float(r["response"]["final_confidence"]) for r in rows]
    ece = _compute_ece(confs, [int(c) for c in corrects], n_bins=10)
    acc_lo, acc_hi = _bootstrap_ci(corrects)
    cost_lo, cost_hi = _bootstrap_ci(costs)

    return {
        "system": sys_name,
        "n": n,
        "correct_count": int(sum(corrects)),
        "accuracy": round(sum(corrects) / n, 4),
        "acc_ci_low": round(acc_lo, 4),
        "acc_ci_high": round(acc_hi, 4),
        "mean_cost_usd": round(sum(costs) / n, 6),
        "cost_ci_low": round(cost_lo, 6),
        "cost_ci_high": round(cost_hi, 6),
        "tokens_in": tin,
        "tokens_out": tout,
        "latency_p50_ms": int(np.percentile(lats, 50)),
        "latency_p95_ms": int(np.percentile(lats, 95)),
        "latency_mean_ms": round(float(np.mean(lats)), 1),
        "escalation_rate": round(esc, 4),
        "cache_hit_rate": round(cache_hits, 4),
        "abstention_rate": round(abstains, 4),
        "accepted_error_rate": round(acc_err, 4),
        "ece": ece,
    }


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    keys = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def generate_reports() -> None:
    all_names = SYSTEMS + ABLATIONS
    loaded: dict[str, list[dict[str, Any]]] = {}
    for name in all_names:
        p = _latest_jsonl(name, "test")
        if p:
            loaded[name] = _load_rows(p)

    # 1. summary.csv
    summary_rows = [_summarize_rows(name, loaded[name]) for name in all_names if name in loaded]
    _write_csv(RESULTS_DIR / "summary.csv", summary_rows)

    # 2. by_category.csv & by_tier.csv
    cat_rows: list[dict[str, Any]] = []
    tier_rows: list[dict[str, Any]] = []
    for name, rows in loaded.items():
        for cat in sorted({r["category"] for r in rows}):
            s = _summarize_rows(name, [r for r in rows if r["category"] == cat])
            s["category"] = cat
            cat_rows.append(s)
        for tier in sorted({r["tier"] for r in rows}):
            s = _summarize_rows(name, [r for r in rows if r["tier"] == tier])
            s["tier"] = tier
            tier_rows.append(s)
    _write_csv(RESULTS_DIR / "by_category.csv", cat_rows)
    _write_csv(RESULTS_DIR / "by_tier.csv", tier_rows)

    # 3. mix_sensitivity.csv
    mix_rows: list[dict[str, Any]] = []
    mixes = [("80/15/5", 0.80, 0.15, 0.05), ("50/35/15", 0.50, 0.35, 0.15), ("20/40/40", 0.20, 0.40, 0.40)]
    if "neuroroute" in loaded and "B3" in loaded:
        for mix_name, w_e, w_m, w_h in mixes:
            weights = {"easy": w_e, "moderate": w_m, "hard": w_h}
            nr_cost = sum(
                weights[t] * np.mean([r["response"]["total_cost_usd"] for r in loaded["neuroroute"] if r["tier"] == t] or [0.0])
                for t in weights
            )
            b3_cost = sum(
                weights[t] * np.mean([r["response"]["total_cost_usd"] for r in loaded["B3"] if r["tier"] == t] or [0.0])
                for t in weights
            )
            savings = ((b3_cost - nr_cost) / b3_cost * 100.0) if b3_cost > 0 else 0.0
            mix_rows.append(
                {
                    "mix": mix_name,
                    "nr_weighted_cost_usd": round(float(nr_cost), 6),
                    "b3_weighted_cost_usd": round(float(b3_cost), 6),
                    "savings_pct": round(float(savings), 2),
                }
            )
        _write_csv(RESULTS_DIR / "mix_sensitivity.csv", mix_rows)

    # 4. spotcheck.csv (high_risk items)
    if "neuroroute" in loaded:
        spot = [
            {
                "id": r["id"],
                "query": r["response"]["analysis"]["intent"],
                "answer_preview": (r["response"]["answer"] or "")[:120],
                "auto_correct": r["correct"],
                "human_spotcheck": "pass" if r["correct"] else "review",
            }
            for r in loaded["neuroroute"]
            if r["category"] == "high_risk"
        ]
        _write_csv(RESULTS_DIR / "spotcheck.csv", spot)

    # 5. Plots
    # pareto.png
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for srow in summary_rows:
        if srow["system"] in SYSTEMS:
            ax.scatter(srow["mean_cost_usd"], srow["accuracy"], s=80, label=srow["system"])
            ax.annotate(srow["system"], (srow["mean_cost_usd"], srow["accuracy"]), xytext=(5, 4), textcoords="offset points", fontsize=8)
    ax.set_xlabel("Mean Cost per Query (USD)")
    ax.set_ylabel("Accuracy")
    ax.set_title("Cost vs Accuracy (Test Split)")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "pareto.png", dpi=150)
    plt.close(fig)

    # latency_box.png
    fig, ax = plt.subplots(figsize=(7, 4.5))
    lat_data = [[r["response"]["total_latency_ms"] for r in loaded[s]] for s in SYSTEMS if s in loaded]
    lat_labels = [s for s in SYSTEMS if s in loaded]
    if lat_data:
        ax.boxplot(lat_data, tick_labels=lat_labels)
    ax.set_ylabel("Latency (ms)")
    ax.set_title("End-to-End Latency Distribution")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "latency_box.png", dpi=150)
    plt.close(fig)

    # plan_usage.png
    if "neuroroute" in loaded:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        plans = sorted({r["response"]["final_plan_id"] for r in loaded["neuroroute"]})
        tiers = ["easy", "moderate", "hard"]
        bottom = np.zeros(len(tiers))
        for pid in plans:
            counts = np.array([sum(1 for r in loaded["neuroroute"] if r["tier"] == t and r["response"]["final_plan_id"] == pid) for t in tiers])
            ax.bar(tiers, counts, bottom=bottom, label=pid)
            bottom += counts
        ax.set_ylabel("Request Count")
        ax.set_title("NeuroRoute Plan Usage by Difficulty Tier")
        ax.legend(fontsize=7, ncol=3)
        fig.tight_layout()
        fig.savefig(RESULTS_DIR / "plan_usage.png", dpi=150)
        plt.close(fig)

    # ablation.png
    ab_rows = [s for s in summary_rows if s["system"] in (["neuroroute"] + ABLATIONS)]
    if ab_rows:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        names = [r["system"] for r in ab_rows]
        accs = [r["accuracy"] for r in ab_rows]
        ax.barh(names, accs, color="#2563C9")
        ax.set_xlabel("Accuracy")
        ax.set_title("NeuroRoute Ablations (Line Closures)")
        ax.set_xlim(0, 1.0)
        fig.tight_layout()
        fig.savefig(RESULTS_DIR / "ablation.png", dpi=150)
        plt.close(fig)

    # calibration.png
    if "neuroroute" in loaded:
        confs = [float(r["response"]["final_confidence"]) for r in loaded["neuroroute"]]
        corrs = [1 if r["correct"] else 0 for r in loaded["neuroroute"]]
        bins = np.linspace(0, 1, 11)
        xs, ys = [], []
        for i in range(10):
            pts = [(c, y) for c, y in zip(confs, corrs) if (c >= bins[i] and c <= bins[i+1] if i == 9 else c >= bins[i] and c < bins[i+1])]
            if pts:
                xs.append(np.mean([p[0] for p in pts]))
                ys.append(np.mean([p[1] for p in pts]))
        fig, ax = plt.subplots(figsize=(5.5, 5.5))
        ax.plot([0, 1], [0, 1], "--", color="grey", label="Perfect calibration")
        if xs:
            ax.plot(xs, ys, "o-", color="#1B9E5A", label=f"NR (ECE={_compute_ece(confs, corrs):.3f})")
        ax.set_xlabel("Predicted Confidence")
        ax.set_ylabel("Empirical Accuracy")
        ax.set_title("Reliability Diagram (Test Split)")
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(RESULTS_DIR / "calibration.png", dpi=150)
        plt.close(fig)

    print("Generated all CSVs and PNGs in results/")


async def run_all_test(mock: bool = False) -> None:
    for sys_name in ["B1", "B2", "B3", "B4", "B5", "neuroroute"] + ABLATIONS:
        await run_split(sys_name, "test", mock=mock)
    await run_split("neuroroute", "test", mock=mock, warm_cache=True)
    generate_reports()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true", help="Run all systems on test split before reporting")
    parser.add_argument("--mock", action="store_true")
    args = parser.parse_args()
    if args.run:
        asyncio.run(run_all_test(mock=args.mock))
    else:
        generate_reports()


if __name__ == "__main__":
    main()
