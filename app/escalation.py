from __future__ import annotations

from dataclasses import dataclass

from app.config import AppConfig, get_config
from app.router import build_plan
from app.schemas import Plan, Risk, Status


@dataclass
class GateDecision:
    action: str  # "pass", "escalate", "stop"
    status: Status
    needs_human_review: bool
    next_plan: Plan | None = None
    reason: str = ""


def evaluate_gate(
    *,
    confidence: float,
    risk: Risk,
    ladder: list[str],
    current_rung_idx: int,
    rung_count: int,
    spent_cost_usd: float,
    elapsed_ms: int,
    prev_confidences: list[float],
    config: AppConfig | None = None,
) -> GateDecision:
    cfg = config or get_config()
    tier = cfg.tiers[risk.value]
    max_rungs = int(cfg.escalation.get("max_rungs", 3))
    stall_delta = float(cfg.escalation.get("stall_delta", 0.02))

    if confidence >= tier.tau:
        return GateDecision(
            action="pass",
            status=Status.answered,
            needs_human_review=False,
            reason=f"Confidence {confidence:.2f} >= tau {tier.tau:.2f}",
        )

    # Stalling rule: confidence improves by < 0.02 across two consecutive rungs
    if len(prev_confidences) >= 2:
        delta1 = prev_confidences[-1] - prev_confidences[-2]
        delta2 = confidence - prev_confidences[-1]
        if delta1 < stall_delta and delta2 < stall_delta:
            return _stop_decision(risk, "Confidence gains stalled across two consecutive rungs")

    if rung_count >= max_rungs:
        return _stop_decision(risk, f"Reached max rungs ({max_rungs})")

    next_idx = current_rung_idx + 1
    if next_idx >= len(ladder):
        return _stop_decision(risk, "Reached end of escalation ladder")

    next_plan = build_plan(ladder[next_idx], rung=next_idx, config=cfg)

    if spent_cost_usd + next_plan.est_cost_usd > tier.cost_cap_usd:
        return _stop_decision(risk, f"Next rung would exceed cost cap (${tier.cost_cap_usd:.4f})")

    lat_cap = tier.hard_latency_cap_ms
    if elapsed_ms + next_plan.est_latency_ms > lat_cap and rung_count >= 1:
        # Allow at least initial rung; block further escalation if hard latency cap exceeded
        return _stop_decision(risk, f"Projected latency would exceed cap ({lat_cap} ms)")

    return GateDecision(
        action="escalate",
        status=Status.low_confidence,
        needs_human_review=False,
        next_plan=next_plan,
        reason=f"Confidence {confidence:.2f} < tau {tier.tau:.2f}",
    )


def _stop_decision(risk: Risk, reason: str) -> GateDecision:
    if risk == Risk.high:
        return GateDecision(
            action="stop",
            status=Status.abstained,
            needs_human_review=True,
            reason=reason,
        )
    return GateDecision(
        action="stop",
        status=Status.low_confidence,
        needs_human_review=False,
        reason=reason,
    )
