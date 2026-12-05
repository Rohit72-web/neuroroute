from __future__ import annotations

from app.config import AppConfig, get_config
from app.schemas import Analysis, Intent, ModelRole, NodeSpec, Plan, Risk

LADDERS: dict[Intent, list[str]] = {
    Intent.general_qa: ["S1", "M1", "L1_Vf"],
    Intent.doc_qa: ["R1", "R2", "R3"],
    Intent.coding: ["T1_S", "T1_M", "T1_L"],
    Intent.math: ["T2_S", "T2_M", "T2_L"],
    Intent.vision: ["V1_VLM", "V1_VLM_M", "V1_VLM_L_Vf"],
}

_EST_COST = {
    "S1": 0.0,
    "M1": 0.0005,
    "M1_Vf": 0.0008,
    "L1_Vf": 0.003,
    "R1": 0.0001,
    "R2": 0.0008,
    "R2_Vf": 0.0012,
    "R3": 0.004,
    "T1_S": 0.0,
    "T1_M": 0.0008,
    "T1_M_Vf": 0.0012,
    "T1_L": 0.0035,
    "T2_S": 0.0,
    "T2_M": 0.0006,
    "T2_M_Vf": 0.0010,
    "T2_L": 0.0030,
    "V1_VLM": 0.0010,
    "V1_VLM_M": 0.0018,
    "V1_VLM_L_Vf": 0.0045,
}

_EST_LATENCY_MS = {
    "S1": 120,
    "M1": 450,
    "M1_Vf": 700,
    "L1_Vf": 1600,
    "R1": 220,
    "R2": 600,
    "R2_Vf": 850,
    "R3": 2000,
    "T1_S": 250,
    "T1_M": 700,
    "T1_M_Vf": 950,
    "T1_L": 1800,
    "T2_S": 200,
    "T2_M": 600,
    "T2_M_Vf": 850,
    "T2_L": 1600,
    "V1_VLM": 800,
    "V1_VLM_M": 1300,
    "V1_VLM_L_Vf": 2400,
}


def get_ladder(intent: Intent, risk: Risk | None = None, ignore_risk_floor: bool = False) -> list[str]:
    base = list(LADDERS[intent])
    if risk == Risk.high and not ignore_risk_floor:
        # High risk: minimum M-level plan + Vf (never S alone)
        if intent == Intent.general_qa:
            return ["M1_Vf", "L1_Vf"]
        if intent == Intent.doc_qa:
            return ["R2_Vf", "R3"]
        if intent == Intent.coding:
            return ["T1_M_Vf", "T1_L"]
        if intent == Intent.math:
            return ["T2_M_Vf", "T2_L"]
        if intent == Intent.vision:
            return ["V1_VLM_M", "V1_VLM_L_Vf"]
    return base


def build_plan(plan_id: str, rung: int, hedge_with: str | None = None, config: AppConfig | None = None) -> Plan:
    cfg = config or get_config()
    t = float(cfg.runtime.get("model_timeout_s", 30.0))

    nodes: list[NodeSpec] = []
    if plan_id == "S1":
        nodes = [NodeSpec(node_id="s1_gen", kind="llm", model_role=ModelRole.S, timeout_s=t)]
    elif plan_id == "M1":
        nodes = [NodeSpec(node_id="m1_gen", kind="llm", model_role=ModelRole.M, timeout_s=t)]
    elif plan_id == "M1_Vf":
        nodes = [
            NodeSpec(node_id="m1_gen", kind="llm", model_role=ModelRole.M, timeout_s=t),
            NodeSpec(node_id="vf_check", kind="verify", model_role=ModelRole.V, depends_on=["m1_gen"], timeout_s=t),
        ]
    elif plan_id == "L1_Vf":
        nodes = [
            NodeSpec(node_id="l1_gen", kind="llm", model_role=ModelRole.L, timeout_s=t),
            NodeSpec(node_id="vf_check", kind="verify", model_role=ModelRole.V, depends_on=["l1_gen"], timeout_s=t),
        ]
    elif plan_id in ("R1", "R2", "R2_Vf", "R3"):
        role = ModelRole.S if plan_id == "R1" else (ModelRole.L if plan_id == "R3" else ModelRole.M)
        nodes = [
            NodeSpec(node_id="retrieve", kind="retrieve", model_role=None, timeout_s=5.0),
            NodeSpec(node_id="rag_gen", kind="llm", model_role=role, depends_on=["retrieve"], timeout_s=t),
        ]
        if plan_id in ("R2_Vf", "R3"):
            nodes.append(
                NodeSpec(node_id="vf_check", kind="verify", model_role=ModelRole.V, depends_on=["rag_gen"], timeout_s=t)
            )
    elif plan_id.startswith("T1_"):
        role_str = plan_id.split("_")[1]
        role = ModelRole(role_str)
        nodes = [
            NodeSpec(node_id="code_gen", kind="llm", model_role=role, timeout_s=t),
            NodeSpec(node_id="sandbox", kind="sandbox", model_role=None, depends_on=["code_gen"], timeout_s=10.0),
        ]
        if plan_id.endswith("_Vf"):
            nodes.append(
                NodeSpec(node_id="vf_check", kind="verify", model_role=ModelRole.V, depends_on=["sandbox"], timeout_s=t)
            )
    elif plan_id.startswith("T2_"):
        role_str = plan_id.split("_")[1]
        role = ModelRole(role_str)
        nodes = [
            NodeSpec(node_id="math_gen", kind="llm", model_role=role, timeout_s=t),
            NodeSpec(node_id="calc", kind="calc", model_role=None, depends_on=["math_gen"], timeout_s=10.0),
        ]
        if plan_id.endswith("_Vf"):
            nodes.append(
                NodeSpec(node_id="vf_check", kind="verify", model_role=ModelRole.V, depends_on=["calc"], timeout_s=t)
            )
    elif plan_id == "V1_VLM":
        nodes = [NodeSpec(node_id="vlm_gen", kind="vlm", model_role=ModelRole.VLM, timeout_s=t)]
    elif plan_id == "V1_VLM_M":
        nodes = [
            NodeSpec(node_id="vlm_gen", kind="vlm", model_role=ModelRole.VLM, timeout_s=t),
            NodeSpec(node_id="m_reason", kind="llm", model_role=ModelRole.M, depends_on=["vlm_gen"], timeout_s=t),
        ]
    elif plan_id == "V1_VLM_L_Vf":
        nodes = [
            NodeSpec(node_id="vlm_gen", kind="vlm", model_role=ModelRole.VLM, timeout_s=t),
            NodeSpec(node_id="l_reason", kind="llm", model_role=ModelRole.L, depends_on=["vlm_gen"], timeout_s=t),
            NodeSpec(node_id="vf_check", kind="verify", model_role=ModelRole.V, depends_on=["l_reason"], timeout_s=t),
        ]
    else:
        nodes = [NodeSpec(node_id="fallback_gen", kind="llm", model_role=ModelRole.M, timeout_s=t)]

    return Plan(
        plan_id=plan_id,
        rung=rung,
        nodes=nodes,
        hedge_with=hedge_with,
        est_cost_usd=_EST_COST.get(plan_id, 0.001),
        est_latency_ms=_EST_LATENCY_MS.get(plan_id, 500),
    )


def select_initial_plan(
    analysis: Analysis,
    *,
    force_plan: str | None = None,
    ignore_risk_floor: bool = False,
    disable_hedging: bool = False,
    config: AppConfig | None = None,
) -> tuple[Plan, list[str]]:
    if force_plan:
        return build_plan(force_plan, rung=0, config=config), [force_plan]

    ladder = get_ladder(analysis.intent, risk=analysis.risk, ignore_risk_floor=ignore_risk_floor)
    start_idx = 0
    if analysis.risk == Risk.low and analysis.p_correct_S < 0.45 and len(ladder) > 1:
        start_idx = 1

    hedge_with: str | None = None
    if analysis.risk == Risk.mid and not disable_hedging and start_idx + 1 < len(ladder):
        hedge_with = ladder[start_idx + 1]

    plan = build_plan(ladder[start_idx], rung=start_idx, hedge_with=hedge_with, config=config)
    return plan, ladder
