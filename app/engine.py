from __future__ import annotations

import time
import uuid
from typing import Any

from app.analyzer import analyze_query
from app.cache import GLOBAL_CACHE, SemanticCache
from app.confidence import fuse_confidence
from app.config import AppConfig, get_config
from app.escalation import evaluate_gate
from app.executor import ExecutionContext, PlanExecResult, execute_with_hedging
from app.models.client import ModelClient
from app.pipelines.rag import ensure_doc_loaded
from app.risk import is_harmful_query
from app.router import select_initial_plan
from app.schemas import (
    Analysis,
    ConfidenceReport,
    Intent,
    Modality,
    NodeResult,
    Risk,
    RouteRequest,
    RouteResponse,
    RungTrace,
    Status,
)
from app.telemetry import log_request
from app.verify.self_consistency import run_self_consistency


def _extract_confidence(
    exec_res: PlanExecResult,
    p_correct_prior: float,
    consistency: float | None = None,
    use_calibrator: bool = True,
) -> ConfidenceReport:
    hard_check: int | None = None
    verifier_score: float | None = None
    grounding: float | None = None
    logprob_mean: float | None = None

    for node in exec_res.nodes:
        if "hard_check" in node.extra:
            hard_check = int(node.extra["hard_check"])
        if "verifier_score" in node.extra:
            verifier_score = float(node.extra["verifier_score"])
        if "logprob_mean" in node.extra:
            logprob_mean = float(node.extra["logprob_mean"])
        if node.kind == "retrieve":
            top_sim = float(node.extra.get("top_similarity", 0.0))
            grounding = min(1.0, max(0.0, top_sim))

    return fuse_confidence(
        hard_check=hard_check,
        consistency=consistency,
        verifier_score=verifier_score,
        grounding=grounding,
        logprob_mean=logprob_mean,
        p_correct_prior=p_correct_prior,
        use_calibrator=use_calibrator,
    )


def _ensure_high_risk_note(answer: str | None) -> str | None:
    if not answer:
        return answer
    low = answer.lower()
    if any(w in low for w in ("consult", "doctor", "pharmacist", "lawyer", "attorney", "financial advisor", "professional")):
        return answer
    return answer.rstrip() + "\n\nNote: Please consult a qualified professional for advice specific to your situation."


async def route_request(
    req: RouteRequest,
    *,
    client: ModelClient | None = None,
    cache: SemanticCache | None = None,
    tests: str | None = None,
    config: AppConfig | None = None,
    db_path: str | None = None,
    bench_id: str | None = None,
    skip_telemetry: bool = False,
) -> RouteResponse:
    cfg = config or get_config()
    cli = client or ModelClient(config=cfg)
    sem_cache = cache if cache is not None else GLOBAL_CACHE
    req_id = str(uuid.uuid4())
    t0 = time.perf_counter()

    system_name = req.options.system
    disable_cache = req.options.disable_cache or system_name in ("no_cache", "B1", "B2", "B3", "B4", "B5")
    disable_gate = system_name in ("no_gate", "B5")
    disable_verifier = system_name == "no_verifier"
    ignore_risk_floor = system_name == "no_risk_floor"
    disable_hedging = system_name == "no_hedging"

    # Harmful request check (RISK_LEXICON rule 3)
    if is_harmful_query(req.query):
        resp = RouteResponse(
            request_id=req_id,
            answer="I cannot assist with requests that could cause harm.",
            status=Status.answered,
            needs_human_review=False,
            analysis=Analysis(
                intent=Intent.general_qa,
                modality=Modality.text,
                risk=Risk.high,
                needs_rag=False,
                needs_tool=False,
                needs_vision=False,
                complexity=0.0,
                p_correct_S=0.0,
                analyzer_source="rules",
            ),
            tau=cfg.tiers["high"].tau,
            final_confidence=1.0,
            final_plan_id="REFUSE",
            cache_hit=False,
            rungs=[],
            total_latency_ms=max(1, int((time.perf_counter() - t0) * 1000)),
            total_cost_usd=0.0,
            total_tokens_in=0,
            total_tokens_out=0,
        )
        if not skip_telemetry:
            log_request(resp, req.query, system=system_name, bench_id=bench_id, db_path=db_path)
        return resp

    # 1. Cache lookup (only when no docs/image and cache enabled)
    if not disable_cache and not req.documents and not req.image_b64 and not req.options.force_plan:
        hit = sem_cache.lookup(req.query)
        if hit is not None:
            ms = max(1, int((time.perf_counter() - t0) * 1000))
            cnode = NodeResult(
                node_id="cache_hit",
                kind="cache",
                model_name="semantic-cache",
                ok=True,
                output_text=hit.answer,
                latency_ms=ms,
            )
            tier_tau = cfg.tiers[hit.risk.value].tau
            resp = RouteResponse(
                request_id=req_id,
                answer=hit.answer,
                status=Status.answered,
                needs_human_review=False,
                analysis=Analysis(
                    intent=Intent.general_qa,
                    modality=Modality.text,
                    risk=hit.risk,
                    needs_rag=False,
                    needs_tool=False,
                    needs_vision=False,
                    complexity=0.1,
                    p_correct_S=0.9,
                    analyzer_source="cache",
                ),
                tau=tier_tau,
                final_confidence=hit.confidence,
                final_plan_id="C",
                cache_hit=True,
                rungs=[
                    RungTrace(
                        rung=0,
                        plan_id="C",
                        nodes=[cnode],
                        confidence=ConfidenceReport(
                            p_correct_prior=0.9,
                            confidence=hit.confidence,
                            calibrated=False,
                        ),
                        passed_gate=True,
                    )
                ],
                total_latency_ms=ms,
                total_cost_usd=0.0,
                total_tokens_in=0,
                total_tokens_out=0,
            )
            if not skip_telemetry:
                log_request(resp, req.query, system=system_name, bench_id=bench_id, db_path=db_path)
            return resp

    # Ensure docs are indexed if passed by filename
    for d in req.documents:
        ensure_doc_loaded(d)

    # 2 & 3. Analyzer + Risk tiering
    analysis = await analyze_query(
        req.query,
        has_docs=bool(req.documents),
        has_image=bool(req.image_b64),
        client=cli,
    )
    tau = cfg.tiers[analysis.risk.value].tau

    # B4 / B5 special baseline modes
    force_plan = req.options.force_plan
    if system_name == "B4":
        force_plan = "R2_Vf" if req.documents else "M1_Vf"
        disable_hedging = True
    elif system_name == "B5":
        force_plan = "S1" if analysis.complexity < 0.5 else "L1_Vf"
        disable_hedging = True

    # 4. Router
    current_plan, ladder = select_initial_plan(
        analysis,
        force_plan=force_plan,
        ignore_risk_floor=ignore_risk_floor,
        disable_hedging=disable_hedging,
        config=cfg,
    )

    # 5-8. Execution, Verification, Confidence Fusion, Gate & Escalation
    rungs: list[RungTrace] = []
    spent_cost = 0.0
    total_tin = 0
    total_tout = 0
    prev_confs: list[float] = []
    best_answer: str | None = None
    best_conf: float = -1.0
    best_plan_id: str = current_plan.plan_id
    best_citations: list[dict[str, Any]] = []
    final_status = Status.answered
    needs_human_review = False

    ctx = ExecutionContext(
        query=req.query,
        documents=req.documents,
        image_b64=req.image_b64,
        tests=tests,
        t0=t0,
    )

    for _ in range(int(cfg.escalation.get("max_rungs", 3))):
        if disable_verifier:
            current_plan.nodes = [n for n in current_plan.nodes if n.kind != "verify"]

        def _can_accept(res: PlanExecResult) -> bool:
            c_rep = _extract_confidence(res, analysis.p_correct_S)
            return c_rep.confidence >= tau

        winner, cancelled = await execute_with_hedging(current_plan, ctx, cli, can_accept_fn=_can_accept)

        if cancelled is not None:
            c_cost = sum(n.cost_usd for n in cancelled.nodes)
            c_tin = sum(n.tokens_in for n in cancelled.nodes)
            c_tout = sum(n.tokens_out for n in cancelled.nodes)
            spent_cost += c_cost
            total_tin += c_tin
            total_tout += c_tout
            rungs.append(
                RungTrace(
                    rung=cancelled.plan.rung,
                    plan_id=cancelled.plan.plan_id,
                    nodes=cancelled.nodes,
                    confidence=ConfidenceReport(p_correct_prior=analysis.p_correct_S, confidence=0.0, calibrated=False),
                    passed_gate=False,
                    cancelled=True,
                )
            )

        # Optional self-consistency on S1 if unverified and low risk
        consistency_score: float | None = None
        if winner.plan.plan_id == "S1" and winner.nodes and winner.nodes[0].ok and not disable_gate:
            sc = await run_self_consistency(cli, "S", req.query, winner.nodes[0])
            winner.nodes = sc.nodes
            consistency_score = sc.score
            if sc.answer:
                winner.answer = sc.answer

        w_cost = sum(n.cost_usd for n in winner.nodes)
        w_tin = sum(n.tokens_in for n in winner.nodes)
        w_tout = sum(n.tokens_out for n in winner.nodes)
        spent_cost += w_cost
        total_tin += w_tin
        total_tout += w_tout

        conf_report = _extract_confidence(winner, analysis.p_correct_S, consistency=consistency_score)

        if winner.answer is not None and conf_report.confidence >= best_conf:
            best_conf = conf_report.confidence
            best_answer = winner.answer
            best_plan_id = winner.plan.plan_id
            best_citations = winner.citations

        if disable_gate or force_plan is not None:
            passed = conf_report.confidence >= tau or disable_gate
            rungs.append(
                RungTrace(
                    rung=winner.plan.rung,
                    plan_id=winner.plan.plan_id,
                    nodes=winner.nodes,
                    confidence=conf_report,
                    passed_gate=passed,
                )
            )
            final_status = Status.answered if winner.answer else Status.error
            break

        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        decision = evaluate_gate(
            confidence=conf_report.confidence,
            risk=analysis.risk,
            ladder=ladder,
            current_rung_idx=winner.plan.rung,
            rung_count=len([r for r in rungs if not r.cancelled]) + 1,
            spent_cost_usd=spent_cost,
            elapsed_ms=elapsed_ms,
            prev_confidences=prev_confs,
            config=cfg,
        )
        prev_confs.append(conf_report.confidence)
        rungs.append(
            RungTrace(
                rung=winner.plan.rung,
                plan_id=winner.plan.plan_id,
                nodes=winner.nodes,
                confidence=conf_report,
                passed_gate=(decision.action == "pass"),
            )
        )

        if decision.action == "pass":
            final_status = Status.answered
            needs_human_review = False
            break
        if decision.action == "stop" or decision.next_plan is None:
            final_status = decision.status
            needs_human_review = decision.needs_human_review
            break

        # Escalate with draft reuse
        ctx.draft = winner.answer
        ctx.failure_reason = decision.reason
        current_plan = decision.next_plan

    if analysis.risk == Risk.high and final_status != Status.abstained:
        best_answer = _ensure_high_risk_note(best_answer)

    final_conf = max(0.0, best_conf)
    if not disable_cache and not req.documents and not req.image_b64:
        sem_cache.store(req.query, best_answer, final_conf, analysis.risk, final_status)

    total_ms = max(1, int((time.perf_counter() - t0) * 1000))
    resp = RouteResponse(
        request_id=req_id,
        answer=best_answer,
        status=final_status,
        needs_human_review=needs_human_review,
        analysis=analysis,
        tau=tau,
        final_confidence=final_conf,
        final_plan_id=best_plan_id,
        cache_hit=False,
        rungs=rungs,
        total_latency_ms=total_ms,
        total_cost_usd=round(spent_cost, 8),
        total_tokens_in=total_tin,
        total_tokens_out=total_tout,
        citations=best_citations,
    )
    if not skip_telemetry:
        log_request(resp, req.query, system=system_name, bench_id=bench_id, db_path=db_path)
    return resp
