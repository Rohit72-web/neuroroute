from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from app.models.client import ModelClient
from app.pipelines.code import run_code_gen, run_code_sandbox_node
from app.pipelines.direct import run_direct_node
from app.pipelines.math import run_math_calc_node, run_math_gen
from app.pipelines.rag import retrieve_passages, run_rag_answer
from app.pipelines.vision import run_vlm_node
from app.router import build_plan
from app.schemas import NodeResult, NodeSpec, Plan


@dataclass
class ExecutionContext:
    query: str
    documents: list[str] = field(default_factory=list)
    image_b64: str | None = None
    tests: str | None = None
    draft: str | None = None
    failure_reason: str | None = None
    t0: float = field(default_factory=time.perf_counter)


@dataclass
class PlanExecResult:
    plan: Plan
    nodes: list[NodeResult]
    answer: str | None
    citations: list[dict[str, Any]]
    evidence: str
    cancelled: bool = False


async def _run_verifier_node(
    client: ModelClient,
    query: str,
    answer: str | None,
    evidence: str,
    node: NodeSpec,
) -> NodeResult:
    if not answer:
        return NodeResult(
            node_id=node.node_id,
            kind="verify",
            model_name="V",
            ok=False,
            output_text=None,
            latency_ms=1,
            error="No answer to verify",
            extra={"verifier_score": 0.0},
        )
    prompt = (
        f"Question: {query}\n"
        f"Evidence (may be empty): {evidence}\n"
        f"Answer to check: {answer}\n"
        'Return JSON: {"correct": true or false, "supported_by_evidence": true or false or null, "score": number 0 to 1, "issue": "short text"}'
    )
    res = await client.generate(
        node.model_role.value if node.model_role else "V",
        [
            {"role": "system", "content": "You are a strict independent reviewer. Output only one JSON object."},
            {"role": "user", "content": prompt},
        ],
        node_id=node.node_id,
        kind="verify",
        temperature=0.0,
        timeout_s=node.timeout_s,
    )
    if res.ok and res.output_text:
        try:
            raw = res.output_text.strip()
            s_idx = raw.find("{")
            e_idx = raw.rfind("}")
            parsed = json.loads(raw[s_idx : e_idx + 1])
            res.extra["verifier_score"] = max(0.0, min(1.0, float(parsed.get("score", 0.5))))
            res.extra["verifier_correct"] = bool(parsed.get("correct", True))
            res.extra["verifier_issue"] = str(parsed.get("issue", ""))
        except Exception:
            res.extra["verifier_score"] = 0.5
    else:
        res.extra["verifier_score"] = 0.5
    return res


async def execute_single_plan(
    plan: Plan,
    ctx: ExecutionContext,
    client: ModelClient,
    *,
    collected_nodes: list[NodeResult] | None = None,
) -> PlanExecResult:
    results: dict[str, NodeResult] = {}
    ordered_results: list[NodeResult] = collected_nodes if collected_nodes is not None else []
    passages: list[dict[str, Any]] = []
    citations: list[dict[str, Any]] = []
    answer: str | None = None
    evidence: str = ""

    pending = list(plan.nodes)
    while pending:
        ready = [n for n in pending if all(dep in results for dep in n.depends_on)]
        if not ready:
            break
        for n in ready:
            pending.remove(n)

        async def _run_node(spec: NodeSpec) -> NodeResult:
            start_ms = int((time.perf_counter() - ctx.t0) * 1000)
            role = spec.model_role.value if spec.model_role else "M"
            if spec.kind == "retrieve":
                found, rnode = await asyncio.to_thread(retrieve_passages, ctx.documents, ctx.query)
                passages.extend(found)
                res = rnode
            elif spec.kind == "llm":
                if spec.node_id == "rag_gen":
                    res = await run_rag_answer(client, role, ctx.query, passages, node_id=spec.node_id, timeout_s=spec.timeout_s)
                elif spec.node_id == "code_gen":
                    res = await run_code_gen(client, role, ctx.query, node_id=spec.node_id, timeout_s=spec.timeout_s, draft=ctx.draft, failure_reason=ctx.failure_reason)
                elif spec.node_id == "math_gen":
                    res = await run_math_gen(client, role, ctx.query, node_id=spec.node_id, timeout_s=spec.timeout_s)
                elif spec.node_id in ("m_reason", "l_reason") and "vlm_gen" in results:
                    vlm_out = results["vlm_gen"].output_text or ""
                    q = f"{ctx.query}\nImage description:\n{vlm_out}"
                    res = await run_direct_node(client, role, q, node_id=spec.node_id, timeout_s=spec.timeout_s)
                else:
                    res = await run_direct_node(client, role, ctx.query, node_id=spec.node_id, timeout_s=spec.timeout_s, draft=ctx.draft, failure_reason=ctx.failure_reason)
            elif spec.kind == "sandbox":
                code_text = results.get("code_gen", NodeResult(node_id="code_gen", kind="llm", ok=False, latency_ms=0)).output_text
                res = await run_code_sandbox_node(code_text, tests=ctx.tests, node_id=spec.node_id, timeout_s=spec.timeout_s)
            elif spec.kind == "calc":
                math_text = results.get("math_gen", NodeResult(node_id="math_gen", kind="llm", ok=False, latency_ms=0)).output_text
                res = await asyncio.to_thread(run_math_calc_node, math_text, node_id=spec.node_id, timeout_s=spec.timeout_s)
            elif spec.kind == "vlm":
                res = await run_vlm_node(client, ctx.query, ctx.image_b64, node_id=spec.node_id, timeout_s=spec.timeout_s)
            elif spec.kind == "verify":
                ev = "\n".join(p["text"] for p in passages) if passages else ""
                res = await _run_verifier_node(client, ctx.query, answer, ev, spec)
            else:
                res = NodeResult(node_id=spec.node_id, kind=spec.kind, ok=False, latency_ms=1, error=f"Unknown node kind {spec.kind}")

            end_ms = int((time.perf_counter() - ctx.t0) * 1000)
            res.extra["start_ms"] = start_ms
            res.extra["end_ms"] = max(start_ms + 1, end_ms)
            return res

        batch_results = await asyncio.gather(*[_run_node(n) for n in ready])
        for res in batch_results:
            results[res.node_id] = res
            ordered_results.append(res)
            if res.kind in ("llm", "vlm") and res.ok and res.output_text is not None:
                answer = res.output_text
                if "citations" in res.extra:
                    citations = res.extra["citations"]
            elif res.kind == "calc" and res.ok and res.output_text is not None:
                # Prefer computed numeric output for math
                answer = res.output_text
            if res.kind == "retrieve" and passages:
                evidence = "\n".join(f"[{p['chunk_id']}] {p['text']}" for p in passages)

    return PlanExecResult(
        plan=plan,
        nodes=ordered_results,
        answer=answer,
        citations=citations,
        evidence=evidence,
    )


async def execute_with_hedging(
    plan: Plan,
    ctx: ExecutionContext,
    client: ModelClient,
    can_accept_fn: Callable[[PlanExecResult], bool] | None = None,
) -> tuple[PlanExecResult, PlanExecResult | None]:
    """Execute plan, hedging concurrently with plan.hedge_with if configured."""
    if not plan.hedge_with:
        primary = await execute_single_plan(plan, ctx, client)
        return primary, None

    hedge_plan = build_plan(plan.hedge_with, rung=plan.rung + 1)
    primary_nodes: list[NodeResult] = []
    hedge_nodes: list[NodeResult] = []

    t_primary = asyncio.create_task(execute_single_plan(plan, ctx, client, collected_nodes=primary_nodes))
    t_hedge = asyncio.create_task(execute_single_plan(hedge_plan, ctx, client, collected_nodes=hedge_nodes))

    done, pending = await asyncio.wait({t_primary, t_hedge}, return_when=asyncio.FIRST_COMPLETED)
    done_list = list(done)
    first_task = done_list[0]
    first_res = first_task.result()

    if not pending:
        # Both finished in the same event loop tick
        second_task = done_list[1]
        second_res = second_task.result()
        accept = can_accept_fn or (lambda r: any(n.ok for n in r.nodes))
        if accept(first_res):
            return first_res, second_res
        return second_res, first_res

    other_task = next(iter(pending))
    accepted = can_accept_fn(first_res) if can_accept_fn else any(n.ok for n in first_res.nodes)
    if accepted:
        other_task.cancel()
        try:
            await other_task
        except asyncio.CancelledError:
            pass
        cancelled_plan = hedge_plan if first_task is t_primary else plan
        cancelled_nodes = hedge_nodes if first_task is t_primary else primary_nodes
        cancelled_res = PlanExecResult(
            plan=cancelled_plan,
            nodes=cancelled_nodes,
            answer=None,
            citations=[],
            evidence="",
            cancelled=True,
        )
        return first_res, cancelled_res

    second_res = await other_task
    return second_res, first_res
