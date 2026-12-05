from __future__ import annotations

from app.models.client import ModelClient
from app.sandbox import run_in_sandbox
from app.schemas import NodeResult
from eval.graders import extract_code_block, extract_last_number


async def run_math_gen(
    client: ModelClient,
    role: str,
    query: str,
    *,
    node_id: str = "math_gen",
    timeout_s: float = 30.0,
) -> NodeResult:
    messages = [
        {
            "role": "system",
            "content": (
                "Write a short Python expression or program that computes the answer and prints "
                "only the final numeric result. Output only one fenced python code block."
            ),
        },
        {"role": "user", "content": query},
    ]
    return await client.generate(role, messages, node_id=node_id, kind="llm", temperature=0.0, timeout_s=timeout_s)


def run_math_calc_node(math_output: str | None, *, node_id: str = "calc", timeout_s: float = 10.0) -> NodeResult:
    if not math_output:
        return NodeResult(
            node_id=node_id,
            kind="calc",
            model_name="python-calc",
            ok=False,
            output_text=None,
            latency_ms=1,
            error="No math code generated",
            extra={"hard_check": 0},
        )
    code = extract_code_block(math_output)
    sb = run_in_sandbox(code, timeout_s=timeout_s)
    if sb.ok:
        val = extract_last_number(sb.stdout)
        if val is not None:
            return NodeResult(
                node_id=node_id,
                kind="calc",
                model_name="python-calc",
                ok=True,
                output_text=sb.stdout.strip(),
                latency_ms=sb.runtime_ms,
                extra={"hard_check": 1, "numeric_value": val},
            )
    return NodeResult(
        node_id=node_id,
        kind="calc",
        model_name="python-calc",
        ok=False,
        output_text=sb.stdout.strip() or None,
        latency_ms=sb.runtime_ms,
        error=sb.error or "No numeric output produced",
        extra={"hard_check": 0},
    )
