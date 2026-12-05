from __future__ import annotations

from app.models.client import ModelClient
from app.sandbox import run_in_sandbox
from app.schemas import NodeResult
from eval.graders import extract_code_block


async def run_code_gen(
    client: ModelClient,
    role: str,
    query: str,
    *,
    node_id: str = "code_gen",
    timeout_s: float = 30.0,
    draft: str | None = None,
    failure_reason: str | None = None,
) -> NodeResult:
    user_content = query
    if draft:
        user_content = (
            f"{query}\n\nEarlier attempt failed ({failure_reason or 'test failure'}):\n{draft}\n"
            "Fix the Python solution."
        )
    messages = [
        {
            "role": "system",
            "content": (
                "Write a correct Python solution. Output only one fenced python code block "
                "that defines the requested function. No explanations. No network access. No file access."
            ),
        },
        {"role": "user", "content": user_content},
    ]
    return await client.generate(role, messages, node_id=node_id, kind="llm", temperature=0.0, timeout_s=timeout_s)


async def run_code_sandbox_node(
    code_output: str | None,
    tests: str | None = None,
    *,
    node_id: str = "sandbox",
    timeout_s: float = 10.0,
) -> NodeResult:
    if not code_output:
        return NodeResult(
            node_id=node_id,
            kind="sandbox",
            model_name="python-sandbox",
            ok=False,
            output_text=None,
            latency_ms=1,
            error="No code output to execute",
            extra={"hard_check": 0},
        )
    code = extract_code_block(code_output)
    combined = f"{code}\n\n{tests}" if tests else code
    sb = run_in_sandbox(combined, timeout_s=timeout_s)
    return NodeResult(
        node_id=node_id,
        kind="sandbox",
        model_name="python-sandbox",
        ok=sb.ok,
        output_text=sb.stdout.strip() or ("Tests passed" if sb.ok else None),
        latency_ms=sb.runtime_ms,
        error=sb.error,
        extra={"hard_check": 1 if sb.ok else 0, "stderr": sb.stderr},
    )
