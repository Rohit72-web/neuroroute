from __future__ import annotations

from app.models.client import ModelClient
from app.schemas import NodeResult


async def run_direct_node(
    client: ModelClient,
    role: str,
    query: str,
    *,
    node_id: str = "direct_gen",
    temperature: float = 0.0,
    timeout_s: float = 30.0,
    draft: str | None = None,
    failure_reason: str | None = None,
) -> NodeResult:
    if draft:
        messages = [
            {
                "role": "system",
                "content": "You are reviewing an earlier answer that failed a quality check. Fix it or replace it. Be accurate.",
            },
            {
                "role": "user",
                "content": (
                    f"Question: {query}\n"
                    f"Earlier answer: {draft}\n"
                    f"Why it failed: {failure_reason or 'Failed quality gate'}\n"
                    "Write the corrected final answer only."
                ),
            },
        ]
    else:
        messages = [
            {
                "role": "system",
                "content": "Answer the question accurately and concisely. If you are not sure, say so instead of guessing.",
            },
            {"role": "user", "content": query},
        ]
    return await client.generate(
        role,
        messages,
        node_id=node_id,
        kind="llm",
        temperature=temperature,
        timeout_s=timeout_s,
    )
