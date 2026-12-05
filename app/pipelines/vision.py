from __future__ import annotations

from app.models.client import ModelClient
from app.schemas import NodeResult


async def run_vlm_node(
    client: ModelClient,
    query: str,
    image_b64: str | None,
    *,
    node_id: str = "vlm_gen",
    timeout_s: float = 30.0,
) -> NodeResult:
    messages = [
        {"role": "system", "content": "Inspect the image carefully and answer the user's question accurately."},
        {"role": "user", "content": query},
    ]
    return await client.generate(
        "VLM",
        messages,
        node_id=node_id,
        kind="vlm",
        temperature=0.0,
        timeout_s=timeout_s,
        image_b64=image_b64,
    )
