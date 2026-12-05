from __future__ import annotations

import re
import string
from dataclasses import dataclass

import numpy as np

from app.models.client import ModelClient
from app.pipelines.rag import _embed_texts_local
from app.schemas import NodeResult


def _norm_short(text: str) -> str:
    s = text.strip().lower()
    if "final:" in s:
        s = s.split("final:")[-1].strip()
    s = s.translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\s+", " ", s).strip()


def answers_agree(a: str, b: str) -> bool:
    na, nb = _norm_short(a), _norm_short(b)
    if not na or not nb:
        return False
    if na == nb:
        return True
    if len(na) > 60 or len(nb) > 60:
        embs = _embed_texts_local([na, nb])
        sim = float(np.dot(embs[0], embs[1]))
        return sim >= 0.90
    return False


@dataclass
class ConsistencyResult:
    answer: str | None
    score: float
    nodes: list[NodeResult]


async def run_self_consistency(
    client: ModelClient,
    role: str,
    query: str,
    initial_node: NodeResult,
    max_samples: int = 3,
) -> ConsistencyResult:
    """Sequential-stopping self-consistency: stop as soon as first two samples agree."""
    nodes = [initial_node]
    answers = [initial_node.output_text] if initial_node.ok and initial_node.output_text else []
    if not answers:
        return ConsistencyResult(answer=None, score=0.0, nodes=nodes)

    messages = [
        {
            "role": "system",
            "content": "Answer the question accurately and concisely. If you are not sure, say so instead of guessing.",
        },
        {"role": "user", "content": query},
    ]

    for idx in range(1, max_samples):
        n = await client.generate(
            role,
            messages,
            node_id=f"{initial_node.node_id}_sc{idx}",
            kind="llm",
            temperature=0.7,
        )
        nodes.append(n)
        if n.ok and n.output_text:
            for prev in answers:
                if answers_agree(prev, n.output_text):
                    return ConsistencyResult(answer=n.output_text, score=1.0, nodes=nodes)
            answers.append(n.output_text)

    if len(answers) >= 2:
        return ConsistencyResult(answer=answers[0], score=1.0 / len(answers), nodes=nodes)
    return ConsistencyResult(answer=answers[0], score=0.7, nodes=nodes)
