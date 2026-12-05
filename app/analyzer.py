from __future__ import annotations

import json
import re
from typing import Any

from app.models.client import ModelClient
from app.risk import assess_risk_lexicon, max_risk
from app.schemas import Analysis, Intent, Modality, Risk

_CODE_PHRASES = ("write a function", "write a python function", "implement ", "def ")
_MATH_PHRASES = ("calculate", "how many", "percent", "average", "sum of", "area of", "perimeter", "compound interest", "divided by", "multiplied by")
_ARITH_RE = re.compile(r"\d+\s*[\+\-\*/\^]\s*\d+")


def rule_based_p_correct_s(intent: Intent, query: str) -> float:
    if intent == Intent.general_qa and len(query) < 120:
        return 0.8
    if intent in (Intent.math, Intent.coding):
        return 0.5
    if intent == Intent.doc_qa:
        return 0.4
    return 0.5


async def analyze_query(
    query: str,
    *,
    has_docs: bool = False,
    has_image: bool = False,
    doc_text: str | None = None,
    client: ModelClient | None = None,
) -> Analysis:
    lex_risk = assess_risk_lexicon(query, doc_text=doc_text)
    q_lower = query.lower()

    modality = Modality.text
    locked_intent: Intent | None = None
    needs_rag = False
    needs_tool = False
    needs_vision = False

    if has_image:
        modality = Modality.image
        locked_intent = Intent.vision
        needs_vision = True
    elif has_docs:
        modality = Modality.pdf
        locked_intent = Intent.doc_qa
        needs_rag = True
    elif "```" in query or any(p in q_lower for p in _CODE_PHRASES):
        locked_intent = Intent.coding
        needs_tool = True
    elif _ARITH_RE.search(q_lower) or (any(ch.isdigit() for ch in q_lower) and any(p in q_lower for p in _MATH_PHRASES)):
        locked_intent = Intent.math
        needs_tool = True

    if locked_intent is not None:
        p_s = rule_based_p_correct_s(locked_intent, query)
        return Analysis(
            intent=locked_intent,
            modality=modality,
            risk=lex_risk,
            needs_rag=needs_rag,
            needs_tool=needs_tool,
            needs_vision=needs_vision,
            complexity=round(1.0 - p_s, 2),
            p_correct_S=p_s,
            analyzer_source="rules",
        )

    # Otherwise call S once (with 1 retry on JSON parse failure -> total 2 attempts)
    if client is not None:
        attachment_type = "image" if has_image else ("document" if has_docs else "none")
        prompt = (
            f"Classify this request.\n"
            f"Request: {query}\n"
            f"Has attachment: {attachment_type}\n"
            "Return JSON with keys:\n"
            "intent (general_qa, doc_qa, coding, math, vision),\n"
            "risk (low, mid, high),\n"
            "needs_tool (true or false),\n"
            "complexity (number 0 to 1)."
        )
        messages = [
            {"role": "system", "content": "You classify user requests. Output only one JSON object, no extra text."},
            {"role": "user", "content": prompt},
        ]
        for _ in range(2):
            res = await client.generate("S", messages, node_id="analyzer", kind="llm", temperature=0.0, max_tokens=128)
            if res.ok and res.output_text:
                try:
                    raw = res.output_text.strip()
                    s_idx = raw.find("{")
                    e_idx = raw.rfind("}")
                    parsed: dict[str, Any] = json.loads(raw[s_idx : e_idx + 1])
                    intent = Intent(parsed.get("intent", "general_qa"))
                    model_risk = Risk(parsed.get("risk", "low"))
                    final_risk = max_risk(lex_risk, model_risk)
                    complexity = max(0.0, min(1.0, float(parsed.get("complexity", 0.3))))
                    p_s = rule_based_p_correct_s(intent, query)
                    return Analysis(
                        intent=intent,
                        modality=modality,
                        risk=final_risk,
                        needs_rag=(intent == Intent.doc_qa),
                        needs_tool=bool(parsed.get("needs_tool", False)),
                        needs_vision=(intent == Intent.vision),
                        complexity=complexity,
                        p_correct_S=p_s,
                        analyzer_source="model",
                    )
                except Exception:
                    continue

        # Two JSON parse failures -> fallback per ARCHITECTURE.md section 3
        fallback_risk = max_risk(lex_risk, Risk.mid)
        p_s = rule_based_p_correct_s(Intent.general_qa, query)
        return Analysis(
            intent=Intent.general_qa,
            modality=modality,
            risk=fallback_risk,
            needs_rag=False,
            needs_tool=False,
            needs_vision=False,
            complexity=0.5,
            p_correct_S=p_s,
            analyzer_source="fallback",
        )

    p_s = rule_based_p_correct_s(Intent.general_qa, query)
    return Analysis(
        intent=Intent.general_qa,
        modality=modality,
        risk=lex_risk,
        needs_rag=False,
        needs_tool=False,
        needs_vision=False,
        complexity=round(1.0 - p_s, 2),
        p_correct_S=p_s,
        analyzer_source="rules",
    )
