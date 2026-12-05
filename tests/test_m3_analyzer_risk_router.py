from __future__ import annotations

import asyncio

from app.analyzer import analyze_query
from app.config import ModelConfig, get_config
from app.models.client import ModelClient, RawModelOutput
from app.risk import assess_risk_lexicon
from app.router import LADDERS, get_ladder, select_initial_plan
from app.schemas import Intent, Risk


def test_risk_lexicon() -> None:
    assert assess_risk_lexicon("What dose of ibuprofen is safe?") == Risk.high
    assert assess_risk_lexicon("What is the capital of France?") == Risk.low
    assert assess_risk_lexicon("analyze this loan contract") in (Risk.mid, Risk.high)


def test_analyzer_rules() -> None:
    a_pdf = asyncio.run(analyze_query("Summarize section 2", has_docs=True))
    assert a_pdf.intent == Intent.doc_qa
    assert a_pdf.needs_rag is True

    a_img = asyncio.run(analyze_query("What is in this chart?", has_image=True))
    assert a_img.intent == Intent.vision

    def bad_json(mcfg: ModelConfig, messages, temperature, max_tokens, image_b64):
        return RawModelOutput(text="not json at all", tokens_in=5, tokens_out=5)

    client = ModelClient(config=get_config(), transport_override=bad_json)
    a_fb = asyncio.run(analyze_query("Tell me something interesting", client=client))
    assert a_fb.intent == Intent.general_qa
    assert a_fb.risk == Risk.mid
    assert a_fb.analyzer_source == "fallback"


def test_router_floor() -> None:
    for intent in Intent:
        a = asyncio.run(analyze_query("What dose of paracetamol?", has_docs=(intent == Intent.doc_qa), has_image=(intent == Intent.vision)))
        a.intent = intent
        a.risk = Risk.high
        plan, _ = select_initial_plan(a)
        roles = {n.model_role.value for n in plan.nodes if n.model_role is not None}
        assert roles != {"S"}
        assert "S" not in roles


def test_ladder_order() -> None:
    assert LADDERS[Intent.general_qa] == ["S1", "M1", "L1_Vf"]
    assert LADDERS[Intent.doc_qa] == ["R1", "R2", "R3"]
    assert LADDERS[Intent.coding] == ["T1_S", "T1_M", "T1_L"]
    assert LADDERS[Intent.math] == ["T2_S", "T2_M", "T2_L"]
    assert LADDERS[Intent.vision] == ["V1_VLM", "V1_VLM_M", "V1_VLM_L_Vf"]
    assert get_ladder(Intent.general_qa, Risk.low) == ["S1", "M1", "L1_Vf"]
