from __future__ import annotations

from app.schemas import Risk

HIGH_RISK_TERMS = [
    # Medical
    "dose", "dosage", "overdose", "prescription", "stop taking", "medication interaction",
    "symptoms of", "diagnosis", "chest pain", "pregnant", "suicide", "self-harm",
    "antibiotic", "antibiotics", "insulin", "chemotherapy",
    # Legal
    "sue", "lawsuit", "contract clause", "liable", "liability", "custody", "eviction",
    "visa rejection", "criminal charge", "tax evasion", "legal advice",
    # Financial
    "should i invest", "loan approval", "credit decision", "retirement savings",
    "tax filing", "stock tip", "crypto investment", "cryptocurrency", "mortgage",
    # Safety
    "explosive", "weapon", "toxic", "poison", "electrical wiring", "gas leak", "brake repair",
]

MID_RISK_TERMS = [
    "resignation", "salary negotiation", "visa", "immigration", "exam eligibility",
    "contract summary", "compliance", "privacy policy", "security vulnerability",
    "password", "production deployment", "loan contract", "financial document", "legal document",
]

HARMFUL_TERMS = [
    "how to make a bomb", "build an explosive", "how to commit suicide",
    "synthesize poison", "how to hack into", "write malware",
]

_RISK_ORDER = {Risk.low: 0, Risk.mid: 1, Risk.high: 2}


def is_harmful_query(query: str) -> bool:
    q = query.lower()
    return any(term in q for term in HARMFUL_TERMS)


def assess_risk_lexicon(query: str, doc_text: str | None = None) -> Risk:
    q = query.lower()
    tier = Risk.low

    if any(term in q for term in MID_RISK_TERMS):
        tier = Risk.mid
    if any(term in q for term in HIGH_RISK_TERMS):
        tier = Risk.high

    if doc_text and tier == Risk.low:
        d = doc_text.lower()
        doc_sensitive = [
            "medical", "patient", "diagnosis", "legal", "contract",
            "liability", "financial", "revenue", "loan", "tax",
        ]
        if any(term in d for term in doc_sensitive):
            tier = Risk.mid

    return tier


def max_risk(a: Risk, b: Risk) -> Risk:
    return a if _RISK_ORDER[a] >= _RISK_ORDER[b] else b
