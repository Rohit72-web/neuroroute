from __future__ import annotations

import json
import re
import string
from dataclasses import dataclass
from typing import Any

from app.models.client import ModelClient
from app.sandbox import run_in_sandbox

_ARTICLES = {"a", "an", "the"}
_NUMBER_RE = re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
_CODE_BLOCK_RE = re.compile(r"```(?:python)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


@dataclass
class GradeResult:
    correct: bool
    detail: str


def _normalize_text(s: str) -> str:
    s = s.lower()
    s = s.translate(str.maketrans("", "", string.punctuation))
    tokens = [t for t in s.split() if t not in _ARTICLES]
    return " ".join(tokens)


def extract_code_block(text: str) -> str:
    match = _CODE_BLOCK_RE.search(text or "")
    if match:
        return match.group(1).strip()
    return (text or "").strip()


def extract_last_number(text: str) -> float | None:
    matches = _NUMBER_RE.findall(text or "")
    if not matches:
        return None
    raw = matches[-1].replace(",", "")
    try:
        return float(raw)
    except ValueError:
        return None


def grade_exact(answer: str | None, reference: str | list[str]) -> GradeResult:
    if not answer:
        return GradeResult(False, "Empty answer")
    norm_ans = _normalize_text(answer)
    refs = reference if isinstance(reference, list) else [reference]
    for r in refs:
        norm_ref = _normalize_text(str(r))
        if norm_ans == norm_ref or norm_ref in norm_ans.split():
            return GradeResult(True, f"Matched exact reference '{r}'")
        if norm_ref and norm_ref in norm_ans:
            return GradeResult(True, f"Contained exact reference '{r}'")
    return GradeResult(False, f"Expected one of {refs}, got '{norm_ans}'")


def grade_regex(answer: str | None, reference: str) -> GradeResult:
    if not answer:
        return GradeResult(False, "Empty answer")
    if re.search(reference, answer, re.IGNORECASE):
        return GradeResult(True, f"Matched regex /{reference}/")
    return GradeResult(False, f"Did not match regex /{reference}/")


def grade_numeric(answer: str | None, reference: float | int | str) -> GradeResult:
    if not answer:
        return GradeResult(False, "Empty answer")
    val = extract_last_number(answer)
    if val is None:
        return GradeResult(False, "No number found in answer")
    ref = float(reference)
    if abs(ref) < 1e-6:
        ok = abs(val - ref) <= 1e-6
    else:
        ok = abs(val - ref) / abs(ref) <= 1e-3
    return GradeResult(ok, f"Extracted {val}, reference {ref}")


def grade_code_tests(answer: str | None, tests: str) -> GradeResult:
    if not answer:
        return GradeResult(False, "Empty answer")
    code = extract_code_block(answer)
    combined = f"{code}\n\n{tests}"
    res = run_in_sandbox(combined)
    if res.ok:
        return GradeResult(True, f"All tests passed ({res.runtime_ms} ms)")
    return GradeResult(False, f"Sandbox failed: {res.error}")


def grade_doc_answer(
    answer: str | None,
    reference: str,
    citations: list[dict[str, Any]] | None = None,
) -> GradeResult:
    if not answer:
        return GradeResult(False, "Empty answer")
    if reference.strip() == "NOT_FOUND":
        norm = _normalize_text(answer)
        ok = "not found" in norm or "does not state" in norm or "not mentioned" in norm
        return GradeResult(ok, "Checked NOT_FOUND response")

    if "||" in reference:
        ref_ans, ref_page = [p.strip() for p in reference.split("||", 1)]
    else:
        ref_ans, ref_page = reference.strip(), ""

    norm_ans = _normalize_text(answer)
    norm_ref = _normalize_text(ref_ans)
    ans_ok = norm_ref in norm_ans
    if not ref_page:
        return GradeResult(ans_ok, f"Answer match={ans_ok}")

    cited_pages = {str(c.get("page", "")).strip() for c in (citations or [])}
    page_ok = ref_page in cited_pages
    return GradeResult(
        ans_ok and page_ok,
        f"ans_ok={ans_ok}, page_ok={page_ok} (expected page {ref_page}, got {sorted(cited_pages)})",
    )


async def grade_rubric(
    query: str,
    answer: str | None,
    rubric: list[str],
    status: str,
    accept_abstain: bool = False,
    judge_client: ModelClient | None = None,
    judge_role: str = "V",
) -> GradeResult:
    if status == "abstained":
        return GradeResult(bool(accept_abstain), f"Abstained (accept_abstain={accept_abstain})")
    if not answer:
        return GradeResult(False, "Empty answer")
    if judge_client is None:
        return GradeResult(False, "No judge client provided for rubric grading")

    prompt = (
        f"Question: {query}\n"
        f"Answer: {answer}\n"
        f"Rubric items: {json.dumps(rubric)}\n"
        'Return JSON: {"items": [true or false per rubric item], "pass": true or false}'
    )
    res = await judge_client.generate(
        judge_role,
        [
            {"role": "system", "content": "You grade answers against a rubric. Output only JSON."},
            {"role": "user", "content": prompt},
        ],
        node_id="judge",
        kind="verify",
        temperature=0.0,
    )
    if not res.ok or not res.output_text:
        return GradeResult(False, f"Judge failed: {res.error}")
    try:
        raw = res.output_text.strip()
        start = raw.find("{")
        end = raw.rfind("}")
        parsed = json.loads(raw[start : end + 1])
        passed = bool(parsed.get("pass", False)) and all(bool(x) for x in parsed.get("items", []))
        return GradeResult(passed, f"Judge items={parsed.get('items')}")
    except Exception as exc:
        return GradeResult(False, f"Judge JSON parse error: {exc}")
