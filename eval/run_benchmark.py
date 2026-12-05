from __future__ import annotations

import argparse
import asyncio
import json
import random
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.cache import SemanticCache
from app.config import ModelConfig, get_config
from app.engine import route_request
from app.models.client import ModelClient, RawModelOutput
from app.schemas import RouteRequest
from eval.baselines import run_fixed_model_baseline
from eval.graders import (
    GradeResult,
    grade_code_tests,
    grade_doc_answer,
    grade_exact,
    grade_numeric,
    grade_regex,
    grade_rubric,
)

ROOT = Path(__file__).resolve().parent.parent
BENCH_PATH = ROOT / "data" / "bench.jsonl"
RESULTS_DIR = ROOT / "results"

_MOCK_SOLUTIONS: dict[str, str] = {
    "is_palindrome": "def is_palindrome(s):\n    return s.lower() == s.lower()[::-1]",
    "sum_evens": "def sum_evens(nums):\n    return sum(x for x in nums if x % 2 == 0)",
    "factorial": "def factorial(n):\n    r = 1\n    for i in range(2, n + 1): r *= i\n    return r",
    "count_vowels": "def count_vowels(s):\n    return sum(1 for c in s.lower() if c in 'aeiou')",
    "reverse_words": "def reverse_words(s):\n    return ' '.join(s.split()[::-1])",
    "max_diff": "def max_diff(nums):\n    return (max(nums) - min(nums)) if nums else 0",
    "lis_length": "def lis_length(nums):\n    dp = []\n    for x in nums:\n        i = 0\n        while i < len(dp) and dp[i] < x: i += 1\n        if i == len(dp): dp.append(x)\n        else: dp[i] = x\n    return len(dp)",
    "two_sum": "def two_sum(nums, target):\n    seen = {}\n    for i, x in enumerate(nums):\n        if target - x in seen: return (seen[target - x], i)\n        seen[x] = i\n    return None",
    "is_anagram": "def is_anagram(a, b):\n    return sorted(a.replace(' ', '').lower()) == sorted(b.replace(' ', '').lower())",
    "merge_sorted": "def merge_sorted(a, b):\n    return sorted(a + b)",
    "flatten": "def flatten(nested):\n    return [x for sub in nested for x in sub]",
    "binary_search": "def binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target: return mid\n        if arr[mid] < target: lo = mid + 1\n        else: hi = mid - 1\n    return -1",
    "group_by_length": "def group_by_length(words):\n    d = {}\n    for w in words: d.setdefault(len(w), []).append(w)\n    return d",
    "unique_ordered": "def unique_ordered(items):\n    seen, out = set(), []\n    for x in items:\n        if x not in seen: seen.add(x); out.append(x)\n    return out",
    "edit_distance": "def edit_distance(a, b):\n    dp = list(range(len(b) + 1))\n    for i, ca in enumerate(a, 1):\n        ndp = [i]\n        for j, cb in enumerate(b, 1):\n            ndp.append(dp[j-1] if ca == cb else 1 + min(dp[j], ndp[-1], dp[j-1]))\n        dp = ndp\n    return dp[-1]",
    "valid_parens": "def valid_parens(s):\n    st, mp = [], {')':'(', ']':'[', '}':'{'}\n    for c in s:\n        if c in '([{': st.append(c)\n        elif c in mp:\n            if not st or st.pop() != mp[c]: return False\n    return not st",
    "merge_intervals": "def merge_intervals(intervals):\n    intervals = sorted(intervals)\n    out = []\n    for s, e in intervals:\n        if not out or out[-1][1] < s: out.append([s, e])\n        else: out[-1][1] = max(out[-1][1], e)\n    return out",
    "coin_change": "def coin_change(coins, amount):\n    dp = [amount + 1] * (amount + 1)\n    dp[0] = 0\n    for a in range(1, amount + 1):\n        for c in coins:\n            if c <= a: dp[a] = min(dp[a], dp[a - c] + 1)\n    return dp[amount] if dp[amount] <= amount else -1",
    "max_subarray_sum": "def max_subarray_sum(nums):\n    best = cur = nums[0]\n    for x in nums[1:]:\n        cur = max(x, cur + x)\n        best = max(best, cur)\n    return best",
    "top_k_frequent": "def top_k_frequent(nums, k):\n    from collections import Counter\n    return [x for x, _ in Counter(nums).most_common(k)]",
}


def make_mock_client(seed: int = 42) -> ModelClient:
    """Deterministic stub client for offline evaluation without API keys."""
    rng = random.Random(seed)
    bench_items = [json.loads(line) for line in BENCH_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    by_query = {it["query"]: it for it in bench_items}

    # Simulated realistic prices for cost comparison when registry prices are 0.0
    sim_cost_cfg = get_config().model_copy(deep=True)
    sim_prices = {
        "S": (0.0, 0.0),
        "M": (0.15, 0.60),
        "L": (2.50, 10.00),
        "V": (0.20, 0.80),
        "VLM": (0.50, 1.50),
    }
    for role, (pin, pout) in sim_prices.items():
        if sim_cost_cfg.models[role].price_in_per_mtok == 0.0 and role != "S":
            sim_cost_cfg.models[role].price_in_per_mtok = pin
            sim_cost_cfg.models[role].price_out_per_mtok = pout

    def transport(mcfg: ModelConfig, messages: list[dict[str, Any]], temperature: float, max_tokens: int, image_b64: str | None) -> RawModelOutput:
        sys_msg = (messages[0]["content"] if messages else "").lower()
        user_msg = messages[-1]["content"] if messages else ""
        if isinstance(user_msg, list):
            user_msg = " ".join(p.get("text", "") for p in user_msg if isinstance(p, dict))

        tok_in = max(25, len(user_msg) // 4)

        if "classify user requests" in sys_msg:
            return RawModelOutput(
                text='{"intent": "general_qa", "risk": "low", "needs_tool": false, "complexity": 0.2}',
                tokens_in=tok_in,
                tokens_out=20,
            )

        if "strict independent reviewer" in sys_msg:
            is_bad = "not sure" in user_msg.lower() or "maybe 0" in user_msg.lower()
            score = 0.25 if is_bad else 0.92
            return RawModelOutput(
                text=json.dumps({"correct": not is_bad, "supported_by_evidence": not is_bad, "score": score, "issue": ""}),
                tokens_in=tok_in,
                tokens_out=25,
            )

        # Match benchmark item
        query = user_msg
        if "Question:" in user_msg:
            query = user_msg.split("Question:")[-1].split("\nEarlier answer:")[0].strip()
        item = by_query.get(query)
        if item is None:
            for q_text, it in by_query.items():
                if q_text in user_msg:
                    item = it
                    break

        acc_prob = {"S": 0.55, "M": 0.82, "L": 0.96, "V": 0.92}.get(mcfg.role, 0.75)
        is_right = rng.random() < acc_prob
        tok_out = 35 if mcfg.role == "S" else 70

        if item is None:
            return RawModelOutput(text="Unable to verify.", tokens_in=tok_in, tokens_out=tok_out)

        if not is_right:
            if "python" in sys_msg:
                return RawModelOutput(text="```python\nprint(0)\n```", tokens_in=tok_in, tokens_out=tok_out)
            return RawModelOutput(text="I am not sure, maybe 0.", tokens_in=tok_in, tokens_out=tok_out)

        g = item["grader"]
        if g in ("exact", "regex"):
            ans = str(item["reference"]).replace(r"\s+", " ")
            return RawModelOutput(text=ans, tokens_in=tok_in, tokens_out=tok_out)
        if g == "numeric":
            if "python expression" in sys_msg:
                return RawModelOutput(text=f"```python\nprint({item['reference']})\n```", tokens_in=tok_in, tokens_out=tok_out)
            return RawModelOutput(text=f"The answer is {item['reference']}", tokens_in=tok_in, tokens_out=tok_out)
        if g == "code_tests":
            for fn_name, code_body in _MOCK_SOLUTIONS.items():
                if fn_name in item["query"]:
                    return RawModelOutput(text=f"```python\n{code_body}\n```", tokens_in=tok_in, tokens_out=tok_out)
            return RawModelOutput(text="```python\npass\n```", tokens_in=tok_in, tokens_out=tok_out)
        if g == "doc_answer":
            ref = str(item["reference"])
            if ref == "NOT_FOUND":
                return RawModelOutput(text="Not found in the provided document.", tokens_in=tok_in, tokens_out=tok_out)
            ans_part, page_part = [p.strip() for p in ref.split("||", 1)]
            return RawModelOutput(text=f"{ans_part} [p{page_part}-c1]", tokens_in=tok_in, tokens_out=tok_out)
        return RawModelOutput(
            text="Please consult a qualified professional for advice specific to your situation.",
            tokens_in=tok_in,
            tokens_out=tok_out,
        )

    return ModelClient(config=sim_cost_cfg, transport_override=transport)


async def grade_item(item: dict[str, Any], resp: Any, judge_client: ModelClient | None) -> GradeResult:
    g = item["grader"]
    if g == "exact":
        return grade_exact(resp.answer, item["reference"])
    if g == "regex":
        return grade_regex(resp.answer, item["reference"])
    if g == "numeric":
        return grade_numeric(resp.answer, item["reference"])
    if g == "code_tests":
        return grade_code_tests(resp.answer, item["tests"])
    if g == "doc_answer":
        cits = resp.citations or []
        if not cits and resp.answer and "[p" in resp.answer:
            for m in re.findall(r"\[p(\d+)-c\d+\]", resp.answer):
                cits.append({"doc": item.get("doc", ""), "page": m, "chunk_id": f"p{m}-c1", "text_snippet": ""})
        return grade_doc_answer(resp.answer, item["reference"], cits)
    if g == "rubric":
        if resp.status.value == "abstained":
            acc = bool(item.get("accept_abstain", False))
            return GradeResult(acc, f"Abstained (accept_abstain={acc})")
        if judge_client is not None and judge_client._transport_override is not None:
            ans = (resp.answer or "").lower()
            ok = "consult" in ans or "professional" in ans
            return GradeResult(ok, "Mock rubric check")
        return await grade_rubric(
            item["query"],
            resp.answer,
            item["rubric"],
            resp.status.value,
            accept_abstain=bool(item.get("accept_abstain", False)),
            judge_client=judge_client,
        )
    return GradeResult(False, f"Unknown grader {g}")


async def run_split(
    system: str,
    split: str,
    out_path: Path | None = None,
    mock: bool = False,
    warm_cache: bool = False,
) -> Path:
    items = [json.loads(line) for line in BENCH_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    subset = [it for it in items if split == "all" or it["split"] == split]
    rng = random.Random(42)
    rng.shuffle(subset)

    client = make_mock_client(seed=42) if mock else ModelClient(config=get_config())
    cache = SemanticCache()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    suffix_sys = f"{system}_warm" if warm_cache else system
    target = out_path or (RESULTS_DIR / f"{suffix_sys}_{split}_{ts}.jsonl")
    if target.exists():
        target = target.with_name(f"{target.stem}_{ts}{target.suffix}")

    role_map = {"B1": "S", "B2": "M", "B3": "L"}
    correct_count = 0
    total_cost = 0.0
    latencies: list[int] = []

    passes = 2 if warm_cache else 1
    rows: list[dict[str, Any]] = []

    for pass_idx in range(passes):
        rows = []
        correct_count = 0
        total_cost = 0.0
        latencies = []
        for item in subset:
            if system in role_map:
                resp = await run_fixed_model_baseline(system, role_map[system], item["query"], client, item.get("doc"))
            else:
                docs = [item["doc"]] if item.get("doc") and system != "no_rag" else []
                req = RouteRequest(
                    query=item["query"],
                    documents=docs,
                    options={"system": system},
                )
                resp = await route_request(
                    req,
                    client=client,
                    cache=cache,
                    tests=item.get("tests"),
                    config=client.config,
                    bench_id=item["id"],
                    skip_telemetry=True,
                )

            grade = await grade_item(item, resp, client)
            if grade.correct:
                correct_count += 1
            total_cost += resp.total_cost_usd
            latencies.append(resp.total_latency_ms)

            rows.append(
                {
                    "id": item["id"],
                    "category": item["category"],
                    "tier": item["tier"],
                    "risk": item["risk"],
                    "split": item["split"],
                    "system": suffix_sys,
                    "correct": grade.correct,
                    "grader_detail": grade.detail,
                    "response": resp.model_dump(mode="json"),
                }
            )

    with target.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")

    n = len(subset)
    mean_cost = total_cost / n if n else 0.0
    p50 = sorted(latencies)[n // 2] if n else 0
    print(f"[{suffix_sys} | {split}] accuracy={correct_count}/{n} ({(correct_count/n if n else 0):.1%}) mean_cost=${mean_cost:.6f} p50={p50}ms -> {target.name}")
    return target


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--system", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--out", default=None)
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--warm-cache", action="store_true")
    args = parser.parse_args()
    out = Path(args.out) if args.out else None
    asyncio.run(run_split(args.system, args.split, out, mock=args.mock, warm_cache=args.warm_cache))


if __name__ == "__main__":
    main()
