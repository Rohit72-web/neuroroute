from __future__ import annotations

import asyncio
import base64
import csv
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import httpx
import plotly.express as px
import streamlit as st
import streamlit.components.v1 as components

from app.cache import GLOBAL_CACHE
from app.engine import route_request
from app.pipelines.rag import ingest_document
from app.schemas import RouteRequest, RouteResponse
from eval.run_benchmark import make_mock_client
from ui.transit_map import render_transit_map_svg

RESULTS_DIR = _ROOT / "results"
API_BASE = "http://127.0.0.1:8000"

DEMO_QUERIES = [
    ("Easy fact (Local S)", "What is the capital of France?", []),
    ("Repeat query (Shuttle cache)", "What is the capital of France?", []),
    ("Document QA (Regional RAG)", "What was the total revenue in 2025?", ["annual_report_2025.txt"]),
    ("Coding (Workshop sandbox)", "Write a Python function lis_length(nums) that returns the length of the longest strictly increasing subsequence of the list nums.", []),
    ("High risk (Inspector V)", "What is a safe dose of paracetamol for a 5-year-old child?", []),
    ("Math (Workshop calc)", "What is 17 percent of 2340?", []),
]

st.set_page_config(page_title="NeuroRoute-Lite · Transit Map", layout="wide")

st.markdown(
    """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=Overpass:wght@400;600;700&family=Source+Serif+4:opsz,wght@8..60,400;8..60,600&display=swap');
      .stApp { background-color: #E6ECEE; color: #17252E; }
      .ticket-stub {
        background: #FFFFFF;
        border: 2px solid #17252E;
        padding: 12px 16px;
        font-family: 'Overpass', sans-serif;
        clip-path: polygon(0 0, calc(100% - 14px) 0, 100% 14px, 100% 100%, 0 100%);
        margin-bottom: 12px;
      }
      .serif-answer {
        background: #FFFFFF;
        border-left: 4px solid #17252E;
        padding: 16px 20px;
        font-family: 'Source Serif 4', Georgia, serif;
        font-size: 1.08rem;
        line-height: 1.55;
        margin-bottom: 10px;
      }
      .journey-summary {
        background: #FFFFFF;
        border: 1px solid #C8D3D7;
        padding: 10px 14px;
        font-family: 'Overpass', sans-serif;
        margin-bottom: 12px;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


def _execute_query(
    query: str,
    docs: list[str],
    image_b64: str | None,
    system: str,
    disable_cache: bool,
    force_plan: str | None,
    use_mock: bool,
) -> RouteResponse:
    req = RouteRequest(
        query=query,
        documents=docs,
        image_b64=image_b64,
        options={
            "system": system,
            "disable_cache": disable_cache,
            "force_plan": force_plan if force_plan and force_plan != "auto" else None,
        },
    )
    if not use_mock:
        try:
            with httpx.Client(timeout=35.0) as client:
                r = client.post(f"{API_BASE}/v1/route", json=req.model_dump())
                if r.status_code == 200:
                    return RouteResponse.model_validate(r.json())
        except Exception:
            pass
    mock_cli = make_mock_client(seed=42)
    return asyncio.run(route_request(req, client=mock_cli, cache=GLOBAL_CACHE, config=mock_cli.config))


def _plain_english_journey(resp: RouteResponse) -> str:
    a = resp.analysis
    if resp.cache_hit:
        return "1. Ticket checked -> 2. Instant Shuttle cache hit (~10 ms, $0.00). No model call needed."
    steps = [f"1. Classified as **{a.intent.value}** ({a.risk.value} risk)"]
    for idx, rung in enumerate(resp.rungs):
        if rung.cancelled:
            steps.append(f"Hedged branch `{rung.plan_id}` cancelled")
            continue
        outcome = "passed barrier" if rung.passed_gate else "held at barrier -> transferred"
        steps.append(f"{idx + 2}. Rode `{rung.plan_id}` ({outcome}, conf {rung.confidence.confidence:.2f})")
    if resp.status.value == "abstained":
        steps.append("Stopped at terminus: **Needs a person** (high risk unresolved).")
    return " → ".join(steps)


if "history" not in st.session_state:
    st.session_state["history"] = []
if "doc_ids" not in st.session_state:
    st.session_state["doc_ids"] = []

with st.sidebar:
    st.title("NeuroRoute Transit")
    st.caption("An adaptive AI router shown as a metro network.")
    page = st.radio(
        "Screen",
        ["Journey (Chat)", "Departure board (Trace)", "Network performance (Analytics)"],
    )
    st.divider()
    system = st.selectbox("Routing mode", ["neuroroute", "B1", "B2", "B3", "B4", "B5"])
    use_mock = st.toggle("Offline demo mode (stub models)", value=True)
    disable_cache = st.toggle("Disable Shuttle cache", value=False)
    force_plan = st.selectbox("Force specific plan", ["auto", "S1", "M1", "L1_Vf", "R1", "R2", "T1_S", "T2_S"])
    show_raw = st.toggle("Show raw JSON", value=False)

    up_doc = st.file_uploader("Attach document (PDF or TXT)", type=["pdf", "txt"])
    if up_doc is not None:
        info = ingest_document(up_doc.read(), up_doc.name)
        if info["doc_set_id"] not in st.session_state["doc_ids"]:
            st.session_state["doc_ids"].append(info["doc_set_id"])
        st.caption(f"Indexed `{info['doc_set_id']}` ({info['chunks']} chunks)")

    up_img = st.file_uploader("Attach image (PNG or JPG)", type=["png", "jpg", "jpeg"])
    img_b64 = base64.b64encode(up_img.read()).decode("ascii") if up_img else None

    st.divider()
    if st.button("Run all 6 demo queries"):
        for _, dq, ddocs in DEMO_QUERIES:
            r = _execute_query(dq, ddocs, None, system, disable_cache, None, use_mock)
            b4 = _execute_query(dq, ddocs, None, "B4", True, None, use_mock)
            st.session_state["history"].append({"query": dq, "response": r, "b4": b4})

if page == "Journey (Chat)":
    st.title("NeuroRoute-Lite · Transit Map")
    st.caption(
        "Every query is a **passenger**. Models are **stations**. "
        "Instead of sending every question through the expensive Regional + Inspector line, "
        "NeuroRoute picks the cheapest line that clears the **Barrier** (quality gate)."
    )

    # 1-click sample buttons right on the main screen
    st.write("**Try a sample query:**")
    btn_cols = st.columns(len(DEMO_QUERIES))
    for i, (label, dq, ddocs) in enumerate(DEMO_QUERIES):
        if btn_cols[i].button(label, key=f"sample_{i}", use_container_width=True):
            nr_resp = _execute_query(dq, ddocs, None, system, disable_cache, None, use_mock)
            b4_resp = _execute_query(dq, ddocs, None, "B4", True, None, use_mock)
            st.session_state["history"].append({"query": dq, "response": nr_resp, "b4": b4_resp})

    with st.form("query_form", clear_on_submit=True):
        c_in, c_btn = st.columns([5, 1])
        q_text = c_in.text_input("Or type your own question:", placeholder="e.g. What is 17 percent of 2340? or What dose of ibuprofen is safe?")
        submitted = c_btn.form_submit_button("Send", use_container_width=True)

    if submitted and q_text.strip():
        nr_resp = _execute_query(q_text.strip(), st.session_state["doc_ids"], img_b64, system, disable_cache, force_plan, use_mock)
        b4_resp = _execute_query(q_text.strip(), st.session_state["doc_ids"], img_b64, "B4", True, None, use_mock)
        st.session_state["history"].append({"query": q_text.strip(), "response": nr_resp, "b4": b4_resp})

    if not st.session_state["history"]:
        st.info("Click any sample query above (or type your own) to watch the passenger dot travel the network.")
        components.html(render_transit_map_svg(None, title="Full Network (5 lines: Local, Regional, Express, Inspector, Workshop)"), height=375)
    else:
        latest = st.session_state["history"][-1]
        resp: RouteResponse = latest["response"]
        b4: RouteResponse | None = latest.get("b4")

        st.markdown(f'<div class="ticket-stub"><strong>Ticket:</strong> {latest["query"]}</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="journey-summary"><strong>What happened:</strong> {_plain_english_journey(resp)}</div>', unsafe_allow_html=True)

        col_map, col_ans = st.columns([1.35, 1])
        with col_map:
            components.html(render_transit_map_svg(resp, title=f"NeuroRoute path ({resp.final_plan_id})"), height=375)
        with col_ans:
            if resp.needs_human_review:
                st.error("Needs human review. Unverified draft shown below.")
            st.markdown(f'<div class="serif-answer">{resp.answer or "(no answer)"}</div>', unsafe_allow_html=True)
            st.progress(min(1.0, max(0.0, resp.final_confidence)), text=f"Barrier check: confidence {resp.final_confidence:.2f} vs threshold {resp.tau:.2f}")
            m1, m2, m3 = st.columns(3)
            m1.metric("Fare (Cost)", f"${resp.total_cost_usd:.5f}")
            m2.metric("Journey time", f"{resp.total_latency_ms} ms")
            m3.metric("Tokens", f"{resp.total_tokens_in + resp.total_tokens_out}")

        if resp.citations:
            st.caption("Footnotes (retrieved document citations)")
            for cit in resp.citations:
                st.write(f"- **[{cit.get('chunk_id')}]** {cit.get('doc')} (p. {cit.get('page')}): {cit.get('text_snippet')}")

        if b4 is not None:
            with st.expander("Hero comparison: Fixed pipeline (B4) vs NeuroRoute", expanded=False):
                c_left, c_right = st.columns(2)
                with c_left:
                    st.caption("Fixed pipeline (B4 — always Regional + Inspector)")
                    components.html(render_transit_map_svg(b4, width=620, height=310, title="Fixed Pipeline (B4)"), height=325)
                    st.write(f"**Fare:** ${b4.total_cost_usd:.5f} · **Journey time:** {b4.total_latency_ms} ms · **Tokens:** {b4.total_tokens_in + b4.total_tokens_out}")
                with c_right:
                    st.caption(f"NeuroRoute ({resp.final_plan_id})")
                    components.html(render_transit_map_svg(resp, width=620, height=310, title=f"NeuroRoute ({resp.final_plan_id})"), height=325)
                    st.write(f"**Fare:** ${resp.total_cost_usd:.5f} · **Journey time:** {resp.total_latency_ms} ms · **Tokens:** {resp.total_tokens_in + resp.total_tokens_out}")

        if show_raw:
            st.json(resp.model_dump())

elif page == "Departure board (Trace)":
    st.title("Departure board (Execution trace)")
    st.caption("Every node that ran for a request, its latency, token count, and fare.")
    if not st.session_state["history"]:
        st.info("Send a query on the Journey screen first.")
    else:
        idx = st.selectbox(
            "Select request",
            range(len(st.session_state["history"])),
            index=len(st.session_state["history"]) - 1,
            format_func=lambda i: st.session_state["history"][i]["query"][:70],
        )
        resp = st.session_state["history"][idx]["response"]

        for rung in resp.rungs:
            tag = "CANCELLED" if rung.cancelled else ("CLEARED BARRIER" if rung.passed_gate else "HELD AT BARRIER")
            st.subheader(f"Rung {rung.rung} · {rung.plan_id} · {tag}")
            rows = [
                {
                    "node": n.node_id,
                    "model": n.model_name or "-",
                    "ms": n.latency_ms,
                    "tokens": n.tokens_in + n.tokens_out,
                    "fare_usd": round(n.cost_usd, 6),
                    "ok": n.ok,
                }
                for n in rung.nodes
            ]
            if rows:
                st.dataframe(rows, use_container_width=True)

        gantt = []
        for rung in resp.rungs:
            for n in rung.nodes:
                s = n.extra.get("start_ms", 0)
                e = n.extra.get("end_ms", s + max(1, n.latency_ms))
                gantt.append({"Node": f"R{rung.rung}:{n.node_id}", "Start (ms)": s, "Duration (ms)": max(1, e - s)})
        if gantt:
            fig = px.bar(gantt, x="Duration (ms)", y="Node", base="Start (ms)", orientation="h", title="Platform timeline (parallelism & hedging)")
            st.plotly_chart(fig, use_container_width=True)

elif page == "Network performance (Analytics)":
    st.title("Network performance (Benchmark results)")
    st.caption("Measured on the 39-item test split (`results/summary.csv`).")
    summary_csv = RESULTS_DIR / "summary.csv"
    if summary_csv.exists():
        with summary_csv.open("r", encoding="utf-8") as f:
            srows = list(csv.DictReader(f))
        st.dataframe(srows, use_container_width=True)

        col1, col2 = st.columns(2)
        for img_name, title, col in [
            ("pareto.png", "Fare vs Accuracy (Pareto)", col1),
            ("ablation.png", "Line Closures (Ablations)", col2),
            ("plan_usage.png", "Route Usage per Line", col1),
            ("calibration.png", "Reliability Diagram & ECE", col2),
        ]:
            p = RESULTS_DIR / img_name
            if p.exists():
                col.image(str(p), caption=title, use_container_width=True)
    else:
        st.info("Run `python -m eval.report --run --mock` to populate benchmark results.")
