# DECISIONS.md

The builder records here every deviation from the specification, every ambiguity resolved, every dependency added, and every limitation discovered. One entry per decision: date, what, why.

- 2026-12-05: Using Python 3.13.5 (system default) instead of Python 3.11 because Python 3.11 is not installed on this machine.
- 2026-12-05: Added `python-dotenv` and `python-multipart` to `requirements.txt` for loading `.env` and handling FastAPI multipart file uploads (`POST /v1/documents`, `POST /v1/route`).
- 2026-12-05: Added `matplotlib` to `requirements.txt` alongside `plotly` for exporting static PNG plots (`pareto.png`, `latency_box.png`, `plan_usage.png`, `ablation.png`, `calibration.png`) into `results/`.
- 2026-12-05: Windows sandbox note: `resource.setrlimit` and `unshare -n` are POSIX-only; `sandbox.py` will enforce AST import restrictions, socket-patching, cleared env, and subprocess timeout/process-tree kill on Windows, with `RLIMIT_AS` applied when running on POSIX.
- 2026-12-05: Using `httpx.Client` inside `asyncio.to_thread` (while keeping `httpx` as the HTTP client) because `httpx.AsyncClient` / `anyio` stalls on Windows when sockets return `WSAEACCES` (10013).
- 2026-12-05: Benchmark uses 90 items (20 general_qa, 20 math, 20 coding, 20 doc_qa, 10 high_risk) without the optional 10 vision items since no hosted VLM is configured (per BENCHMARK.md).
- 2026-12-05: UI implements the Transit Map design (`ui/transit_map.py` + `ui/streamlit_app.py`) with octilinear 45°/90° inline SVG, Overpass/Source Serif 4 typography, notched ticket input, hero B4 vs NR comparison, split-flap departure board, and offline demo mode fallback when live model keys are not set.
