# NeuroRoute-Lite

NeuroRoute-Lite is a self-optimizing AI inference system that routes each request to the cheapest execution plan that clears a calibrated quality gate, running deterministic hard checks (sandboxed code tests, math recomputation, citation grounding) before soft checks (self-consistency, independent verifier `V`).

> **Note on this run:** Because no local Ollama instance or hosted API keys were configured in `.env`, all benchmark numbers below were measured using the deterministic `--mock` stub client (`eval/run_benchmark.py --mock`). Re-run without `--mock` after populating `.env` and `model_registry.yaml` for live model measurements.

## Architecture

```
Request
  1. Semantic cache lookup   (cosine similarity >= 0.92)
  2. Analyzer                (deterministic rules first, then 1 S call + JSON fallback)
  3. Risk tiering            (RISK_LEXICON floor + analyzer output; harmful -> REFUSE)
  4. Router                  (intent ladder, risk floor, budgets, p_correct_S)
  5. Executor                (async DAG via asyncio.gather, mid-tier hedging, draft reuse)
  6. Verification            (hard checks first: sandbox/calc/citations; then soft: consistency/V)
  7. Confidence fusion       (LogisticRegression + IsotonicRegression, hard-check overrides)
  8. Gate & escalation       (pass >= tau, escalate up to 3 rungs, stall stop, high-risk abstain)
  9. Telemetry + UI          (SQLite logging + Transit Map Streamlit UI)
```

## Models and providers

Configured in `model_registry.yaml` (mock prices used in `--mock` evaluation: `S` \$0.00, `M` \$0.15/\$0.60, `L` \$2.50/\$10.00, `V` \$0.20/\$0.80 per 1M tokens):

| Role | Model | Provider | Parameters | Price in/out per 1M tokens | Where it runs |
|---|---|---|---|---|---|
| S | `qwen2.5:1.5b` (stubbed in `--mock`) | `ollama` | 1.5B | \$0.00 / \$0.00 | Local |
| M | `M` (set `M_MODEL` in `.env`) | `openai_compatible` | — | \$0.15 / \$0.60 (sim) | Hosted |
| L | `L` (set `L_MODEL` in `.env`) | `openai_compatible` | — | \$2.50 / \$10.00 (sim) | Hosted |
| V | `V` (set `V_MODEL` in `.env`) | `openai_compatible` | — | \$0.20 / \$0.80 (sim) | Hosted |
| VLM | `VLM` (optional) | `openai_compatible` | — | not implemented in this run | Hosted |

## Datasets and benchmark

- **Dataset (`data/bench.jsonl`)**: 90 items total (20 `general_qa`, 20 `math`, 20 `coding`, 20 `doc_qa`, 10 `high_risk`; optional 10 `vision` items omitted as no VLM is configured).
- **Splits (seed 42)**: 34 `train`, 17 `val`, 39 `test`.
- **Graders**: `exact`, `regex`, `numeric` (1e-3 rel tol), `code_tests` (in `app/sandbox.py`), `doc_answer` (answer + page citation / `NOT_FOUND`), `rubric`.

## RAG design

- Extraction: PyMuPDF (`fitz`) for PDFs, `[PAGE N]` / word chunking for TXT (500-token chunks, 80-token overlap, top-k 5, min similarity 0.25).
- Embeddings: `BAAI/bge-small-en-v1.5` interface with deterministic local hashed-ngram cosine fallback for offline execution.

## Multimodal design

- Vision pipeline (`app/pipelines/vision.py`) is implemented; vision benchmark items are omitted in this run (`90`-item benchmark) because no hosted VLM key is configured.

## Training and calibration details

- Fitted `LogisticRegression` + `IsotonicRegression` on 50 rung samples from the `train` split (`seed=42`, saved to `data/models/confidence_calibrator.pkl`).
- Validation ECE (`val`, 17 items): `0.1613`. Tuned `tau`: `{'low': 0.7, 'mid': 0.8, 'high': 0.5}` (recorded in `results/run_manifest.json`). No foundation-model training was performed.

## Results (test split, `n = 39`, `--mock`)

| System | Accuracy | 95% CI | Mean cost (USD) | Tokens (in / out) | p50 / p95 (ms) | Escalation rate | Cache hit rate | ECE |
|---|---|---|---|---|---|---|---|---|
| B1 (always S) | 20/39 (51.3%) | [33.3%, 66.7%] | \$0.000000 | 3226 / 1365 | 1 / 1 | 0.0% | 0.0% | 0.0128 |
| B2 (always M) | 33/39 (84.6%) | [71.8%, 94.9%] | \$0.000054 | 3226 / 2730 | 1 / 1 | 0.0% | 0.0% | 0.3462 |
| B3 (always L) | 38/39 (97.4%) | [92.3%, 100.0%] | \$0.000907 | 3226 / 2730 | 1 / 1 | 0.0% | 0.0% | 0.4744 |
| B4 (fixed RAG+M+V) | 32/39 (82.1%) | [69.2%, 92.3%] | \$0.000092 | 7240 / 3425 | 2 / 5 | 0.0% | 0.0% | 0.1795 |
| B5 (binary router) | 33/39 (84.6%) | [71.8%, 94.9%] | \$0.000473 | 2936 / 2745 | 2 / 2 | 0.0% | 0.0% | 0.1538 |
| **neuroroute** | 23/39 (59.0%) | [43.6%, 74.4%] | \$0.000024 | 3082 / 2585 | 3 / 380 | 12.8% | 0.0% | 0.4103 |
| **neuroroute_warm** | 23/39 (59.0%) | [43.6%, 74.4%] | \$0.000017 | 1664 / 660 | 1 / 2 | 0.0% | 69.2% | 0.4103 |

Plots in `results/`: `pareto.png`, `latency_box.png`, `plan_usage.png`, `ablation.png`, `calibration.png`.

### Traffic mix sensitivity (`results/mix_sensitivity.csv`)

| Traffic mix (easy/mod/hard) | NR weighted cost | B3 weighted cost | Savings |
|---|---|---|---|
| 80/15/5 | \$0.000023 | \$0.000887 | 97.36% |
| 50/35/15 | \$0.000022 | \$0.000912 | 97.62% |
| 20/40/40 | \$0.000024 | \$0.000915 | 97.41% |

### Ablations (`results/summary.csv`)

| Variant | Accuracy | Mean cost (USD) |
|---|---|---|
| `neuroroute` | 23/39 (59.0%) | \$0.000024 |
| `no_cache` | 23/39 (59.0%) | \$0.000024 |
| `no_gate` | 26/39 (66.7%) | \$0.000017 |
| `no_verifier` | 23/39 (59.0%) | \$0.000020 |
| `no_risk_floor` | 26/39 (66.7%) | \$0.000014 |
| `no_hedging` | 23/39 (59.0%) | \$0.000024 |
| `no_rag` | 28/39 (71.8%) | \$0.000016 |

## Limitations

- Current numbers are from `--mock` stub models; real model accuracy, API latency variance, and token costs require live `.env` credentials.
- Small benchmark (`39` test items) yields wide bootstrap confidence intervals.
- Calibration is fit on the benchmark `train` split only; no guarantees under distribution shift.
- Windows sandbox lacks `RLIMIT_AS` and `unshare -n`; isolation relies on AST import checks, socket patching, cleared env, and process-tree timeouts (see `DECISIONS.md`).

## How to run

```powershell
# 1. Activate venv
.\.venv\Scripts\Activate.ps1

# 2. Run all unit tests
python -m pytest -v

# 3. Start FastAPI backend
uvicorn app.main:app --reload

# 4. Start Transit Map Streamlit UI (in another terminal)
streamlit run ui/streamlit_app.py

# 5. Reproduce calibration & benchmark (add --mock for offline, or configure .env for live models)
python -m eval.calibrate --mock
python -m eval.report --run --mock
```
