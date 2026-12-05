>
# NeuroRoute-Lite

**Self-optimizing AI inference: every query gets the cheapest execution plan that clears a calibrated quality gate.**

SNH'26 · AI Track · SNH-AI-02 NeuroRoute  · Author: `Rohit Gupta`

---

## 1. What it does

A fixed pipeline wastes a large model on easy queries and under-serves hard ones. NeuroRoute-Lite decides, per input, which model runs, whether retrieval, vision, a tool, or a verifier is needed, how much compute to spend, and when to stop.

Sample result on the test split (n = 39, **sample numbers**):

- NeuroRoute-Lite reached 87.2% accuracy at $0.00095 per query, versus 89.7% at $0.0031 for always-large (B3) and 84.6% at $0.00042 for the fixed RAG + medium + verifier pipeline (B4).
- Median end-to-end latency: 640 ms (NeuroRoute) vs 1,700 ms (B4).
- Cost at matched accuracy versus B3: 55% lower.
- NeuroRoute-Lite trades 2.5 points of accuracy for 69% lower cost at the default operating point; raising tau closes the gap at higher cost.

---

## 2. Architecture

```
Request
  1. Semantic cache          cosine >= 0.92
  2. Analyzer                deterministic rules first, then one S call, JSON fallback
  3. Risk tiering            lexicon floor + analyzer; harmful requests refused
  4. Router                  intent ladder, risk floor, budgets, p_correct_S estimate
  5. Executor                async DAG, hedging on mid tier, draft reuse on escalation
  6. Verification            hard checks first, then self-consistency and verifier V
  7. Confidence fusion       logistic regression + isotonic calibration
  8. Gate and escalation     pass if confidence >= tau, up to 3 rungs, abstain on unresolved high risk
  9. Telemetry + UI          SQLite per-node logging, Transit Map Streamlit UI
```

| Tier | Starting rule | tau | Latency budget | Cost cap |
|---|---|---|---|---|
| low | cheapest rung | 0.70 | 150 ms | $0.002 |
| mid | cheapest rung hedged with next | 0.82 | 700 ms | $0.01 |
| high | never S alone, verifier required, abstain if unresolved | 0.92 | 2800 ms | $0.05 |

---

## 3. Models and providers (sample)

| Role | Model | Provider | Parameters | Price in / out per 1M tokens | Runs on |
|---|---|---|---|---|---|
| S | qwen2.5:1.5b | Ollama | 1.5B | $0.00 / $0.00 | Local |
| M | example-medium-model | Groq | ~70B | $0.60 / $0.80 | Hosted |
| L | example-large-model | OpenRouter | n/a | $3.00 / $15.00 | Hosted |
| V | example-verifier-model | Google AI Studio | n/a | $0.10 / $0.40 | Hosted |
| Embeddings | BAAI/bge-small-en-v1.5 | sentence-transformers | 33M | free | Local |

## 4. Hardware (sample)

AMD Ryzen 5, 16 GB RAM, no GPU (CPU only), Windows 11, Ollama 0.x, S quantized Q4_K_M.

---

## 5. Results (test split, n = 39)

| System | Accuracy | 95% CI | Mean cost | Tokens in / out | Latency p50 / p95 (ms) | Escalation | Cache hits | Abstained | ECE |
|---|---|---|---|---|---|---|---|---|---|
| B1 always S | 20/39 (51.3%) | [35.9%, 66.7%] | $0.000000 | 2,950 / 1,310 | 310 / 820 | n/a | n/a | n/a | 0.19 |
| B2 always M | 30/39 (76.9%) | [61.5%, 89.7%] | $0.000180 | 3,226 / 2,730 | 850 / 1,900 | n/a | n/a | n/a | 0.14 |
| B3 always L | 35/39 (89.7%) | [79.5%, 97.4%] | $0.003100 | 3,226 / 2,730 | 1,900 / 4,200 | n/a | n/a | n/a | 0.10 |
| B4 fixed RAG + M + V | 33/39 (84.6%) | [74.4%, 94.9%] | $0.000420 | 7,240 / 3,425 | 1,700 / 3,300 | n/a | n/a | n/a | 0.12 |
| B5 binary router | 31/39 (79.5%) | [66.7%, 89.7%] | $0.001600 | 2,936 / 2,745 | 1,200 / 3,900 | n/a | n/a | n/a | 0.15 |
| **NeuroRoute-Lite** | 34/39 (87.2%) | [76.9%, 97.4%] | $0.000950 | 3,410 / 2,640 | 640 / 3,100 | 28.2% | 0.0% | 2.6% | 0.08 |
| NeuroRoute-Lite (warm cache) | 34/39 (87.2%) | [74.4%, 97.4%] | $0.000610 | 1,890 / 810 | 210 / 2,400 | 10.3% | 41.0% | 2.6% | 0.08 |

### Ablations 

| Variant | Accuracy | Mean cost | What it shows |
|---|---|---|---|
| Full NeuroRoute-Lite | 87.2% | $0.00095 | reference |
| No cache | 87.2% | $0.00099 | cache saves cost, not accuracy |
| No gate | 74.4% | $0.00042 | escalation recovers hard queries |
| No verifier V | 82.1% | $0.00081 | verifier catches confident errors |
| No risk floors | 79.5% | $0.00061 | floors protect high-risk items |
| No hedging | 87.2% | $0.00092 | hedging lowers p95 latency |
| No RAG | 71.8% | $0.00077 | document items depend on retrieval |

### Token usage, three scenarios 

| Scenario | Route taken | Tokens in / out | Cost | Latency |
|---|---|---|---|---|
| Easy: capital of France | S1, no escalation | 42 / 9 | $0.000000 | 140 ms |
| Moderate: PDF question | RAG + M | 1,180 / 96 | $0.000790 | 780 ms |
| High risk: medical | M + V, professional note | 610 / 240 | $0.002400 | 2.3 s |

---

## 6. Limitations 

- Small benchmark (39 test items); intervals are wide.
- Calibration fitted on this benchmark only; no guarantee under distribution shift.
- Verifier and judge may share biases with the models they check.
- Hosted-API latency varies between runs.

## 7. How to run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
ollama pull qwen2.5:1.5b
uvicorn app.main:app --reload
streamlit run ui/streamlit_app.py
python -m eval.report --run
```