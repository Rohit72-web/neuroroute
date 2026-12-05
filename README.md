# NeuroRoute

### A Quality-Aware, Cost-Efficient AI Inference Router

**SNH'26 AI Track \| Problem Statement: SNH-AI-02**

NeuroRoute is an adaptive AI inference system that selects an execution
strategy for every query based on its complexity, risk level, expected
quality, latency requirements, and computational cost.

Instead of sending every request to the same large language model,
NeuroRoute attempts to use the least expensive execution path that can
satisfy a defined quality threshold.

Depending on the request, the system can select a lightweight model,
retrieve relevant documents, escalate to a more capable model, run
independent verification, or abstain when confidence is insufficient.

The objective is to explore the trade-off between **answer quality,
inference cost, and response latency** through measurable experiments.

------------------------------------------------------------------------

## 1. The Problem

Most AI applications use a fixed-model inference strategy. Every query
is sent to the same model, regardless of whether it asks a simple
factual question or requires complex reasoning.

This creates several problems:

-   Simple requests consume more computational resources than necessary.
-   Complex requests may receive unreliable answers from smaller models.
-   High-risk requests require additional verification.
-   Repeated queries may trigger unnecessary inference calls.
-   There is often no systematic way to measure the relationship between
    answer quality and inference cost.

NeuroRoute addresses these challenges through an adaptive inference
pipeline.

## 2. Our Approach

NeuroRoute evaluates each incoming query and selects an execution plan.

The system considers:

-   Query intent and complexity
-   Risk classification
-   Estimated model capability
-   Retrieval requirements
-   Verification requirements
-   Token and cost budgets
-   Confidence in the generated answer

The router can choose between different execution paths rather than
relying on a single fixed model.

> **Core principle:** Use the cheapest execution strategy that satisfies
> the required quality and safety constraints. Escalate when necessary,
> and abstain when the system cannot establish sufficient confidence.

## 3. System Architecture

``` text
                 User Query
                      |
                      v
              Semantic Cache
                      |
             Cache Hit / Miss
                      |
                      v
                 Analyzer
                      |
             Intent + Complexity
                      |
                      v
                Risk Classifier
                      |
                      v
                 AI Router
                      |
          Select Execution Strategy
                      |
          +-----------+-----------+
          |           |           |
          v           v           v
       Small       Medium        Large
       Model        Model        Model
          |           |           |
          +-----------+-----------+
                      |
                      v
              Retrieval / Tools
                      |
                      v
                 Verification
                      |
                      v
             Confidence Estimator
                      |
                      v
                 Quality Gate
                      |
             +--------+--------+
             |                 |
           Pass             Escalate
             |                 |
             v                 v
         Final Answer      Next Model Tier
             |                 |
             +--------+--------+
                      |
                      v
               Telemetry Store
                      |
                      v
                Transit Map UI
```

## 4. Core Components

### 4.1 Semantic Cache

The cache checks whether a sufficiently similar query has already been
answered.

-   Uses embedding-based similarity.
-   Avoids unnecessary model calls for reusable answers.
-   Records cache hits and misses.
-   Can reduce inference cost and response latency.

A similarity threshold is used to identify potential matches. Similarity
alone should not be treated as proof that two questions have identical
meaning; production use should also check intent, entities, context, and
freshness.

### 4.2 Query Analyzer

The analyzer identifies the characteristics of an incoming query.

It estimates:

-   Query intent
-   Complexity
-   Required capabilities
-   Whether external knowledge is needed
-   Whether verification is required

The initial implementation uses deterministic rules followed by a
lightweight model-based analysis. A JSON fallback is available if
structured model output cannot be parsed.

### 4.3 Risk Classifier

Queries are assigned risk levels before execution.

  Risk level   Execution policy
  ------------ -------------------------------------------------------------
  Low          Lightweight execution is permitted
  Medium       Additional verification may be required
  High         Stronger model and verifier required; abstain if unresolved

A risk lexicon provides a minimum risk level so that the analyzer cannot
silently downgrade requests identified by the safety rules.

Harmful requests are refused rather than routed through normal
inference.

### 4.4 Adaptive Model Router

The router selects an execution plan based on query intent, estimated
complexity, risk, and available budgets.

  Tier   Purpose
  ------ -----------------------------------------------------
  S      Lightweight model for simple requests
  M      Medium-capability model for moderate reasoning
  L      Large model for complex requests
  V      Independent verifier for checking generated answers

The router can escalate requests when the current execution path does
not satisfy the quality gate.

### 4.5 Execution Engine

The execution engine runs the selected inference plan.

It supports:

-   Asynchronous execution
-   Parallel verification tasks
-   Model escalation
-   Draft reuse during escalation
-   Token and cost tracking
-   Execution time measurement

The goal is to avoid repeating unnecessary work when a query requires a
stronger execution path.

### 4.6 Retrieval-Augmented Generation

For document-based questions, NeuroRoute can retrieve relevant passages
before generating an answer.

Initial configuration:

  Parameter                       Configuration
  -------------------- ------------------------
  PDF processing                        PyMuPDF
  Chunk size                         500 tokens
  Chunk overlap                       80 tokens
  Retrieval top-k                             5
  Minimum similarity                       0.25
  Embedding model        BAAI/bge-small-en-v1.5

The embedding interface also supports a hashed-ngram cosine fallback
when the embedding model is unavailable.

### 4.7 Verification Engine

The verification engine checks whether a generated answer is
sufficiently reliable.

**Hard verification**

-   Code execution and test cases
-   Numerical recomputation
-   Document evidence checks
-   Citation grounding

**Soft verification**

-   Self-consistency checks
-   Independent verifier model
-   Agreement between generated answers

Verification results are passed to the confidence estimator.

### 4.8 Confidence Calibration

NeuroRoute uses a calibration pipeline to estimate answer reliability.

The implemented approach combines:

-   Logistic Regression
-   Isotonic Regression

Calibration is important because raw model confidence should not
automatically be treated as the probability that an answer is correct.

The calibrated confidence estimate is used by the quality gate to decide
whether to accept, escalate, or abstain.

### 4.9 Quality Gate and Escalation

The quality gate compares the estimated confidence against a threshold
determined by the request's risk tier.

If the answer does not pass:

1.  The system evaluates whether another execution tier is available.
2.  It escalates the request.
3.  It reuses the existing draft where possible.
4.  It runs additional verification.
5.  It stops when the quality requirement is met or the execution budget
    is exhausted.

High-risk requests are not accepted solely because a model produces a
high confidence score.

### 4.10 Telemetry and Dashboard

NeuroRoute records execution information for evaluation.

The telemetry layer stores:

-   Query category
-   Selected model tier
-   Execution path
-   Token usage
-   Estimated inference cost
-   Response latency
-   Verification outcome
-   Escalation count
-   Cache status
-   Final confidence estimate

The Streamlit dashboard presents this information through a Transit Map
interface, helping users understand how queries move through the
inference pipeline.

------------------------------------------------------------------------

## 5. Technology Stack

  Layer                   Technology
  ----------------------- -------------------------------------------
  Programming language    Python
  Lightweight inference   Ollama
  Small language model    Qwen 2.5 1.5B
  Embeddings              BAAI/bge-small-en-v1.5
  PDF processing          PyMuPDF
  Retrieval               FAISS / compatible vector-store interface
  Calibration             Scikit-learn
  Backend                 Python / FastAPI
  Dashboard               Streamlit
  Telemetry               SQLite
  Containerization        Docker

The current benchmark configuration uses a local Qwen model for the
small tier. Medium, large, and verifier model configurations are defined
through the model registry and require valid provider credentials for
live execution.

## 6. Benchmarking and Evaluation

NeuroRoute is evaluated against five baseline strategies.

  Baseline     Description
  ------------ ---------------------------------------------------
  B1           Always use the small model
  B2           Always use the medium model
  B3           Always use the large model
  B4           Fixed RAG + medium model + verifier
  B5           Binary model router
  NeuroRoute   Adaptive routing with quality gate and escalation

### 6.1 Dataset

The initial benchmark contains 90 queries.

  Category                        Number of queries
  ----------------------------- -------------------
  General question answering                     20
  Mathematics                                    20
  Coding                                         20
  Document question answering                    20
  High-risk queries                              10
  **Total**                                  **90**

Dataset split using random seed 42:

  Split          Samples
  ------------ ---------
  Training            34
  Validation          17
  Testing             39
  **Total**       **90**

Vision evaluation was not included because a vision-language model was
not configured for the reported experiment.

### 6.2 Evaluation Metrics

The benchmark tracks:

-   Accuracy
-   Average inference cost
-   Expected Calibration Error (ECE)
-   Escalation rate
-   Cache hit rate
-   Token consumption
-   Response latency

Different grading methods are used depending on the query type,
including exact matching, regular expressions, numeric comparison, code
tests, document-answer checks, and rubric-based evaluation.

### 6.3 Initial Benchmark Results

**Reported test split: 39 samples.** Results below are from the initial
deterministic mock benchmark, not live multi-model inference.

  Strategy                   Accuracy   Avg. cost/query          ECE
  ----------------------- ----------- ----------------- ------------
  B1: Always S                  51.3%        \$0.000000       0.0128
  B2: Always M                  84.6%        \$0.000054       0.3462
  B3: Always L                  97.4%        \$0.000907       0.4744
  B4: Fixed RAG + M + V         82.1%        \$0.000092       0.1795
  B5: Binary Router             84.6%        \$0.000473       0.1538
  **NeuroRoute**            **59.0%**    **\$0.000024**   **0.4103**

Warm-cache NeuroRoute results:

  Metric                     Result
  -------------------- ------------
  Accuracy                    59.0%
  Average cost/query     \$0.000017
  Cache hit rate              69.2%

### 6.4 Result Interpretation

The initial mock benchmark demonstrates that the routing pipeline can
reduce estimated inference cost. However, its accuracy is substantially
lower than the stronger fixed-model baselines.

This means the current implementation has not yet demonstrated that it
can preserve answer quality while reducing inference cost.

The calibration results also indicate that confidence estimation needs
further improvement. In particular, the reported NeuroRoute ECE of
0.4103 is too high for a reliable quality-gating system.

These results are treated as an initial engineering baseline, not
evidence of production-level performance or superiority over fixed-model
strategies.

### 6.5 Ablation Study

The initial benchmark also tested the impact of individual components.

  Configuration            Accuracy
  ---------------------- ----------
  Full NeuroRoute             59.0%
  Without quality gate        66.7%
  Without risk floor          66.7%
  Without RAG                 71.8%
  Without verifier            59.0%
  Without cache               59.0%
  Without hedging             59.0%

The ablation results show that several components need further
investigation. Removing some components improved accuracy in this
experiment, suggesting that their current implementation or
configuration may be introducing errors.

------------------------------------------------------------------------

## 7. Important Experimental Limitation

**The reported benchmark used deterministic mock responses.**

At the time of the experiment:

-   A local Ollama instance was not configured for the benchmark run.
-   Hosted API credentials were not configured.
-   The benchmark used a deterministic mock inference client.
-   The reported costs are mock execution estimates, not verified
    provider billing.
-   Latency measurements do not represent a live production deployment.

Therefore, these results should not be interpreted as a real-world
comparison of Qwen, medium-tier, and large-tier model performance.

A live benchmark must be conducted with actual model endpoints, recorded
model versions, provider pricing, and repeatable test conditions before
making performance claims.

## 8. Running the Project

### Prerequisites

-   Python 3.10 or later
-   Git
-   Docker (optional)
-   Ollama (for local inference)
-   API credentials for hosted models (for live multi-model execution)

### Clone the repository

``` bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd NeuroRoute
```

### Create a virtual environment

``` bash
python -m venv .venv
```

Activate it:

**Windows**

``` bash
.venv\Scripts\activate
```

**Linux/macOS**

``` bash
source .venv/bin/activate
```

### Install dependencies

``` bash
pip install -r requirements.txt
```

### Configure environment variables

Create a `.env` file based on the provided environment template.

``` env
OLLAMA_BASE_URL=http://localhost:11434
SMALL_MODEL=qwen2.5:1.5b

MEDIUM_MODEL=
LARGE_MODEL=
VERIFIER_MODEL=

PROVIDER_API_KEY=
```

Do not commit API keys or other secrets to GitHub.

### Start local inference

Install and start Ollama, then pull the small model:

``` bash
ollama pull qwen2.5:1.5b
```

### Run the application

Use the actual entry-point commands configured in the repository. For
example:

``` bash
python app/main.py
```

If the dashboard is a separate Streamlit application:

``` bash
streamlit run app/dashboard.py
```

### Run the benchmark

The mock benchmark can be reproduced using:

``` bash
python benchmark/run_benchmark.py --mock
```

For live evaluation, use the non-mock execution mode supported by the
benchmark runner and configure all required model endpoints.

## 9. Project Structure

``` text
NeuroRoute/
│
├── app/
│   ├── analyzer.py
│   ├── router.py
│   ├── executor.py
│   ├── verifier.py
│   ├── confidence.py
│   ├── risk_classifier.py
│   ├── cache.py
│   ├── retrieval.py
│   └── main.py
│
├── benchmark/
│   ├── dataset/
│   ├── graders/
│   ├── run_benchmark.py
│   └── results/
│
├── config/
│   ├── model_registry.yaml
│   └── routing_config.yaml
│
├── dashboard/
│   └── app.py
│
├── tests/
│
├── requirements.txt
├── .env.example
├── Dockerfile
├── docker-compose.yml
└── README.md
```

*The structure above is a reference layout. Update it to match the
actual repository before publishing.*

## 10. Current Limitations

1.  **Small test set:** The test split contains only 39 queries, which
    is insufficient for strong generalization claims.
2.  **Mock inference:** The reported benchmark does not measure actual
    multi-model inference performance.
3.  **Calibration:** Confidence calibration needs additional training
    data and independent evaluation.
4.  **Vision support:** Vision-language model evaluation was not
    included.
5.  **Provider dependency:** Live multi-model routing requires
    configured model endpoints and credentials.
6.  **Latency variability:** Live API latency can vary with provider
    load, network conditions, and concurrency.
7.  **Risk evaluation:** High-risk request handling needs a larger
    dedicated safety evaluation set.

## 11. Future Work

The next development phase will focus on:

-   Running the complete pipeline with real model endpoints.
-   Expanding the benchmark to 200--300 or more test queries.
-   Evaluating performance separately across query categories.
-   Improving confidence calibration and quality-gate thresholds.
-   Introducing stronger semantic-cache validation.
-   Measuring quality at matched cost and cost at matched quality.
-   Adding a configured vision-language model.
-   Improving the risk classifier and abstention policy.
-   Comparing cold-cache and warm-cache performance.
-   Recording model versions, provider prices, and experiment
    configurations.

The primary target is to demonstrate that adaptive inference can reduce
cost without an unacceptable loss in answer quality.

## 12. Conclusion

NeuroRoute explores a different approach to AI inference: instead of
using the same model for every request, it dynamically selects an
execution strategy based on query requirements.

Its architecture combines semantic caching, query analysis, risk
classification, adaptive routing, retrieval, verification, confidence
calibration, and quality-based escalation.

The initial benchmark establishes a reproducible engineering baseline
and highlights areas requiring improvement. Live model evaluation and a
larger test set are necessary before drawing conclusions about the
system's real-world quality-cost advantage.

**NeuroRoute --- Route every query through the right amount of
intelligence.**

## 13. Project Information

  Field               Details
  ------------------- --------------------------------------
  Project             NeuroRoute
  Event               SNH'26
  Track               AI
  Problem statement   SNH-AI-02
  Developer           Rohit Gupta
  Institute           Birla Institute of Technology, Mesra
  Repository          Add GitHub URL
  Demo                Add deployed demo URL
