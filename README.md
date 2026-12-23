# Fraud Investigation Agents

A fraud model flags a card payment. LangGraph agents investigate it, find the relevant policy and write a report in which every statement cites its source. A person makes the final decision.

This is a personal project. All payments, customers and policies are synthetic. Nothing here comes from an employer.

![Analyst console showing a suspected account takeover](docs/console.png)

## How it works

```mermaid
flowchart LR
  A[Payment<br>API or Kafka] --> B[Point-in-time<br>features]
  B --> C[XGBoost score<br>+ SHAP]
  C -->|below threshold| Z[Allow]
  C -->|alert| D[Plan]
  subgraph LangGraph
    D --> E[Gather evidence]
    E --> F[Assess]
    F -->|need more| E
    F --> G[Find policy]
    G --> H[Write report]
    H --> I[Check report]
    I -->|problems| H
  end
  I --> J[Human decision]
  J --> K[Hash-chained<br>audit log]
```

- **Agents recommend, people decide.** The graph pauses for review and resumes after a restart. Only a senior analyst can block a card.
- **Reports are checked by code.** Unknown sources, invented numbers, added or dropped negation, unsupported wording and actions that policy forbids are all rejected.
- **A failing language model does not stop the work.** After two rejected drafts, or any provider error, deterministic rules finish the case.
- **Payment text is untrusted.** Merchant names that look like instructions are withheld from the model and flagged.
- **Training and serving share one feature class,** so live scores use the same logic as training.

## Results

Measured on synthetic data with a time-based split. The final numbers use a freshly generated dataset (seed 11) that was not used during development (seed 7). The negation check was added after a first look at that dataset, so treat the report-checker figures as development results. Reproduce everything with the build and evaluation commands under "Run it".

**Risk model**, test period of 14,636 payments with 140 frauds:

| Model | PR-AUC | Precision | Recall | Alerts |
|---|---|---|---|---|
| Logistic regression | 0.827 | 0.477 | 0.907 | 266 |
| XGBoost | **0.966** | **0.742** | **0.964** | **182** |

The threshold is chosen on validation data to maximise fraud dollars caught minus an assumed $12 review cost. Class weighting was compared and did not help on this dataset.

**Investigations**, all 182 alerts:

| Measure | Result |
|---|---|
| Correct fraud pattern on fraudulent payments | 89.6% |
| Genuine payments recognised as genuine | 17.0% (8 of 47) |
| Reports that pass every check | 100% |
| Scoring time, 95th percentile | about 1.5 ms |

**Policy search**, 33 questions over 34 sections:

| Method | Recall at 4 | MRR |
|---|---|---|
| Keyword (BM25) | 0.939 | 0.818 |
| Dense (local LSA vectors) | **0.970** | **0.934** |
| Hybrid | 0.939 | 0.833 |
| Hybrid with re-ranking | 0.939 | 0.833 |

Dense search is the default because it scored best. The library is small, so the recall gap is a single question.

**Report checker**: caught all 359 corrupted reports across six kinds of error and rejected none of 60 good reports. It caught none of 60 reports where one word was swapped, such as "under" for "over". The instruction filter caught 11 of 12 attacks.

## Limits

- These investigation results come from the built-in rules, not a language model. The model path is covered by tests with a fake model. Run the evaluation with your own provider before quoting results for it.
- The rules, policies, questions and data have the same author, so real-world results would be lower.
- Fraud that looks like ordinary shopping is missed: recall on that group is 0%.
- Most false alarms still look like fraud to the investigator. That is the main reason a person decides.
- Customer state is in memory and cases are in SQLite, so run one replica. Use Redis and PostgreSQL to scale out.
- The audit chain shows edits to past entries. Removing the newest entries needs an external copy to detect.
- The Docker, Kafka, Kubernetes and Terraform files have been syntax-checked but not deployed.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python -m fraudops.pipeline build     # create data and train, under a minute
python -m evals.run --gate            # evaluate and enforce minimum quality

cp .env.example .env
uvicorn --factory fraudops.api:create_app
```

In a second terminal, send sample payments:

```bash
python scripts/demo.py
```

Open http://localhost:8000 and enter `demo-senior` as the key.

**Use a language model:** set `FRAUDOPS_LLM_PROVIDER` in `.env` to `openai` (OpenAI, Groq, vLLM and similar) or `bedrock`, and set `FRAUDOPS_LLM_MODEL`. Bedrock also needs `pip install -e ".[bedrock]"`.

**Track experiments:** run `pip install -e ".[tracking]"` and set `MLFLOW_TRACKING_URI` before the build.

**Run the full stack** with Kafka, Prometheus and Grafana: `docker compose up --build`.

## Layout

| Path | Contents |
|---|---|
| `src/fraudops/features.py`, `scoring.py` | Features, training, threshold, SHAP |
| `src/fraudops/agents/` | Graph, tools, prompts, report checks |
| `src/fraudops/retrieval.py` | Policy search and access filter |
| `src/fraudops/service.py`, `store.py` | Case workflow, storage, audit log |
| `src/fraudops/api.py`, `stream.py` | API, console, Kafka consumer |
| `evals/` | Test questions, attacks, quality gate |
| `deploy/` | Kubernetes, Terraform, Prometheus, Grafana |
