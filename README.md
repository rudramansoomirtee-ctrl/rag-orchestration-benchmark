# RAG Orchestration Benchmark

A controlled benchmark comparing four retrieval-augmented generation (RAG) orchestration
strategies — single-pass, iterative retrieval, parallel decomposition, and sequential
decomposition — crossed with two retrieval substrates (hybrid BM25+dense+rerank vs.
dense-only), across three language models and two multi-hop QA datasets. Built to
support a dissertation studying whether and when agentic orchestration improves
multi-hop RAG.

Every experiment runs against one frozen, containerised stack; every metric is
persisted to Postgres; every model call is traced. The `results/` folder in this
submission contains the run-level export (8,400 rows) and per-experiment summaries
from the final reported matrix.

## Repository structure

```
src/                    Application source (FastAPI service, CLI, evaluation runner)
├── systems/            The four orchestration strategies (A, B, F, F-seq)
├── retrieval/           Shared retrieval, fusion, and reranking pipeline
├── datasets/             Dataset ingest (MultiHop-RAG, MuSiQue)
├── evaluation/          Scoring metrics, statistics, the experiment runner
├── db/                  SQLAlchemy models + Alembic migrations
├── llm/                 Model-agnostic generation client (LiteLLM)
├── api/                 HTTP routes and the browser-based SPA
├── cli.py               Typer CLI — the primary way to run experiments
├── config.py            All tunable settings, env-overridable
├── trace.py             Opt-in glass-box event recorder (--trace / POST /api/ask {trace:true}),
│                        persisted to runs.trace_json for no-recompute inspection in the SPA
├── tracing.py           Phoenix/OpenTelemetry registration
└── main.py               FastAPI application entry point

infrastructure/          OpenSearch index configuration
docker-compose.yml       Four-service stack: OpenSearch, Postgres, Phoenix, API
Dockerfile               API service image
requirements.txt         Python dependencies

analysis/                Scripts that produced every reported number and figure
figures/                 Generated diagrams (Mermaid source + rendered PNG/SVG)
results/                 Run-level and per-experiment output from the final matrix
```

## The four systems

| System | Strategy | Retrieval calls | LLM calls |
|---|---|---|---|
| **A** | Single-pass | 1 | 1 |
| **B** | Iterative — a bounded reformulation loop; evidence accumulates across steps via rank fusion | 1–5 | 2 per step (route + act), collapsing to 1 on the final step |
| **F** | Parallel decomposition — split into sub-questions, retrieve for each concurrently, fuse | 1–5 | 1 decompose + 1 answer |
| **F-seq** | Sequential decomposition — resolve each sub-question in order, substituting prior answers into later retrieval queries | 1–5 | 1 decompose + 1 per hop + 1 answer |

Each strategy has a `-minus` counterpart (`A-minus`, `B-minus`, `F-minus`, `F-seq-minus`)
that swaps the hybrid retriever for dense-only nearest-neighbour search, holding
everything else constant. That gives an eight-system, 2×4 factorial: orchestration
strategy crossed with retrieval substrate quality.

All four strategies share one retrieval pipeline (`retrieval/retrieve.py`), one
rank-fusion function (`retrieval/retrieve.py::rrf_fuse`), one context-formatting
function, one answer prompt, and one model-agnostic generation client — so any
measured difference between them is attributable to orchestration logic, not to
incidental implementation drift.

## Running it

```bash
cp .env.example .env
# fill in AWS credentials (Bedrock) in .env

docker compose up -d
docker compose run --rm api python -m src.cli healthcheck

docker compose run --rm api python -m src.cli ingest-dataset multihop
docker compose run --rm api python -m src.cli ingest-dataset musique
docker compose run --rm api python -m src.cli index-corpus multihop
docker compose run --rm -e OPENSEARCH_INDEX=rag-chunks-musique api python -m src.cli index-corpus musique

docker compose run --rm api python -m src.cli run-experiment \
  --name my-run --systems A,B,F,F-seq --datasets multihop --sample 200 --seed 42

docker compose run --rm api python -m src.cli compute-metrics --experiment <id>
```

The SPA at `http://localhost:8000/` gives an interactive view over datasets and
experiment results. Phoenix at `http://localhost:6006/` shows per-query traces.

## Configuration

Every tunable parameter lives in `src/config.py` and is overridable by environment
variable. The settings that define the final reported matrix:

| Setting | Value | Meaning |
|---|---|---|
| `top_k` | 20 | Answer-context budget for single-pass systems |
| `fused_answer_top_k` | 20 | Answer-context budget after fusion, for B/F/F-seq — kept equal to `top_k` so the budget is uniform across all eight systems |
| `retrieval_pool` | 40 | First-stage candidate pool handed to the reranker |
| `max_agent_steps` | 5 | Hard cap on System B's reformulation loop |
| `rerank_provider` | `bedrock-cohere` | Cohere Rerank 3.5 via AWS Bedrock; falls back to a local cross-encoder on failure |
| `embedding_model` | `BAAI/llm-embedder` | 768-dimensional dense embeddings |

Every experiment persists its full configuration, the exact query sample, and the
git commit it ran at, so any reported number can be traced back to the run that
produced it.

## Scoring

Primary correctness metric is deterministic containment matching (`contains_match`),
matching the convention used by the MultiHop-RAG benchmark's own paper: a response
is correct if the normalised gold answer appears within it. Secondary metrics
(exact match, token-level F1, an LLM-judge rubric) are computed alongside it but are
not used for headline comparisons. Retrieval quality is scored with standard IR
measures — Hits@k, MRR@10, MAP@10, Recall@k — computed over the exact ranked context
each system's generator saw.

## Results

`results/runs_full.csv` is the complete run-level export: one row per (system,
model, dataset, query) combination, with every retrieval, answer, cost, and
behavioural measure precomputed. `results/runs_meta.json` carries the accompanying
experiment provenance and a column dictionary. The `exp*_by_type.json` files break
accuracy out by question type / hop count for each of the six final-matrix
experiments. `retrieval_eval_*.json` are standalone retrieval-quality probes,
independent of any generation system.

`analysis/` contains the scripts that consumed this data to produce every reported
number and figure, runnable directly against the live database inside the `api`
container. **`results/METHODOLOGY.md` explains, file by file, exactly how every
number in `results/` and every figure in `figures/` was aggregated — the precise
formula and source code behind each one.**

## Datasets

- **MultiHop-RAG** ([Tang & Yang, 2024](https://huggingface.co/datasets/yixuantt/MultiHopRAG)) — a news corpus with questions requiring evidence from multiple articles.
- **MuSiQue** ([Trivedi et al., 2022](https://huggingface.co/datasets/dgslibisey/MuSiQue)) — composed multi-hop questions with BM25-mined hard distractors, evaluated here in a pooled per-question retrieval setting.

Both are ingested via the Hugging Face `datasets` library on first run; no corpus
data is bundled with this submission.
