# How every file in this folder was produced

This folder contains four kinds of output, in increasing order of aggregation.
Each is described below with the exact code that produced it, so any number can
be traced back to a formula and a source column rather than taken on faith.

```
runs_full.csv        one row per (system, model, dataset, query) — the base data
experiments.csv       one row per experiment — provenance for the six IDs below
metrics.csv           one row per (system, dataset) per experiment — the headline table
exp*_by_type.json     one row per (system, question type) per experiment — the breakdown table
retrieval_eval_*.json  one row per dataset — a retriever-only probe, independent of any system
```

Six experiments make up the reported matrix. Their IDs, models, and exact git
commit are recorded in `experiments.csv`:

| ID | Dataset | Model | n | Commit |
|---|---|---|---|---|
| 50 | MuSiQue | DeepSeek-V3 | 150 | `12f2a49` |
| 51 | MuSiQue | Qwen3-32B | 150 | `12f2a49` |
| 53 | MuSiQue | Nova Lite | 150 | `ec457dc` |
| 54 | MultiHop-RAG | DeepSeek-V3 | 200 | `ec457dc` |
| 56 | MultiHop-RAG | Qwen3-32B | 200 | `d03dd3b` |
| 57 | MultiHop-RAG | Nova Lite | 200 | `d03dd3b` |

The three commits differ only in resume-logic and documentation between runs —
none of them touch retrieval, scoring, or generation code, so the eight systems'
behaviour is identical across all six experiments. Each experiment's query sample
is a seeded stratified draw (seed 42) recorded query-by-query in the database;
`runs_full.csv` already carries the resolved `query_id` for every row, so the
exact sample is reconstructable without re-running the sampler.

## 1. `runs_full.csv` — the base data

One row per system per query per experiment: 8 systems × 350 unique queries ×
3 models = up to 8,400 rows (8,399 successful answers, one recorded failure —
see below). Every column is computed directly from the stored run record using
the scoring functions in `src/evaluation/metrics.py`, not re-derived or
estimated. The full column list and their exact definitions are in
`runs_meta.json`; the ones worth knowing:

- **`is_correct`** — the primary correctness metric, `answer_match` for MuSiQue
  (alias-aware, bidirectional containment against the gold answer and its
  recorded aliases) or `contains_match` for MultiHop-RAG (normalised gold ⊆
  normalised prediction). This matches the scoring convention of the
  MultiHop-RAG paper itself (Tang & Yang, 2024), whose gold answers are short
  factoids scored by presence in the response, not exact string equality.
- **`hits_at_4` / `hits_at_10` / `mrr_at_10` / `map_at_10` / `precision_at_5` /
  `recall_at_5` / `recall_at_10` / `recall_at_20`** — standard IR measures,
  computed against `retrieved_chunk_ids` (the exact ranked context the
  generator was shown), with passage IDs mapped back to their parent article
  before scoring MultiHop-RAG (`_article_id` in `metrics.py`), since that
  dataset's gold is URL-keyed but chunks are ~256-token passages.
- **`complete_gold_in_context`** — whether every gold-relevant chunk for that
  query is present in the delivered top-20 context; **`complete_gold_in_union`**
  — the same test against everything retrieved across the whole run, before
  the answer-context budget truncates it. The gap between these two columns is
  what gets discarded by the 20-chunk budget on multi-step systems.
- **`terminated`** — for System B only, `self` if it stopped voluntarily
  (`n_steps < 5`) or `budget-forced` if it exhausted its step cap; `n/a` for
  the other three systems, which have no comparable stopping decision.
- **`cost_usd`** — the literal billed cost of every model call in that run, read
  from the LiteLLM response's `response_cost` field (falling back to
  `litellm.cost_per_token` against recorded token counts if the provider
  doesn't return it directly). Does **not** include Cohere Rerank cost, which
  Bedrock meters separately and this project never captured per-call.

The one row with `failed = 1` (system A, MultiHop-RAG, Nova Lite, the 175th
question) recorded a transient upstream `BedrockException` — confirmed
non-deterministic by direct reproduction: identical code, identical query,
identical model, run again outside the experiment record, succeeded. It counts
as incorrect in every reported accuracy figure (`answer IS NULL` is scored as
wrong, not excluded — a crash is a wrong answer, not a missing data point).

## 2. `metrics.csv` — the headline aggregate table

One row per (system, dataset) per experiment: 8 systems × 6 experiments = 48
rows, exactly matching what's exported here. This is the literal output of
`compute-metrics`, reproduced from `src/cli.py`:

```python
p   = mean(precision_at_k(retrieved, relevant, k=5) for each run)
rec = mean(recall_at_k(retrieved, relevant, k=5)    for each run)
acc = count(is_correct) / n
exact = mean(exact_match(answer, ground_truth))
token_f1 = mean(token_f1(answer, ground_truth))
crag_score = mean(CRAG_SCORE[judge_label] for judged runs only)   # secondary, opt-in
avg_trajectory_length = mean(n_steps)
pct_failed = count(answer IS NULL) / n
total_cost_usd = sum(cost_usd)
cost_per_correct = total_cost_usd / count(is_correct)
```

`precision_at_5` / `recall_at_5` are pinned to k=5 explicitly in this table —
they are **not** the k=20 recall figures in `runs_full.csv`'s `recall_at_20`
column, which measures something different (coverage of the full answer
budget, not a fixed top-5 cutoff). Both are legitimate, they answer different
questions, and neither one is derived from the other.

`crag_score` is a secondary, opt-in LLM-as-judge metric (CRAG rubric:
perfect/acceptable/missing/incorrect → 1/0.5/0/−1) computed only over rows an
independent judge model has labelled; it is empty here because the judge pass
was not run against the final matrix. `avg_faithfulness` / `pct_flagged`
(HHEM hallucination scoring) are likewise unpopulated — that subsystem was
descoped from the study and is out of scope for the reported results, noted
here rather than left unexplained.

## 3. `exp*_by_type.json` — accuracy broken out by question type / hop count

Same source rows as `metrics.csv`, grouped one level finer: by (system,
question type) instead of just (system, dataset). Produced by
`metrics-by-type` in `src/cli.py`, using the identical per-row scoring
functions and the identical mean-aggregation as above — the only difference is
the `GROUP BY` key. For MultiHop-RAG the question type is one of
`comparison` / `inference` / `temporal` / `null` (read from each query's
stored metadata); for MuSiQue it's hop count (`2hop` / `3hop` / `4hop`, the
length of the gold decomposition recorded at ingest time).

## 4. `retrieval_eval_*.json` — a standalone retriever probe

This is the one artifact in this folder that is **not** aggregated from stored
run data. `retrieval-eval` (`src/cli.py`) runs the shared `retrieve()` pipeline
fresh against every query in a dataset's evaluation split, independent of any
of the eight systems or any experiment — it exists purely to answer "how good
is the retriever on its own," in the style of Table 5 of the MultiHop-RAG
paper. Each dataset's row is a mean of `MRR@k`, `MAP@k`, `Hits@4`, `Hits@k`,
and `Recall@k` over every query with recorded gold chunks. Because it re-runs
retrieval rather than reading a stored answer, its numbers will drift slightly
between runs if the underlying index or reranker changes; the copies here were
captured against the same frozen index and configuration as the final matrix.

## Figures

`figures/3.1`–`3.8` are structural diagrams (system architecture, the four
orchestration strategies' control flow, the reproducible pipeline) — Mermaid
source plus rendered output, no data aggregation involved; they document
design, not results.

`figures/4.1`–`4.7` are results plots. Their underlying numbers were
**transcribed by hand from the verified tables above** (each script's own
docstring names its exact source table) and are written as literal arrays
inside the plotting script itself — they do not re-query the database at plot
time. This means every figure script here is fully self-contained and will
reproduce its exact plot with only `matplotlib` installed, but it also means
regenerating a figure after a data change means re-transcribing the new
numbers into the script, not just re-running it. Each script's docstring
states precisely which table its numbers came from and flags any known gap in
that source (e.g. `make_figure_4_4.py` notes explicitly that only two of four
MultiHop-RAG question types had a usable data pair at the time it was
written).

## Reproducing any of this from scratch

Every command above is a single CLI call against the running stack — see the
top-level `README.md` for how to bring it up. `compute-metrics` and
`metrics-by-type` are idempotent (upsert on `(experiment, system, dataset)` /
regenerate the JSON file outright), so re-running them against the same
database reproduces `metrics.csv` and the `exp*_by_type.json` files exactly.
`runs_full.csv` and `experiments.csv` were produced by
`analysis/export_run_level.py`, which performs no aggregation of its own — it
applies the same per-row scoring functions used everywhere else in this
document and writes one row per run, unmodified.
