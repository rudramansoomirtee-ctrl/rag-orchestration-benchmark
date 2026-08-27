"""Export the full 8,400-run matrix at run level, for external analysis and figures.

Emits two files:
  runs_full.csv   — one row per run, all per-run metrics precomputed
  runs_meta.json  — experiment provenance + column dictionary + query manifest

Every IR measure is computed here with the repo's own scorers so the CSV reconciles
with Chapter 4 exactly. Columns needed for the four analyses requested:
  difference intervals  -> query_id (pairing key), is_correct, system, model, dataset
  reranker sensitivity  -> substrate, orchestration (factor split of `system`)
  null-excluded table   -> question_type, has_gold
  cluster correlation   -> query_id (cluster unit), hop_count
"""
import csv
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, "/app")
import psycopg
from src.evaluation.metrics import (
    _article_id, precision_at_k, recall_at_k, reciprocal_rank_at_k,
    average_precision_at_k, hit_at_k, token_f1, exact_match,
)

EXPERIMENTS = {
    50: ("MuSiQue", "DeepSeek-V3"), 51: ("MuSiQue", "Qwen3"), 53: ("MuSiQue", "Nova-Lite"),
    54: ("MultiHop", "DeepSeek-V3"), 56: ("MultiHop", "Qwen3"), 57: ("MultiHop", "Nova-Lite"),
}
SUBSTRATE = {False: "hybrid", True: "dense"}
ORCH = {"A": "single-pass", "B": "iterative",
        "F": "parallel-decomp", "F-seq": "sequential-decomp"}
MAX_STEPS = 5
OUT = "/data/results"
DSN = os.environ["DATABASE_URL"].replace("postgresql+psycopg://", "postgresql://")

os.makedirs(OUT, exist_ok=True)

FIELDS = [
    "run_id", "experiment_id", "dataset", "model", "system", "orchestration", "substrate",
    "query_id", "question_type", "hop_count", "n_gold",
    "is_correct", "token_f1", "exact_match", "failed",
    "hits_at_4", "hits_at_10", "mrr_at_10", "map_at_10",
    "precision_at_5", "recall_at_5", "recall_at_10", "recall_at_20",
    "complete_gold_in_context", "any_gold_in_context", "complete_gold_in_union",
    "n_context_chunks", "n_union_chunks",
    "n_steps", "terminated", "tokens_in", "tokens_out", "tokens_total",
    "cost_usd", "latency_ms",
]

rows = []
with psycopg.connect(DSN) as conn, conn.cursor() as cur:
    cur.execute("""
        SELECT r.id, r.experiment_id, r.system, r.query_id, r.is_correct, r.answer,
               r.retrieved_chunk_ids, r.all_retrieved_chunk_ids, r.n_steps,
               r.tokens_in, r.tokens_out, r.cost_usd, r.latency_ms,
               q.relevant_chunk_ids, q.ground_truth, q.metadata
        FROM runs r JOIN queries q ON q.id = r.query_id
        WHERE r.experiment_id = ANY(%s)
        ORDER BY r.experiment_id, r.system, r.query_id
    """, (list(EXPERIMENTS),))
    for (rid, eid, sysname, qid, corr, ans, ret, allret, steps, ti, to, cost, lat,
         rel, gt, meta) in cur.fetchall():
        ds, model = EXPERIMENTS[eid]
        ret, rel, meta = ret or [], rel or [], meta or {}
        is_minus = sysname.endswith("-minus")
        base = sysname[:-6] if is_minus else sysname
        gold = {_article_id(g) for g in rel}
        ctx = {_article_id(c) for c in ret}
        uni = {_article_id(c) for c in (allret or [])} | ctx
        golds = [gt] + [a for a in (meta.get("answer_aliases") or []) if a]
        pred = ans or ""
        qtype = meta.get("question_type")
        hop = meta.get("hop")
        if hop is None and qtype and qtype.endswith("hop"):
            hop = qtype.replace("hop", "")
        rows.append({
            "run_id": rid, "experiment_id": eid, "dataset": ds, "model": model,
            "system": sysname, "orchestration": ORCH.get(base, base),
            "substrate": SUBSTRATE[is_minus],
            "query_id": qid, "question_type": qtype, "hop_count": hop, "n_gold": len(gold),
            "is_correct": int(bool(corr)),
            "token_f1": round(max((token_f1(pred, g) for g in golds), default=0.0), 6) if pred else 0.0,
            "exact_match": int(max((exact_match(pred, g) for g in golds), default=False)) if pred else 0,
            "failed": int(ans is None),
            "hits_at_4": hit_at_k(ret, rel, 4), "hits_at_10": hit_at_k(ret, rel, 10),
            "mrr_at_10": round(reciprocal_rank_at_k(ret, rel, 10), 6),
            "map_at_10": round(average_precision_at_k(ret, rel, 10), 6),
            "precision_at_5": round(precision_at_k(ret, rel, 5), 6),
            "recall_at_5": round(recall_at_k(ret, rel, 5), 6),
            "recall_at_10": round(recall_at_k(ret, rel, 10), 6),
            "recall_at_20": round(recall_at_k(ret, rel, 20), 6),
            "complete_gold_in_context": int(bool(gold) and gold <= ctx),
            "any_gold_in_context": int(bool(gold & ctx)),
            "complete_gold_in_union": int(bool(gold) and gold <= uni),
            "n_context_chunks": len(ret), "n_union_chunks": len(set(allret or []) | set(ret)),
            "n_steps": steps, "terminated": ("self" if (steps or 0) < MAX_STEPS else "budget-forced")
            if base == "B" else "n/a",
            "tokens_in": ti, "tokens_out": to, "tokens_total": (ti or 0) + (to or 0),
            "cost_usd": float(cost or 0), "latency_ms": lat,
        })

with open(f"{OUT}/runs_full.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=FIELDS)
    w.writeheader()
    w.writerows(rows)

# ---- provenance + manifest ----
with psycopg.connect(DSN) as conn, conn.cursor() as cur:
    cur.execute("SELECT id, name, config_json, started_at, finished_at FROM experiments "
                "WHERE id = ANY(%s) ORDER BY id", (list(EXPERIMENTS),))
    exps = [{"id": i, "name": n, "config": c,
             "started_at": str(s), "finished_at": str(fi)}
            for i, n, c, s, fi in cur.fetchall()]
    cur.execute("""
        SELECT DISTINCT q.id, q.dataset, q.external_id, q.query_text, q.ground_truth,
               q.metadata->>'question_type', jsonb_array_length(q.relevant_chunk_ids)
        FROM queries q JOIN runs r ON r.query_id = q.id
        WHERE r.experiment_id = ANY(%s) ORDER BY q.id
    """, (list(EXPERIMENTS),))
    queries = [{"query_id": i, "dataset": d, "external_id": e, "query_text": t,
                "ground_truth": g, "question_type": qt, "n_gold": ng}
               for i, d, e, t, g, qt, ng in cur.fetchall()]

by_ds = defaultdict(set)
for r in rows:
    by_ds[r["dataset"]].add(r["query_id"])

meta = {
    "n_runs": len(rows),
    "experiments": exps,
    "queries_per_dataset": {k: len(v) for k, v in by_ds.items()},
    "pairing_key": ["dataset", "model", "query_id"],
    "factor_split": {
        "orchestration": sorted(ORCH.values()),
        "substrate": ["hybrid", "dense"],
        "note": "system = orchestration x substrate; '-minus' suffix denotes dense-kNN-only "
                "(no BM25, no RRF, no reranker). The hybrid arm bundles all three.",
    },
    "analysis_notes": {
        "difference_intervals": "Pair on (dataset, model, query_id); every system has a row "
                                "for every query, so paired differences are exact.",
        "null_excluded": "MultiHop question_type == 'null_query' has no gold by construction "
                         "(n_gold = 0); exclude for any retrieval-conditioned analysis.",
        "cluster_correlation": "query_id is the natural cluster unit — 8 systems x 3 models "
                               "observe the same query, so residuals are correlated within it.",
        "reranker_sensitivity": "CAUTION: no run isolates BM25+RRF from reranking. The "
                                "hybrid-vs-dense contrast bundles lexical channel, rank fusion "
                                "and cross-encoder rerank. See section 4.12 probe.",
        "single_pass_union": "For single-pass systems all_retrieved falls back to the delivered "
                             "context, so n_union_chunks == n_context_chunks by construction; "
                             "their zero eviction is definitional, not a result.",
    },
    "columns": {c: d for c, d in [
        ("is_correct", "primary metric: alias-aware containment, 0/1"),
        ("token_f1", "SQuAD-style token overlap F1, 0..1"),
        ("complete_gold_in_context", "all gold articles present in the delivered top-20"),
        ("complete_gold_in_union", "all gold present anywhere retrieved during the run"),
        ("terminated", "iterative only: 'self' (n_steps<5) or 'budget-forced' (n_steps=5)"),
        ("recall_at_20", "recall over the entire delivered context (context is always 20)"),
    ]},
    "queries": queries,
}
with open(f"{OUT}/runs_meta.json", "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2, default=str)

print(f"runs_full.csv   {len(rows)} rows x {len(FIELDS)} cols")
print(f"runs_meta.json  {len(exps)} experiments, {len(queries)} unique queries")
for ds, q in sorted(by_ds.items()):
    print(f"  {ds}: {len(q)} queries")
