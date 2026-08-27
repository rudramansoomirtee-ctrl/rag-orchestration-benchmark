"""Would MORE steps have converged? Decompose B's failures at the budget bound.

For each B run we have two evidence sets:
  ctx   = retrieved_chunk_ids      -> the top-20 that actually reached the generator
  union = all_retrieved_chunk_ids  -> everything retrieved across all iterations

That splits every failure into three mutually exclusive causes:
  SEARCH   : gold never found in the union      -> more steps MIGHT help
  BUDGET   : gold in union but evicted from ctx -> more steps CANNOT help (budget-bound)
  GENERATE : gold in ctx, still wrong           -> more steps CANNOT help (generator-bound)

Also reports marginal evidence gain per step to see whether search had plateaued.
"""
import os
import sys
from collections import defaultdict

sys.path.insert(0, "/app")
import psycopg
from src.evaluation.metrics import _article_id

EXPERIMENTS = {
    50: ("musique", "DeepSeek-V3"), 51: ("musique", "Qwen3"), 53: ("musique", "Nova-Lite"),
    54: ("multihop", "DeepSeek-V3"), 56: ("multihop", "Qwen3"), 57: ("multihop", "Nova-Lite"),
}
MODELS = ("DeepSeek-V3", "Qwen3", "Nova-Lite")
DSN = os.environ["DATABASE_URL"].replace("postgresql+psycopg://", "postgresql://")


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


with psycopg.connect(DSN) as conn, conn.cursor() as cur:
    cur.execute("""
        SELECT r.experiment_id, r.system, r.query_id, r.is_correct, r.n_steps,
               r.retrieved_chunk_ids, r.all_retrieved_chunk_ids,
               q.relevant_chunk_ids, q.metadata->>'question_type' AS qtype
        FROM runs r JOIN queries q ON q.id = r.query_id
        WHERE r.experiment_id = ANY(%s) AND r.system = 'B'
    """, (list(EXPERIMENTS),))
    rows = []
    for eid, s, qid, corr, steps, ret, allret, rel, qt in cur.fetchall():
        ds, model = EXPERIMENTS[eid]
        gold = {_article_id(g) for g in (rel or [])}
        ctx = {_article_id(c) for c in (ret or [])}
        uni = {_article_id(c) for c in (allret or [])} | ctx
        if not gold or (ds == "multihop" and qt == "null_query"):
            continue
        rows.append(dict(ds=ds, model=model, correct=bool(corr), steps=steps or 0,
                         in_ctx=gold <= ctx, in_union=gold <= uni,
                         part_union=bool(gold & uni), n_gold=len(gold)))

print("=" * 118)
print("TABLE 1 — FAILURE ATTRIBUTION FOR B, SPLIT BY TERMINATION (null_query excluded)")
print("  SEARCH   = complete gold never assembled in the union  -> more steps MIGHT help")
print("  BUDGET   = gold was in the union but evicted from top-20 -> more steps CANNOT help")
print("  GENERATE = gold reached the generator, still wrong       -> more steps CANNOT help")
print("=" * 118)
print(f"{'dataset':9} {'model':12} {'termination':12} {'n':>4} {'errors':>7} | "
      f"{'SEARCH':>8} {'BUDGET':>8} {'GENERATE':>9} | {'%fixable':>9}")
print("-" * 118)
for ds in ("musique", "multihop"):
    for model in MODELS:
        for label, pred in (("self (<5)", lambda r: r["steps"] < 5),
                            ("forced (=5)", lambda r: r["steps"] >= 5)):
            rs = [r for r in rows if r["ds"] == ds and r["model"] == model and pred(r)]
            if not rs:
                continue
            errs = [r for r in rs if not r["correct"]]
            if not errs:
                continue
            search = sum(1 for r in errs if not r["in_union"])
            budget = sum(1 for r in errs if r["in_union"] and not r["in_ctx"])
            gen = sum(1 for r in errs if r["in_ctx"])
            print(f"{ds:9} {model:12} {label:12} {len(rs):4d} {len(errs):7d} | "
                  f"{search/len(errs):7.1%} {budget/len(errs):8.1%} {gen/len(errs):9.1%} | "
                  f"{search/len(errs):8.1%}")
        print()

print("=" * 118)
print("TABLE 2 — EVIDENCE FOUND vs EVIDENCE DELIVERED (the 20-slot answer budget tax)")
print("  cCeil = complete gold present in the UNION | cGold = present in the ANSWER CONTEXT")
print("=" * 118)
print(f"{'dataset':9} {'model':12} {'termination':12} {'n':>4} {'cCeil':>7} {'cGold':>7} "
      f"{'evicted':>8} {'acc':>7}")
print("-" * 118)
for ds in ("musique", "multihop"):
    for model in MODELS:
        for label, pred in (("self (<5)", lambda r: r["steps"] < 5),
                            ("forced (=5)", lambda r: r["steps"] >= 5)):
            rs = [r for r in rows if r["ds"] == ds and r["model"] == model and pred(r)]
            if not rs:
                continue
            cc, cg = mean([r["in_union"] for r in rs]), mean([r["in_ctx"] for r in rs])
            print(f"{ds:9} {model:12} {label:12} {len(rs):4d} {cc:7.3f} {cg:7.3f} "
                  f"{cc-cg:+8.3f} {mean([r['correct'] for r in rs]):7.3f}")
        print()

print("=" * 118)
print("TABLE 3 — SELF-STOP PRECISION: when B stops early, is it right? (answers the")
print("  'did self-stopping resolve the ambiguity' question)")
print("=" * 118)
print(f"{'dataset':9} {'model':12} {'stop@':6} {'n':>4} {'acc':>7} {'cGold':>7} "
      f"{'err w/ gold':>12} {'err no gold':>12}")
print("-" * 118)
for ds in ("musique", "multihop"):
    for model in MODELS:
        for k in (1, 2, 3, 4, 5):
            rs = [r for r in rows if r["ds"] == ds and r["model"] == model and r["steps"] == k]
            if not rs:
                continue
            errs = [r for r in rs if not r["correct"]]
            ewg = mean([r["in_ctx"] for r in errs]) if errs else float("nan")
            print(f"{ds:9} {model:12} {k:<6d} {len(rs):4d} {mean([r['correct'] for r in rs]):7.3f} "
                  f"{mean([r['in_ctx'] for r in rs]):7.3f} {ewg:12.3f} "
                  f"{1-ewg if errs else float('nan'):12.3f}")
        print()
