"""Forecast System B at max_agent_steps=2 from the existing k=5 runs — no new runs.

Logic: B's trajectory under k=2 is IDENTICAL to k=5 for any query that already terminated
at n_steps <= 2 (it answered voluntarily before the budget bound). Only n_steps >= 3 queries
change: under k=2 they answer at step 2 from two retrievals of accumulated evidence instead
of continuing. So k=2 accuracy is bounded:

  LOWER  : truncated queries score like A (1 retrieval)  -- pessimistic, ignores the 2nd retrieval
  UPPER  : truncated queries score like B@5 (5 retrievals) -- optimistic, assumes no evidence loss
  and if eviction is real, k=2 could EXCEED the upper bound.

Also tests the eviction hypothesis (does accumulating iterations LOSE gold that A had?) and
prices the run from observed per-step token costs.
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
               r.tokens_in, r.tokens_out, r.cost_usd, r.latency_ms,
               r.retrieved_chunk_ids, q.relevant_chunk_ids
        FROM runs r JOIN queries q ON q.id = r.query_id
        WHERE r.experiment_id = ANY(%s) AND r.system IN ('A','B')
    """, (list(EXPERIMENTS),))
    d = defaultdict(dict)
    for eid, s, qid, corr, steps, ti, to, cost, lat, ret, rel in cur.fetchall():
        ds, model = EXPERIMENTS[eid]
        gold = {_article_id(g) for g in (rel or [])}
        ctx = {_article_id(c) for c in (ret or [])}
        d[(ds, model, s)][qid] = dict(
            correct=bool(corr), steps=steps or 0, tok=(ti or 0) + (to or 0),
            cost=float(cost or 0), lat=lat or 0,
            complete=bool(gold) and gold <= ctx)

print("=" * 122)
print("TABLE 1 — EVICTION TEST: does B LOSE gold that A had, and does it worsen with more steps?")
print("  B cGold vs A cGold on the SAME queries, bucketed by B's n_steps")
print("=" * 122)
print(f"{'dataset':9} {'model':12} {'B steps':8} {'n':>4} {'B cGold':>8} {'A cGold':>8} {'diff':>7} "
      f"{'B acc':>7} {'A acc':>7} {'lost gold':>10}")
print("-" * 122)
for ds in ("musique", "multihop"):
    for model in MODELS:
        A, B = d[(ds, model, "A")], d[(ds, model, "B")]
        keys = set(A) & set(B)
        for lo, hi, label in ((1, 1, "1"), (2, 2, "2"), (3, 4, "3-4"), (5, 5, "5")):
            qs = [q for q in keys if lo <= B[q]["steps"] <= hi]
            if not qs:
                continue
            lost = sum(1 for q in qs if A[q]["complete"] and not B[q]["complete"])
            print(f"{ds:9} {model:12} {label:8} {len(qs):4d} "
                  f"{mean([B[q]['complete'] for q in qs]):8.3f} "
                  f"{mean([A[q]['complete'] for q in qs]):8.3f} "
                  f"{mean([B[q]['complete'] for q in qs]) - mean([A[q]['complete'] for q in qs]):+7.3f} "
                  f"{mean([B[q]['correct'] for q in qs]):7.3f} "
                  f"{mean([A[q]['correct'] for q in qs]):7.3f} {lost:10d}")
        print()

print("=" * 122)
print("TABLE 2 — k=2 FORECAST: what fraction of B's runs are already unaffected by the cap?")
print("=" * 122)
print(f"{'dataset':9} {'model':12} {'n':>4} {'<=2 steps':>10} {'%unchanged':>11} {'acc(<=2)':>9} "
      f"{'>=3 steps':>10} {'accB@5(>=3)':>12} {'accA(>=3)':>10}")
print("-" * 122)
fc = {}
for ds in ("musique", "multihop"):
    for model in MODELS:
        A, B = d[(ds, model, "A")], d[(ds, model, "B")]
        keys = set(A) & set(B)
        keep = [q for q in keys if B[q]["steps"] <= 2]
        trunc = [q for q in keys if B[q]["steps"] >= 3]
        fc[(ds, model)] = (keys, keep, trunc, A, B)
        print(f"{ds:9} {model:12} {len(keys):4d} {len(keep):10d} {len(keep)/len(keys)*100:10.1f}% "
              f"{mean([B[q]['correct'] for q in keep]):9.3f} {len(trunc):10d} "
              f"{mean([B[q]['correct'] for q in trunc]):12.3f} "
              f"{mean([A[q]['correct'] for q in trunc]):10.3f}")
    print()

print("=" * 122)
print("TABLE 3 — FORECAST BOUNDS for B@k=2 accuracy vs A and B@k=5")
print("  LOWER: truncated queries perform like A | UPPER: like B@5 (no evidence lost by stopping)")
print("=" * 122)
print(f"{'dataset':9} {'model':12} {'accA':>6} {'accB@5':>7} | {'B@2 lower':>10} {'B@2 upper':>10} | "
      f"{'vs A (lo)':>10} {'vs A (hi)':>10}")
print("-" * 122)
for ds in ("musique", "multihop"):
    for model in MODELS:
        keys, keep, trunc, A, B = fc[(ds, model)]
        n = len(keys)
        base = sum(B[q]["correct"] for q in keep)
        lo = (base + sum(A[q]["correct"] for q in trunc)) / n
        hi = (base + sum(B[q]["correct"] for q in trunc)) / n
        accA = mean([A[q]["correct"] for q in keys])
        accB = mean([B[q]["correct"] for q in keys])
        print(f"{ds:9} {model:12} {accA:6.3f} {accB:7.3f} | {lo:10.3f} {hi:10.3f} | "
              f"{lo-accA:+10.3f} {hi-accA:+10.3f}")
    print()

print("=" * 122)
print("TABLE 4 — COST FORECAST (per-query observed cost at each step count -> k=2 estimate)")
print("=" * 122)
print(f"{'dataset':9} {'model':12} {'cost@1':>8} {'cost@2':>8} {'costB@5':>9} {'costA':>8} | "
      f"{'est k=2':>8} {'vs B@5':>8} {'vs A':>7} {'tok k=2':>9} {'tokB@5':>8}")
print("-" * 122)
for ds in ("musique", "multihop"):
    for model in MODELS:
        keys, keep, trunc, A, B = fc[(ds, model)]
        at1 = [B[q] for q in keys if B[q]["steps"] == 1]
        at2 = [B[q] for q in keys if B[q]["steps"] == 2]
        c1 = mean([x["cost"] for x in at1]) if at1 else float("nan")
        c2 = mean([x["cost"] for x in at2]) if at2 else float("nan")
        t2 = mean([x["tok"] for x in at2]) if at2 else float("nan")
        costB = mean([B[q]["cost"] for q in keys])
        costA = mean([A[q]["cost"] for q in keys])
        tokB = mean([B[q]["tok"] for q in keys])
        # k=2: queries that stopped at 1 keep their cost; everything else costs a 2-step run
        n1 = len(at1)
        est = (c1 * n1 + c2 * (len(keys) - n1)) / len(keys)
        estt = (mean([x["tok"] for x in at1]) * n1 + t2 * (len(keys) - n1)) / len(keys)
        print(f"{ds:9} {model:12} {c1:8.5f} {c2:8.5f} {costB:9.5f} {costA:8.5f} | "
              f"{est:8.5f} {est/costB:7.2f}x {est/costA:6.2f}x {estt:9.0f} {tokB:8.0f}")
    print()

print("=" * 122)
print("TABLE 5 — WHAT THE FULL k=2 EXPERIMENT WOULD COST TO RUN (LLM spend only)")
print("=" * 122)
tot5 = tot2 = 0.0
for ds in ("musique", "multihop"):
    for model in MODELS:
        keys, keep, trunc, A, B = fc[(ds, model)]
        at1 = [B[q] for q in keys if B[q]["steps"] == 1]
        at2 = [B[q] for q in keys if B[q]["steps"] == 2]
        c1 = mean([x["cost"] for x in at1]) if at1 else 0.0
        c2 = mean([x["cost"] for x in at2]) if at2 else 0.0
        est = (c1 * len(at1) + c2 * (len(keys) - len(at1)))
        actual5 = sum(B[q]["cost"] for q in keys)
        tot2 += est
        tot5 += actual5
        print(f"{ds:9} {model:12} n={len(keys):4d} | B@5 actual ${actual5:7.4f} | "
              f"B@2 est ${est:7.4f}")
print("-" * 122)
print(f"{'TOTAL':22} B@5 was ${tot5:.4f} | B@2 (both arms, 3 models) ≈ ${tot2:.4f}")
print(f"{'':22} + B-minus twin ≈ ${tot2:.4f}  ->  full k=2 sweep both arms ≈ ${tot2*2:.4f}")
