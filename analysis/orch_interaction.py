"""Orchestration x retriever interaction — the substitution hypothesis.

Question: is orchestration's accuracy value CONDITIONAL on baseline retriever quality?
  H_sub: orchestration compensates for a weak retriever (dense-only arm) but adds ~nothing
         on top of a strong one (hybrid arm).

Design: full 2x2 within-query — every query has outcomes under A, A-minus, X, X-minus.
  hybrid effect  = X - A            (per query, in {-1,0,1})
  dense  effect  = X-minus - A-minus
  interaction    = dense effect - hybrid effect  (difference-in-differences)
Test: sign-flip permutation on the per-query interaction (seed 42, 20k iters), plus
exact McNemar within each arm, plus the recovery fraction
  (X-minus - A-minus) / (A - A-minus)  = share of the hybrid-retriever gap that
orchestration claws back without touching the retriever.
Mechanism check: complete-gold rate per system per arm.
"""
import math
import os
import random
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
PAIRS = [("B", "B-minus"), ("F", "F-minus"), ("F-seq", "F-seq-minus")]
DSN = os.environ["DATABASE_URL"].replace("postgresql+psycopg://", "postgresql://")


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(b, c) + 1)) * (0.5 ** n))


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def signflip_p(diffs, iters=20000, seed=42):
    obs = sum(diffs)
    if all(d == 0 for d in diffs):
        return 1.0
    rng = random.Random(seed)
    hits = 0
    nz = [d for d in diffs if d != 0]
    for _ in range(iters):
        s = sum(d if rng.random() < 0.5 else -d for d in nz)
        if abs(s) >= abs(obs):
            hits += 1
    return (hits + 1) / (iters + 1)


with psycopg.connect(DSN) as conn, conn.cursor() as cur:
    cur.execute("""
        SELECT r.experiment_id, r.system, r.query_id, r.is_correct,
               r.retrieved_chunk_ids, q.relevant_chunk_ids,
               q.metadata->>'question_type' AS qtype
        FROM runs r JOIN queries q ON q.id = r.query_id
        WHERE r.experiment_id = ANY(%s)
    """, (list(EXPERIMENTS),))
    data = defaultdict(dict)
    for eid, s, qid, corr, ret, rel, qt in cur.fetchall():
        ds, model = EXPERIMENTS[eid]
        gold = {_article_id(g) for g in (rel or [])}
        ctx = {_article_id(c) for c in (ret or [])}
        data[(ds, model, s)][qid] = dict(
            correct=bool(corr), qtype=qt,
            complete=bool(gold) and gold <= ctx)

print("=" * 124)
print("TABLE 1 — ORCHESTRATION EFFECT WITHIN EACH RETRIEVER ARM (accuracy deltas vs the arm's naive baseline)")
print("=" * 124)
print(f"{'dataset':9} {'model':12} {'orch':6} | {'hybrid: X-A':>12} {'p(McN)':>8} | "
      f"{'dense: Xm-Am':>13} {'p(McN)':>8} | {'interaction':>11} {'p(perm)':>8}")
print("-" * 124)
pooled_diffs = defaultdict(list)
pooled_bc = defaultdict(lambda: [0, 0, 0, 0])  # b_hyb, c_hyb, b_den, c_den
for ds in ("musique", "multihop"):
    for model in MODELS:
        A = data[(ds, model, "A")]
        Am = data[(ds, model, "A-minus")]
        for X, Xm in PAIRS:
            xh, xd = data[(ds, model, X)], data[(ds, model, Xm)]
            keys = set(A) & set(Am) & set(xh) & set(xd)
            dh = [int(xh[q]["correct"]) - int(A[q]["correct"]) for q in sorted(keys)]
            dd = [int(xd[q]["correct"]) - int(Am[q]["correct"]) for q in sorted(keys)]
            inter = [d2 - d1 for d1, d2 in zip(dh, dd)]
            pooled_diffs[(ds, X)].extend(inter)
            bh = sum(1 for d in dh if d < 0); ch = sum(1 for d in dh if d > 0)
            bd = sum(1 for d in dd if d < 0); cd = sum(1 for d in dd if d > 0)
            agg = pooled_bc[(ds, X)]
            agg[0] += bh; agg[1] += ch; agg[2] += bd; agg[3] += cd
            print(f"{ds:9} {model:12} {X:6} | {mean(dh):+12.3f} {mcnemar_exact(bh, ch):8.4f} | "
                  f"{mean(dd):+13.3f} {mcnemar_exact(bd, cd):8.4f} | {mean(inter):+11.3f} "
                  f"{signflip_p(inter):8.4f}")
        print()

print("POOLED OVER MODELS (primary test of the substitution hypothesis)")
print("-" * 124)
for ds in ("musique", "multihop"):
    for X, _ in PAIRS:
        inter = pooled_diffs[(ds, X)]
        bh, ch, bd, cd = pooled_bc[(ds, X)]
        n = len(inter)
        print(f"{ds:9} {'POOLED':12} {X:6} | {(ch-bh)/n:+12.3f} {mcnemar_exact(bh, ch):8.4f} | "
              f"{(cd-bd)/n:+13.3f} {mcnemar_exact(bd, cd):8.4f} | {mean(inter):+11.3f} "
              f"{signflip_p(inter):8.4f}")
    print()

print("=" * 124)
print("TABLE 2 — RECOVERY FRACTION: share of the hybrid-retriever gap that orchestration claws back")
print("  gap = A - A-minus (what the hybrid pipeline is worth under naive orchestration)")
print("  recovery = (X-minus - A-minus) / gap")
print("=" * 124)
print(f"{'dataset':9} {'model':12} {'A':>6} {'A-min':>6} {'gap':>7} | {'B-min':>6} {'rec%':>6} | "
      f"{'F-min':>6} {'rec%':>6} | {'Fs-min':>7} {'rec%':>6}")
print("-" * 124)
for ds in ("musique", "multihop"):
    for model in MODELS:
        A = data[(ds, model, "A")]; Am = data[(ds, model, "A-minus")]
        keys = set(A) & set(Am)
        a = mean([A[q]["correct"] for q in keys]); am = mean([Am[q]["correct"] for q in keys])
        gap = a - am
        cells = []
        for X, Xm in PAIRS:
            xd = data[(ds, model, Xm)]
            xm = mean([xd[q]["correct"] for q in keys & set(xd)])
            rec = (xm - am) / gap * 100 if abs(gap) > 1e-9 else float("nan")
            cells.append((xm, rec))
        print(f"{ds:9} {model:12} {a:6.3f} {am:6.3f} {gap:+7.3f} | "
              f"{cells[0][0]:6.3f} {cells[0][1]:5.0f}% | {cells[1][0]:6.3f} {cells[1][1]:5.0f}% | "
              f"{cells[2][0]:7.3f} {cells[2][1]:5.0f}%")
    print()

print("=" * 124)
print("TABLE 3 — MECHANISM: complete-gold-in-context rate per system per arm (null_query excluded)")
print("=" * 124)
print(f"{'dataset':9} {'model':12} | {'A':>6} {'B':>6} {'F':>6} {'F-seq':>6} | "
      f"{'A-m':>6} {'B-m':>6} {'F-m':>6} {'Fs-m':>6}")
print("-" * 124)
for ds in ("musique", "multihop"):
    for model in MODELS:
        row = []
        for s in ("A", "B", "F", "F-seq", "A-minus", "B-minus", "F-minus", "F-seq-minus"):
            m = data[(ds, model, s)]
            vals = [v["complete"] for v in m.values()
                    if not (ds == "multihop" and v["qtype"] == "null_query")]
            row.append(mean(vals))
        print(f"{ds:9} {model:12} | {row[0]:6.3f} {row[1]:6.3f} {row[2]:6.3f} {row[3]:6.3f} | "
              f"{row[4]:6.3f} {row[5]:6.3f} {row[6]:6.3f} {row[7]:6.3f}")
    print()
