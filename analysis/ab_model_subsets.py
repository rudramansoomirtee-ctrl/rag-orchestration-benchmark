"""A vs B under different model poolings, both retriever arms.

Tests whether restricting to the two capable models (DeepSeek + Qwen) strengthens the
A-vs-B contrast, and compares against the dense-arm contrast.
"""
import math
import os
import sys
from collections import defaultdict

sys.path.insert(0, "/app")
import psycopg

EXPERIMENTS = {
    50: ("musique", "DeepSeek-V3"), 51: ("musique", "Qwen3"), 53: ("musique", "Nova-Lite"),
    54: ("multihop", "DeepSeek-V3"), 56: ("multihop", "Qwen3"), 57: ("multihop", "Nova-Lite"),
}
SUBSETS = {
    "DeepSeek+Qwen": ("DeepSeek-V3", "Qwen3"),
    "all 3 models": ("DeepSeek-V3", "Qwen3", "Nova-Lite"),
    "DeepSeek only": ("DeepSeek-V3",),
    "Qwen only": ("Qwen3",),
    "Nova only": ("Nova-Lite",),
}
DSN = os.environ["DATABASE_URL"].replace("postgresql+psycopg://", "postgresql://")


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(b, c) + 1)) * (0.5 ** n))


with psycopg.connect(DSN) as conn, conn.cursor() as cur:
    cur.execute("""
        SELECT r.experiment_id, r.system, r.query_id, r.is_correct,
               q.metadata->>'question_type' AS qtype
        FROM runs r JOIN queries q ON q.id = r.query_id
        WHERE r.experiment_id = ANY(%s) AND r.system IN ('A','B','A-minus','B-minus')
    """, (list(EXPERIMENTS),))
    d = defaultdict(dict)
    for eid, s, qid, corr, qt in cur.fetchall():
        ds, model = EXPERIMENTS[eid]
        d[(ds, model, s)][qid] = (bool(corr), qt)


def contrast(ds, models, base, treat, drop_null=False):
    b = c = n = ok_a = ok_b = 0
    for m in models:
        A, B = d[(ds, m, base)], d[(ds, m, treat)]
        for q in set(A) & set(B):
            if drop_null and ds == "multihop" and A[q][1] == "null_query":
                continue
            n += 1
            ca, cb = A[q][0], B[q][0]
            ok_a += ca; ok_b += cb
            if ca and not cb:
                b += 1
            elif cb and not ca:
                c += 1
    return dict(n=n, accA=ok_a / n, accB=ok_b / n, delta=(ok_b - ok_a) / n,
                b=b, c=c, p=mcnemar_exact(b, c))


for arm_label, base, treat in (("HYBRID arm  (B vs A)", "A", "B"),
                               ("DENSE arm   (B-minus vs A-minus)", "A-minus", "B-minus")):
    print("=" * 108)
    print(f"{arm_label}")
    print("=" * 108)
    print(f"{'dataset':9} {'model pooling':15} {'n':>5} {'accA':>6} {'accB':>6} {'delta':>7} "
          f"{'b':>4} {'c':>4} {'p':>9} {'sig':>4}")
    print("-" * 108)
    for ds in ("musique", "multihop"):
        for label, models in SUBSETS.items():
            r = contrast(ds, models, base, treat)
            star = "***" if r["p"] < .001 else "**" if r["p"] < .01 else "*" if r["p"] < .05 else "ns"
            print(f"{ds:9} {label:15} {r['n']:5d} {r['accA']:6.3f} {r['accB']:6.3f} "
                  f"{r['delta']:+7.3f} {r['b']:4d} {r['c']:4d} {r['p']:9.4f} {star:>4}")
        print()

print("=" * 108)
print("DIRECT COMPARISON — which framing gives the strongest A-vs-B result?")
print("=" * 108)
print(f"{'framing':46} {'n':>5} {'delta':>7} {'p':>9} {'verdict':>10}")
print("-" * 108)
cands = [
    ("musique  hybrid  B vs A       DeepSeek+Qwen", "musique", SUBSETS["DeepSeek+Qwen"], "A", "B"),
    ("musique  hybrid  B vs A       all 3 models", "musique", SUBSETS["all 3 models"], "A", "B"),
    ("multihop hybrid  B vs A       DeepSeek+Qwen", "multihop", SUBSETS["DeepSeek+Qwen"], "A", "B"),
    ("multihop hybrid  B vs A       all 3 models", "multihop", SUBSETS["all 3 models"], "A", "B"),
    ("multihop DENSE   B- vs A-     DeepSeek+Qwen", "multihop", SUBSETS["DeepSeek+Qwen"], "A-minus", "B-minus"),
    ("multihop DENSE   B- vs A-     all 3 models", "multihop", SUBSETS["all 3 models"], "A-minus", "B-minus"),
    ("musique  DENSE   B- vs A-     all 3 models", "musique", SUBSETS["all 3 models"], "A-minus", "B-minus"),
]
rows = []
for label, ds, models, base, treat in cands:
    r = contrast(ds, models, base, treat)
    rows.append((label, r))
for label, r in rows:
    v = "STRONG" if r["p"] < .001 else "sig" if r["p"] < .05 else "n.s."
    print(f"{label:46} {r['n']:5d} {r['delta']:+7.3f} {r['p']:9.5f} {v:>10}")
