"""Exact decomposition of the A->X accuracy delta into retrieval-driven vs generation-noise
components, plus Holm-corrected p-values across the contrast family.

delta*n = flips_on_rescued + flips_on_lost + flips_on_unchanged
"""
import math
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


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(b, c) + 1)) * (0.5 ** n))


with psycopg.connect(DSN) as conn, conn.cursor() as cur:
    cur.execute("""
        SELECT r.experiment_id, r.system, r.query_id, r.is_correct, r.retrieved_chunk_ids,
               q.relevant_chunk_ids, q.metadata->>'question_type' AS qtype
        FROM runs r JOIN queries q ON q.id = r.query_id WHERE r.experiment_id = ANY(%s)
    """, (list(EXPERIMENTS),))
    by = defaultdict(dict)
    for eid, s, qid, corr, ret, rel, qt in cur.fetchall():
        ds, model = EXPERIMENTS[eid]
        gold = {_article_id(g) for g in (rel or [])}
        ctx = {_article_id(c) for c in (ret or [])}
        by[(ds, model, s)][qid] = dict(correct=bool(corr), complete=bool(gold) and gold <= ctx, qtype=qt)

print("=" * 118)
print("DECOMPOSITION OF THE ORCHESTRATION EFFECT (queries, pooled over 3 models; null_query excluded)")
print("  delta_q = net queries gained. rescued/lost = retrieval changed. unchanged = same retrieval status.")
print("=" * 118)
print(f"{'dataset':9} {'contrast':12} {'n':>5} {'delta':>7} {'delta_q':>8} | {'resc_q':>7} {'lost_q':>7} "
      f"{'unch_q':>7} | {'retr_net':>9} {'gen_net':>8} {'%retr':>7}")
print("-" * 118)
fam = []
for ds in ("musique", "multihop"):
    for s in ("B", "F", "F-seq"):
        R = L = U = n = 0
        for m in MODELS:
            amap, xmap = by[(ds, m, "A")], by[(ds, m, s)]
            for qid in set(amap) & set(xmap):
                a, x = amap[qid], xmap[qid]
                if ds == "multihop" and a["qtype"] == "null_query":
                    continue
                n += 1
                d = int(x["correct"]) - int(a["correct"])
                if x["complete"] and not a["complete"]:
                    R += d
                elif a["complete"] and not x["complete"]:
                    L += d
                else:
                    U += d
        tot = R + L + U
        retr = R + L
        pct = (abs(retr) / (abs(retr) + abs(U)) * 100) if (retr or U) else float("nan")
        print(f"{ds:9} {s+' vs A':12} {n:5d} {tot/n:+7.3f} {tot:+8d} | {R:+7d} {L:+7d} {U:+7d} | "
              f"{retr:+9d} {U:+8d} {pct:6.1f}%")
    print()

print("=" * 118)
print("HOLM-CORRECTED p-VALUES — family = 18 per-model contrasts (Table 3). Guards against")
print("  a spurious 'significant' result appearing simply because many tests were run.")
print("=" * 118)
for ds in ("musique", "multihop"):
    for m in MODELS:
        for s in ("B", "F", "F-seq"):
            amap, xmap = by[(ds, m, "A")], by[(ds, m, s)]
            keys = [q for q in set(amap) & set(xmap)
                    if not (ds == "multihop" and amap[q]["qtype"] == "null_query")]
            b = sum(1 for q in keys if amap[q]["correct"] and not xmap[q]["correct"])
            c = sum(1 for q in keys if not amap[q]["correct"] and xmap[q]["correct"])
            fam.append((mcnemar_exact(b, c), f"{ds:9} {m:12} {s} vs A", c - b, len(keys)))
fam.sort()
k = len(fam)
print(f"{'rank':>4} {'contrast':28} {'net_q':>6} {'raw p':>8} {'Holm p':>8} {'survives':>9}")
print("-" * 118)
running = 0.0
for i, (p, label, net, n) in enumerate(fam):
    adj = max(running, min(1.0, (k - i) * p))
    running = adj
    print(f"{i+1:4d} {label:28} {net:+6d} {p:8.4f} {adj:8.4f} {'YES' if adj < 0.05 else 'no':>9}")

print()
print("POOLED contrasts (primary, one per dataset x orchestration = 6 tests):")
print("-" * 118)
pooled = []
for ds in ("musique", "multihop"):
    for s in ("B", "F", "F-seq"):
        b = c = 0
        for m in MODELS:
            amap, xmap = by[(ds, m, "A")], by[(ds, m, s)]
            for q in set(amap) & set(xmap):
                if ds == "multihop" and amap[q]["qtype"] == "null_query":
                    continue
                if amap[q]["correct"] and not xmap[q]["correct"]:
                    b += 1
                elif not amap[q]["correct"] and xmap[q]["correct"]:
                    c += 1
        pooled.append((mcnemar_exact(b, c), f"{ds} {s} vs A", c - b))
pooled.sort()
running = 0.0
for i, (p, label, net) in enumerate(pooled):
    adj = max(running, min(1.0, (len(pooled) - i) * p))
    running = adj
    print(f"{i+1:4d} {label:28} {net:+6d} {p:8.4f} {adj:8.4f} {'YES' if adj < 0.05 else 'no':>9}")
