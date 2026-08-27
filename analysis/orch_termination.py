"""A vs B accuracy split by B's termination mode (self-terminated vs budget-forced).

B stops when it routes ANSWER, or when n_steps hits settings.max_agent_steps (=5 for
exp 50/51/53/54/56/57). trace_json is empty for those runs, so termination is inferred:
    n_steps <  5  -> SELF-TERMINATED (the agent decided it had enough)
    n_steps == 5  -> BUDGET-FORCED   (the loop ran out)

Termination mode is a property of B ALONE. A runs exactly one retrieval on every query
(n_steps == 1 on 1049/1050 runs; the exception is the single failed run), so it has no
self-vs-forced state. The A columns are therefore "A's accuracy on the queries B self-terminated
/ was forced on" — B's decision is used only as a LABEL ON QUERIES. That is what makes A the
clean control: A cannot adapt its effort, so any spread in A's accuracy across the two subsets
is query difficulty, not agent behaviour.

Do NOT reuse this split for F/F-seq: their n_steps is 1 + #sub-questions (decomposition width),
so n_steps == 5 is four sub-questions, not an exhausted budget.

CRITICAL: B self-terminates on the queries it finds easy, and those are easier for A too.
So B-selfterm vs A-overall is selection-biased. Every subset is therefore reported against
A RESTRICTED TO THE SAME QUERIES (paired), with the naive comparison shown alongside so the
size of the bias is visible.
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
MODELS = ("DeepSeek-V3", "Qwen3", "Nova-Lite")
MAX_STEPS = 5
DSN = os.environ["DATABASE_URL"].replace("postgresql+psycopg://", "postgresql://")


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(b, c) + 1)) * (0.5 ** n))


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


with psycopg.connect(DSN) as conn, conn.cursor() as cur:
    cur.execute("""
        SELECT r.experiment_id, r.system, r.query_id, r.is_correct, r.n_steps,
               q.metadata->>'question_type' AS qtype
        FROM runs r JOIN queries q ON q.id = r.query_id
        WHERE r.experiment_id = ANY(%s) AND r.system IN ('A','B')
    """, (list(EXPERIMENTS),))
    data = defaultdict(dict)
    for eid, s, qid, corr, steps, qt in cur.fetchall():
        ds, model = EXPERIMENTS[eid]
        data[(ds, model, s)][qid] = dict(correct=bool(corr), steps=steps or 0, qtype=qt)


def report(drop_null):
    tag = "null_query EXCLUDED" if drop_null else "ALL queries"
    print("=" * 126)
    print(f"TABLE — A vs B BY B'S TERMINATION MODE   [{tag}]")
    print("  self = B routed ANSWER before the budget (n_steps<5) | forced = B hit n_steps=5")
    print("  A has NO termination mode (always 1 retrieval); accA(sub) = A on THE SAME queries,")
    print("  i.e. B's decision used purely as a query label. This is the honest comparator.")
    print("=" * 126)
    print(f"{'dataset':9} {'model':12} {'B subset':8} {'n':>4} {'%':>5} {'accB':>6} {'95% CI':>14} "
          f"{'accA(sub)':>10} {'B-A':>7} {'p':>8} | {'accA(all)':>10} {'bias':>6}")
    print("-" * 126)
    for ds in ("musique", "multihop"):
        for model in MODELS:
            A, B = data[(ds, model, "A")], data[(ds, model, "B")]
            keys = [q for q in set(A) & set(B)
                    if not (drop_null and ds == "multihop" and A[q]["qtype"] == "null_query")]
            if not keys:
                continue
            accA_all = mean([A[q]["correct"] for q in keys])
            groups = {
                "self": [q for q in keys if B[q]["steps"] < MAX_STEPS],
                "forced": [q for q in keys if B[q]["steps"] >= MAX_STEPS],
                "ALL": keys,
            }
            for name, qs in groups.items():
                if not qs:
                    continue
                kB = sum(B[q]["correct"] for q in qs)
                accB, accA = kB / len(qs), mean([A[q]["correct"] for q in qs])
                lo, hi = wilson(kB, len(qs))
                b = sum(1 for q in qs if A[q]["correct"] and not B[q]["correct"])
                c = sum(1 for q in qs if not A[q]["correct"] and B[q]["correct"])
                p = mcnemar_exact(b, c)
                star = "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else ""
                print(f"{ds:9} {model:12} {name:8} {len(qs):4d} {len(qs)/len(keys)*100:4.0f}% "
                      f"{accB:6.3f} [{lo:.3f},{hi:.3f}] {accA:10.3f} {accB-accA:+7.3f} "
                      f"{p:7.4f}{star:<1} | {accA_all:10.3f} {accA-accA_all:+6.3f}")
            print()


report(drop_null=False)
report(drop_null=True)

print("=" * 126)
print("SELECTION-BIAS CHECK — is B's self-terminated subset simply the easy queries?")
print("  If accA(self) >> accA(forced), the split is driven by query difficulty, not agent skill.")
print("=" * 126)
print(f"{'dataset':9} {'model':12} {'accA|self':>10} {'accA|forced':>12} {'difficulty gap':>15} "
      f"{'accB|self':>10} {'accB|forced':>12} {'B gap':>7} {'excess':>7}")
print("-" * 126)
for ds in ("musique", "multihop"):
    for model in MODELS:
        A, B = data[(ds, model, "A")], data[(ds, model, "B")]
        keys = list(set(A) & set(B))
        s = [q for q in keys if B[q]["steps"] < MAX_STEPS]
        f = [q for q in keys if B[q]["steps"] >= MAX_STEPS]
        if not s or not f:
            continue
        aS, aF = mean([A[q]["correct"] for q in s]), mean([A[q]["correct"] for q in f])
        bS, bF = mean([B[q]["correct"] for q in s]), mean([B[q]["correct"] for q in f])
        print(f"{ds:9} {model:12} {aS:10.3f} {aF:12.3f} {aS-aF:+15.3f} "
              f"{bS:10.3f} {bF:12.3f} {bS-bF:+7.3f} {(bS-bF)-(aS-aF):+7.3f}")
    print()
print("'excess' = B's self-vs-forced gap MINUS A's gap on the same split. It is the part of the")
print("termination signal NOT explained by those queries being intrinsically easier. Near zero")
print("means B's confidence signal carries no information beyond query difficulty.")

print()
print("=" * 126)
print("ABSTENTION POLICY — if B's forced answers were withheld instead of returned")
print("=" * 126)
print(f"{'dataset':9} {'model':12} {'coverage':>9} {'selective accB':>15} {'accB(all)':>10} "
      f"{'lift':>7} {'selective accA':>15} {'B-A':>7}")
print("-" * 126)
for ds in ("musique", "multihop"):
    for model in MODELS:
        A, B = data[(ds, model, "A")], data[(ds, model, "B")]
        keys = list(set(A) & set(B))
        s = [q for q in keys if B[q]["steps"] < MAX_STEPS]
        if not s:
            continue
        selB, selA = mean([B[q]["correct"] for q in s]), mean([A[q]["correct"] for q in s])
        allB = mean([B[q]["correct"] for q in keys])
        print(f"{ds:9} {model:12} {len(s)/len(keys)*100:8.1f}% {selB:15.3f} {allB:10.3f} "
              f"{selB-allB:+7.3f} {selA:15.3f} {selB-selA:+7.3f}")
    print()
