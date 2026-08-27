"""Cross-system view of the termination split.

Only B has a termination decision, so B's outcome (self vs forced) is used as a LABEL ON
QUERIES, and A / B / F / F-seq are all scored on the same two labelled subsets. If every
system drops on B-forced queries, the label is a generic difficulty detector; if some
system holds up there, that system rescues what B gives up on.

Second table: F / F-seq's own n_steps split is DECOMPOSITION WIDTH (1 = empty decomposition
-> reduces to A; 3-5 = 2-4 sub-questions), a different phenomenon from termination.
"""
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
SYSTEMS = ("A", "B", "F", "F-seq")
MAX_STEPS = 5
DSN = os.environ["DATABASE_URL"].replace("postgresql+psycopg://", "postgresql://")


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


with psycopg.connect(DSN) as conn, conn.cursor() as cur:
    cur.execute("""
        SELECT r.experiment_id, r.system, r.query_id, r.is_correct, r.n_steps
        FROM runs r WHERE r.experiment_id = ANY(%s) AND r.system = ANY(%s)
    """, (list(EXPERIMENTS), list(SYSTEMS)))
    data = defaultdict(dict)
    for eid, s, qid, corr, steps in cur.fetchall():
        ds, model = EXPERIMENTS[eid]
        data[(ds, model, s)][qid] = dict(correct=bool(corr), steps=steps or 0)

print("=" * 122)
print("TABLE 1 — ALL FOUR SYSTEMS ON B'S TERMINATION PARTITION (B's decision = query label)")
print("=" * 122)
print(f"{'dataset':9} {'model':12} {'B subset':8} {'n':>4} | {'A':>6} {'B':>6} {'F':>6} {'F-seq':>6} "
      f"| {'B-A':>6} {'F-A':>6} {'Fs-A':>6}")
print("-" * 122)
gaps = {}
for ds in ("musique", "multihop"):
    for model in MODELS:
        maps = {s: data[(ds, model, s)] for s in SYSTEMS}
        keys = set.intersection(*(set(m) for m in maps.values()))
        subs = {
            "self": [q for q in keys if maps["B"][q]["steps"] < MAX_STEPS],
            "forced": [q for q in keys if maps["B"][q]["steps"] >= MAX_STEPS],
        }
        accs = {}
        for name, qs in subs.items():
            if not qs:
                continue
            a = {s: mean([maps[s][q]["correct"] for q in qs]) for s in SYSTEMS}
            accs[name] = a
            print(f"{ds:9} {model:12} {name:8} {len(qs):4d} | "
                  f"{a['A']:6.3f} {a['B']:6.3f} {a['F']:6.3f} {a['F-seq']:6.3f} | "
                  f"{a['B']-a['A']:+6.3f} {a['F']-a['A']:+6.3f} {a['F-seq']-a['A']:+6.3f}")
        if "self" in accs and "forced" in accs:
            gaps[(ds, model)] = {s: accs["self"][s] - accs["forced"][s] for s in SYSTEMS}
        print()

print("SELF-MINUS-FORCED GAP PER SYSTEM (how much each system drops on B-flagged-hard queries)")
print("-" * 122)
print(f"{'dataset':9} {'model':12} | {'A':>7} {'B':>7} {'F':>7} {'F-seq':>7}")
for (ds, model), g in gaps.items():
    print(f"{ds:9} {model:12} | {g['A']:+7.3f} {g['B']:+7.3f} {g['F']:+7.3f} {g['F-seq']:+7.3f}")

print()
print("=" * 122)
print("TABLE 2 — F / F-seq BY DECOMPOSITION WIDTH (their own n_steps; NOT termination)")
print("  width 1 = empty decomposition (reduces to A) | width 3-5 = 2-4 sub-questions")
print("  A (same qs) = control on the identical queries")
print("=" * 122)
print(f"{'dataset':9} {'model':12} {'system':7} {'width':6} {'n':>4} {'acc':>7} {'A(same qs)':>11} {'d':>7}")
print("-" * 122)
for ds in ("musique", "multihop"):
    for model in MODELS:
        for s in ("F", "F-seq"):
            smap, amap = data[(ds, model, s)], data[(ds, model, "A")]
            keys = set(smap) & set(amap)
            for label, qs in (("=1", [q for q in keys if smap[q]["steps"] == 1]),
                              ("3-5", [q for q in keys if smap[q]["steps"] > 1])):
                if not qs:
                    continue
                acc = mean([smap[q]["correct"] for q in qs])
                accA = mean([amap[q]["correct"] for q in qs])
                print(f"{ds:9} {model:12} {s:7} {label:6} {len(qs):4d} {acc:7.3f} {accA:11.3f} {acc-accA:+7.3f}")
        print()
