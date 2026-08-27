"""Follow-up: (A) strip null_query confound, (B) retrieval->accuracy conversion test.

The conversion test is the decisive one for "does orchestration work?":
restricted to queries where A FAILED to retrieve the complete gold set and
system X SUCCEEDED, how often does that extra evidence flip the answer?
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
    tail = sum(math.comb(n, k) for k in range(min(b, c) + 1)) * (0.5 ** n)
    return min(1.0, 2 * tail)


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def load():
    with psycopg.connect(DSN) as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT r.experiment_id, r.system, r.query_id, r.is_correct,
                   r.retrieved_chunk_ids, q.relevant_chunk_ids,
                   q.metadata->>'question_type' AS qtype
            FROM runs r JOIN queries q ON q.id = r.query_id
            WHERE r.experiment_id = ANY(%s)
            """, (list(EXPERIMENTS),))
        cols = [d.name for d in cur.description]
        out = []
        for rec in cur.fetchall():
            r = dict(zip(cols, rec))
            ds, model = EXPERIMENTS[r["experiment_id"]]
            gold = {_article_id(g) for g in (r["relevant_chunk_ids"] or [])}
            ctx = {_article_id(c) for c in (r["retrieved_chunk_ids"] or [])}
            r.update(dataset=ds, model=model,
                     n_gold=len(gold),
                     complete=bool(gold) and gold <= ctx,
                     any_gold=bool(gold & ctx),
                     correct=bool(r["is_correct"]))
            out.append(r)
        return out


rows = load()
by = defaultdict(dict)
for r in rows:
    by[(r["dataset"], r["model"], r["system"])][r["query_id"]] = r

print("=" * 120)
print("PART A — MULTIHOP WITHOUT null_query (null queries have NO gold by construction;")
print("         they were inflating both the 'no gold retrieved' bucket and 'lucky guess')")
print("=" * 120)
print(f"{'dataset':9} {'model':12} {'sys':7} {'n':>4} {'acc':>6} {'cGold':>6} "
      f"{'acc|cGold':>10} {'acc|!cGold':>11} {'gap':>7} {'n_nogold':>9} {'acc|nogold':>11}")
print("-" * 120)
for ds in ("musique", "multihop"):
    for model in MODELS:
        for s in ("A", "B", "F", "F-seq"):
            rs = [r for r in by[(ds, model, s)].values()
                  if not (ds == "multihop" and r["qtype"] == "null_query")]
            if not rs:
                continue
            cg = [r["correct"] for r in rs if r["complete"]]
            ncg = [r["correct"] for r in rs if not r["complete"]]
            ng = [r["correct"] for r in rs if not r["any_gold"]]
            gap = (mean(cg) - mean(ncg)) if cg and ncg else float("nan")
            print(f"{ds:9} {model:12} {s:7} {len(rs):4d} {mean([r['correct'] for r in rs]):6.3f} "
                  f"{mean([r['complete'] for r in rs]):6.3f} {mean(cg):10.3f} {mean(ncg):11.3f} "
                  f"{gap:+7.3f} {len(ng):9d} {mean(ng):11.3f}")
        print()

print("=" * 120)
print("PART B — CONVERSION TEST: when orchestration RESCUES retrieval, does the answer flip?")
print("  rescued = A lacked complete gold, X has it   |   lost = A had it, X lost it")
print("  conv%   = of rescued queries A got WRONG, the share X gets RIGHT")
print("=" * 120)
print(f"{'dataset':9} {'model':12} {'contrast':12} {'d_cGold':>8} {'n_resc':>7} {'accA|r':>7} "
      f"{'accX|r':>7} {'conv%':>7} {'n_lost':>7} {'accA|l':>7} {'accX|l':>7} {'net_q':>6}")
print("-" * 120)
for ds in ("musique", "multihop"):
    for model in list(MODELS) + ["POOLED"]:
        for s in ("B", "F", "F-seq"):
            mods = MODELS if model == "POOLED" else (model,)
            resc, lost = [], []
            dcg = []
            for m in mods:
                amap, xmap = by[(ds, m, "A")], by[(ds, m, s)]
                for qid in set(amap) & set(xmap):
                    a, x = amap[qid], xmap[qid]
                    if ds == "multihop" and a["qtype"] == "null_query":
                        continue
                    dcg.append(x["complete"] - a["complete"])
                    if x["complete"] and not a["complete"]:
                        resc.append((a, x))
                    elif a["complete"] and not x["complete"]:
                        lost.append((a, x))
            if not resc and not lost:
                continue
            resc_wrongA = [(a, x) for a, x in resc if not a["correct"]]
            conv = mean([x["correct"] for a, x in resc_wrongA]) if resc_wrongA else float("nan")
            net = sum(1 for a, x in resc if x["correct"] and not a["correct"]) - \
                  sum(1 for a, x in lost if a["correct"] and not x["correct"])
            print(f"{ds:9} {model:12} {s+' vs A':12} {mean(dcg):+8.3f} {len(resc):7d} "
                  f"{mean([a['correct'] for a, x in resc]):7.3f} {mean([x['correct'] for a, x in resc]):7.3f} "
                  f"{conv:7.3f} {len(lost):7d} {mean([a['correct'] for a, x in lost]):7.3f} "
                  f"{mean([x['correct'] for a, x in lost]):7.3f} {net:+6d}")
        print()

print("=" * 120)
print("PART C — DOES RETRIEVAL PREDICT CORRECTNESS AT ALL? (system A, null_query excluded)")
print("  If the gap is ~0 the benchmark cannot reward orchestration: its only lever is retrieval.")
print("=" * 120)
print(f"{'dataset':9} {'model':12} {'acc|complete':>13} {'acc|partial':>12} {'acc|none':>9} "
      f"{'gap(c-n)':>9} {'p':>9}")
print("-" * 120)
for ds in ("musique", "multihop"):
    for model in MODELS:
        rs = [r for r in by[(ds, model, "A")].values()
              if not (ds == "multihop" and r["qtype"] == "null_query")]
        comp = [r["correct"] for r in rs if r["complete"]]
        part = [r["correct"] for r in rs if r["any_gold"] and not r["complete"]]
        none = [r["correct"] for r in rs if not r["any_gold"]]
        # unpaired 2x2 -> use exact-ish binomial contrast via McNemar-style on counts
        b = sum(comp)
        c = sum(none)
        p = mcnemar_exact(b, c) if (comp and none) else float("nan")
        print(f"{ds:9} {model:12} {mean(comp):13.3f} {mean(part):12.3f} {mean(none):9.3f} "
              f"{mean(comp) - mean(none):+9.3f} {p:9.4f}")
    print()
