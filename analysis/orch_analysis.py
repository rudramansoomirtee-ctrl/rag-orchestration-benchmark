"""Orchestration-effect diagnostic over the final matrix (exp 50/51/53, 54/56/57).

Answers two questions with the runs already in the DB:
  1. Consolidated per-cell table: token-F1, recall (context + ceiling), tokens, searches.
  2. WHY the orchestration effect is small — ceiling decomposition + paired tests.

Pure-stdlib statistics (no new deps): exact McNemar via binomial, Wilson CIs.
"""
import json
import math
import os
import sys
from collections import defaultdict

sys.path.insert(0, "/app")

import psycopg
from src.evaluation.metrics import _article_id, token_f1, answer_match

EXPERIMENTS = {
    50: ("musique", "DeepSeek-V3"),
    51: ("musique", "Qwen3"),
    53: ("musique", "Nova-Lite"),
    54: ("multihop", "DeepSeek-V3"),
    56: ("multihop", "Qwen3"),
    57: ("multihop", "Nova-Lite"),
}

ORCH = ["A", "B", "F", "F-seq"]
DSN = os.environ["DATABASE_URL"].replace("postgresql+psycopg://", "postgresql://")


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def mcnemar_exact(b, c):
    """Two-sided exact McNemar. b = only-first correct, c = only-second correct."""
    n = b + c
    if n == 0:
        return 1.0
    lo = min(b, c)
    tail = sum(math.comb(n, k) for k in range(lo + 1)) * (0.5 ** n)
    return min(1.0, 2 * tail)


def mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def load():
    rows = []
    with psycopg.connect(DSN) as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT r.experiment_id, r.system, r.query_id, r.answer, r.is_correct,
                   r.retrieved_chunk_ids, r.all_retrieved_chunk_ids,
                   r.n_steps, r.tokens_in, r.tokens_out, r.cost_usd,
                   q.ground_truth, q.relevant_chunk_ids,
                   q.metadata->>'question_type' AS question_type, q.metadata
            FROM runs r JOIN queries q ON q.id = r.query_id
            WHERE r.experiment_id = ANY(%s)
            """,
            (list(EXPERIMENTS),),
        )
        cols = [d.name for d in cur.description]
        for rec in cur.fetchall():
            rows.append(dict(zip(cols, rec)))
    return rows


def enrich(r):
    dataset, model = EXPERIMENTS[r["experiment_id"]]
    r["dataset"], r["model"] = dataset, model

    gold_raw = r["relevant_chunk_ids"] or []
    gold = {_article_id(g) for g in gold_raw}
    ctx = {_article_id(c) for c in (r["retrieved_chunk_ids"] or [])}
    allret = {_article_id(c) for c in (r["all_retrieved_chunk_ids"] or [])}

    r["n_gold"] = len(gold)
    r["recall_ctx"] = len(gold & ctx) / len(gold) if gold else 0.0
    r["recall_ceiling"] = len(gold & allret) / len(gold) if gold else 0.0
    r["complete_gold"] = bool(gold) and gold <= ctx
    r["complete_ceiling"] = bool(gold) and gold <= allret
    r["any_gold"] = bool(gold & ctx)

    meta = r["metadata"] or {}
    aliases = meta.get("answer_aliases") or []
    golds = [r["ground_truth"]] + [a for a in aliases if a]
    pred = r["answer"] or ""
    r["correct"] = bool(r["is_correct"])
    r["f1"] = max((token_f1(pred, g) for g in golds), default=0.0) if pred else 0.0
    r["failed"] = r["answer"] is None
    r["tokens"] = (r["tokens_in"] or 0) + (r["tokens_out"] or 0)
    return r


def main():
    rows = [enrich(r) for r in load()]
    by = defaultdict(list)
    for r in rows:
        by[(r["dataset"], r["model"], r["system"])].append(r)

    print("=" * 132)
    print("TABLE 1 — CONSOLIDATED PER-CELL METRICS (orchestration arm, hybrid retriever)")
    print("=" * 132)
    hdr = (f"{'dataset':9} {'model':12} {'sys':7} {'n':>4} {'acc':>6} {'F1':>6} "
           f"{'R@ctx':>6} {'R@ceil':>7} {'cGold':>6} {'cCeil':>6} {'srch':>5} {'tok_in':>7} "
           f"{'tok_out':>7} {'tok_tot':>8} {'$/100q':>7}")
    print(hdr)
    print("-" * 132)
    for ds in ("musique", "multihop"):
        for model in ("DeepSeek-V3", "Qwen3", "Nova-Lite"):
            for sysname in ORCH:
                rs = by.get((ds, model, sysname))
                if not rs:
                    continue
                n = len(rs)
                cost = sum(float(x["cost_usd"] or 0) for x in rs) / n * 100
                print(f"{ds:9} {model:12} {sysname:7} {n:4d} "
                      f"{mean([x['correct'] for x in rs]):6.3f} "
                      f"{mean([x['f1'] for x in rs]):6.3f} "
                      f"{mean([x['recall_ctx'] for x in rs]):6.3f} "
                      f"{mean([x['recall_ceiling'] for x in rs]):7.3f} "
                      f"{mean([x['complete_gold'] for x in rs]):6.3f} "
                      f"{mean([x['complete_ceiling'] for x in rs]):6.3f} "
                      f"{mean([x['n_steps'] or 0 for x in rs]):5.2f} "
                      f"{mean([x['tokens_in'] or 0 for x in rs]):7.0f} "
                      f"{mean([x['tokens_out'] or 0 for x in rs]):7.0f} "
                      f"{mean([x['tokens'] for x in rs]):8.0f} "
                      f"{cost:7.3f}")
            print()

    print("=" * 132)
    print("TABLE 2 — CEILING DECOMPOSITION: is the bottleneck retrieval or generation?")
    print("  acc|cGold = accuracy when the COMPLETE gold set is in the answering context")
    print("  err_wGold = share of ERRORS that occurred WITH complete gold present (generation-bound errors)")
    print("  lucky     = accuracy when NO gold was in context (guessing / parametric leakage)")
    print("=" * 132)
    print(f"{'dataset':9} {'model':12} {'sys':7} {'acc':>6} {'cGold':>6} {'acc|cGold':>10} "
          f"{'acc|!cGold':>11} {'err_wGold':>10} {'lucky':>6} {'n_nogold':>9}")
    print("-" * 132)
    for ds in ("musique", "multihop"):
        for model in ("DeepSeek-V3", "Qwen3", "Nova-Lite"):
            for sysname in ORCH:
                rs = by.get((ds, model, sysname))
                if not rs:
                    continue
                cg = [x for x in rs if x["complete_gold"]]
                ncg = [x for x in rs if not x["complete_gold"]]
                nogold = [x for x in rs if not x["any_gold"]]
                errs = [x for x in rs if not x["correct"]]
                err_wgold = mean([x["complete_gold"] for x in errs]) if errs else 0.0
                print(f"{ds:9} {model:12} {sysname:7} "
                      f"{mean([x['correct'] for x in rs]):6.3f} "
                      f"{mean([x['complete_gold'] for x in rs]):6.3f} "
                      f"{mean([x['correct'] for x in cg]):10.3f} "
                      f"{mean([x['correct'] for x in ncg]):11.3f} "
                      f"{err_wgold:10.3f} "
                      f"{mean([x['correct'] for x in nogold]):6.3f} "
                      f"{len(nogold):9d}")
            print()

    print("=" * 132)
    print("TABLE 3 — PAIRED ORCHESTRATION CONTRASTS vs A (exact McNemar, same queries)")
    print("  b = A correct & X wrong ; c = A wrong & X correct")
    print("=" * 132)
    print(f"{'dataset':9} {'model':12} {'contrast':16} {'accA':>6} {'accX':>6} {'delta':>7} "
          f"{'b':>4} {'c':>4} {'p':>9} {'sig':>4}")
    print("-" * 132)
    for ds in ("musique", "multihop"):
        for model in ("DeepSeek-V3", "Qwen3", "Nova-Lite", "POOLED"):
            for sysname in ("B", "F", "F-seq"):
                if model == "POOLED":
                    a = [x for m in ("DeepSeek-V3", "Qwen3", "Nova-Lite")
                         for x in by.get((ds, m, "A"), [])]
                    x_ = [x for m in ("DeepSeek-V3", "Qwen3", "Nova-Lite")
                          for x in by.get((ds, m, sysname), [])]
                else:
                    a = by.get((ds, model, "A"), [])
                    x_ = by.get((ds, model, sysname), [])
                if not a or not x_:
                    continue
                amap = {(r["experiment_id"], r["query_id"]): r["correct"] for r in a}
                xmap = {(r["experiment_id"], r["query_id"]): r["correct"] for r in x_}
                keys = sorted(set(amap) & set(xmap))
                b = sum(1 for k in keys if amap[k] and not xmap[k])
                c = sum(1 for k in keys if not amap[k] and xmap[k])
                p = mcnemar_exact(b, c)
                accA = mean([amap[k] for k in keys])
                accX = mean([xmap[k] for k in keys])
                star = "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else "ns"
                print(f"{ds:9} {model:12} {sysname+' vs A':16} {accA:6.3f} {accX:6.3f} "
                      f"{accX-accA:+7.3f} {b:4d} {c:4d} {p:9.4f} {star:>4}")
            print()

    print("=" * 132)
    print("TABLE 4 — MODERATOR: does orchestration pay off where the task is genuinely multi-hop?")
    print("  Split by hop depth (MuSiQue question_type) / question type (MultiHop)")
    print("=" * 132)
    print(f"{'dataset':9} {'qtype':22} {'n/model':>8} {'accA':>6} {'accB':>6} {'accF':>6} "
          f"{'accFseq':>8} {'best-A':>7} {'p(best)':>8}")
    print("-" * 132)
    for ds in ("musique", "multihop"):
        qtypes = sorted({r["question_type"] for r in rows if r["dataset"] == ds and r["question_type"]})
        for qt in qtypes:
            cell = {}
            for sysname in ORCH:
                rs = [x for m in ("DeepSeek-V3", "Qwen3", "Nova-Lite")
                      for x in by.get((ds, m, sysname), []) if x["question_type"] == qt]
                cell[sysname] = rs
            if not cell["A"]:
                continue
            accs = {s: mean([x["correct"] for x in cell[s]]) for s in ORCH}
            best = max(("B", "F", "F-seq"), key=lambda s: accs[s])
            amap = {(r["experiment_id"], r["query_id"]): r["correct"] for r in cell["A"]}
            xmap = {(r["experiment_id"], r["query_id"]): r["correct"] for r in cell[best]}
            keys = sorted(set(amap) & set(xmap))
            b = sum(1 for k in keys if amap[k] and not xmap[k])
            c = sum(1 for k in keys if not amap[k] and xmap[k])
            p = mcnemar_exact(b, c)
            print(f"{ds:9} {qt[:22]:22} {len(cell['A'])//3:8d} {accs['A']:6.3f} {accs['B']:6.3f} "
                  f"{accs['F']:6.3f} {accs['F-seq']:8.3f} {best+'':>7} {p:8.4f}")
        print()

    print("=" * 132)
    print("TABLE 5 — COST OF ORCHESTRATION: what you pay per point of accuracy vs A")
    print("=" * 132)
    print(f"{'dataset':9} {'model':12} {'sys':7} {'acc':>6} {'d_acc':>7} {'tok_ratio':>10} "
          f"{'srch_ratio':>11} {'tok/pt':>10}")
    print("-" * 132)
    for ds in ("musique", "multihop"):
        for model in ("DeepSeek-V3", "Qwen3", "Nova-Lite"):
            base = by.get((ds, model, "A"))
            if not base:
                continue
            bacc, btok, bsrch = (mean([x["correct"] for x in base]),
                                 mean([x["tokens"] for x in base]),
                                 mean([x["n_steps"] or 0 for x in base]))
            for sysname in ORCH:
                rs = by.get((ds, model, sysname))
                if not rs:
                    continue
                acc = mean([x["correct"] for x in rs])
                tok = mean([x["tokens"] for x in rs])
                srch = mean([x["n_steps"] or 0 for x in rs])
                d = acc - bacc
                tpp = (tok - btok) / (d * 100) if abs(d) > 1e-9 else float("nan")
                print(f"{ds:9} {model:12} {sysname:7} {acc:6.3f} {d:+7.3f} "
                      f"{tok/btok:10.2f} {srch/bsrch:11.2f} {tpp:10.0f}")
            print()


if __name__ == "__main__":
    main()
