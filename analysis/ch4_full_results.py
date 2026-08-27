"""Complete Chapter 4 evidence base — every table, one consistent pass over the final matrix.

Descriptive measures only (no inferential testing), computed with the repo's own scorers so
everything reconciles with the persisted `metrics` rows.

Sections
  4.1  Headline: accuracy x system x model x dataset
  4.2  Retrieval quality (Hits@4/10, MRR@10, MAP@10, P@5, R@5/10/20)
  4.3  Answer quality (accuracy, token-F1, EM, fail%)
  4.4  Cost and efficiency (steps, tokens, $/query, $/100 correct, latency)
  4.5  Substrate main effect (hybrid - dense)
  4.6  Orchestration effect within each substrate  [H1a, H1b]
  4.7  Substitution / recovery fraction            [H1b]
  4.8  Accuracy by question type / hop depth       [RQ1]
  4.9  Rank stability across models                [H4]
  4.10 Evidence delivered vs found; failure attribution [RQ4, Gap 3]
  4.11 Termination behaviour and selective answering    [RQ4]
  4.12 Decomposition reliability by model               [H7]
  4.13 Pareto frontier (accuracy vs cost)               [RQ2, H6]
"""
import os
import random
import statistics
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
MODELS = ("DeepSeek-V3", "Qwen3", "Nova-Lite")
HYB = ("A", "B", "F", "F-seq")
DEN = ("A-minus", "B-minus", "F-minus", "F-seq-minus")
ALL = HYB + DEN
LABEL = {"A": "Single-pass", "B": "Iterative", "F": "Parallel-decomp", "F-seq": "Sequential-decomp"}
MAX_STEPS = 5
DSN = os.environ["DATABASE_URL"].replace("postgresql+psycopg://", "postgresql://")


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def fmt(v, d=3):
    return "—" if v != v else f"{v:.{d}f}"


def boot_ci(vals, iters=10000, seed=42, lo=2.5, hi=97.5):
    """Percentile bootstrap CI for a mean. Descriptive interval, not a hypothesis test."""
    if not vals:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    n = len(vals)
    means = []
    for _ in range(iters):
        means.append(sum(vals[rng.randrange(n)] for _ in range(n)) / n)
    means.sort()
    return (means[int(iters * lo / 100)], means[min(iters - 1, int(iters * hi / 100))])


with psycopg.connect(DSN) as conn, conn.cursor() as cur:
    cur.execute("""
        SELECT r.experiment_id, r.system, r.query_id, r.is_correct, r.answer,
               r.retrieved_chunk_ids, r.all_retrieved_chunk_ids, r.n_steps,
               r.tokens_in, r.tokens_out, r.cost_usd, r.latency_ms,
               q.relevant_chunk_ids, q.ground_truth, q.metadata
        FROM runs r JOIN queries q ON q.id = r.query_id
        WHERE r.experiment_id = ANY(%s) AND r.system = ANY(%s)
    """, (list(EXPERIMENTS), list(ALL)))
    cells = defaultdict(list)
    for (eid, s, qid, corr, ans, ret, allret, steps, ti, to, cost, lat,
         rel, gt, meta) in cur.fetchall():
        ds, model = EXPERIMENTS[eid]
        ret, rel, meta = ret or [], rel or [], meta or {}
        gold = {_article_id(g) for g in rel}
        ctx = {_article_id(c) for c in ret}
        uni = {_article_id(c) for c in (allret or [])} | ctx
        golds = [gt] + [a for a in (meta.get("answer_aliases") or []) if a]
        pred = ans or ""
        cells[(ds, model, s)].append(dict(
            qid=qid, qtype=meta.get("question_type"),
            hit4=hit_at_k(ret, rel, 4), hit10=hit_at_k(ret, rel, 10),
            mrr=reciprocal_rank_at_k(ret, rel, 10), map=average_precision_at_k(ret, rel, 10),
            p5=precision_at_k(ret, rel, 5), r5=recall_at_k(ret, rel, 5),
            r10=recall_at_k(ret, rel, 10), r20=recall_at_k(ret, rel, 20),
            acc=bool(corr),
            f1=max((token_f1(pred, g) for g in golds), default=0.0) if pred else 0.0,
            em=max((exact_match(pred, g) for g in golds), default=False) if pred else False,
            steps=steps or 0, tok=(ti or 0) + (to or 0), ti=ti or 0, to=to or 0,
            cost=float(cost or 0), lat=lat or 0, failed=ans is None,
            complete=bool(gold) and gold <= ctx,
            in_union=bool(gold) and gold <= uni, has_gold=bool(gold),
        ))

P = print
P("# Chapter 4 — Evaluation results\n")
P("All figures computed from the final matrix (MuSiQue exp 50/51/53, n=150; MultiHop-RAG exp "
  "54/56/57, n=200) using `api/src/evaluation/metrics.py`. Retrieval measures score the ranked "
  "answering context actually shown to the generator; passage IDs map to parent articles via "
  "`_article_id`. `-minus` systems use dense-kNN-only retrieval; all others use hybrid "
  "BM25+dense+RRF+cross-encoder rerank. Descriptive measures only — no significance claims (§1.7).\n")

# ---------- 4.1 headline ----------
P("\n## 4.1 Headline accuracy\n")
P("*Table 4.1 — answer accuracy by orchestration strategy, substrate, model and dataset.*\n")
P("| Dataset | Model | Substrate | Single-pass | Iterative | Parallel-decomp | Sequential-decomp |")
P("|---|---|---|---:|---:|---:|---:|")
for ds in ("MuSiQue", "MultiHop"):
    for m in MODELS:
        for arm, group in (("Hybrid", HYB), ("Dense-only", DEN)):
            vals = [mean([x["acc"] for x in cells.get((ds, m, s), [])]) for s in group]
            best = max(vals)
            cellstr = " | ".join(f"**{v:.3f}**" if v == best else f"{v:.3f}" for v in vals)
            P(f"| {ds} | {m} | {arm} | {cellstr} |")
P("\n*Bold = best strategy within that row (dataset × model × substrate).*")

# ---------- 4.2 retrieval ----------
P("\n\n## 4.2 Retrieval quality\n")
P("*Table 4.2 — retrieval measures over the answering context. Hits@k = ≥1 gold article in top-k "
  "(MultiHop-RAG / Ammann convention); MRR@10 and MAP@10 comparable to Tang & Yang (2024).*\n")
P("| Dataset | Model | System | n | Hits@4 | Hits@10 | MRR@10 | MAP@10 | P@5 | R@5 | R@10 | R@20 |")
P("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
for ds in ("MuSiQue", "MultiHop"):
    for m in MODELS:
        for s in ALL:
            r = cells.get((ds, m, s))
            if not r:
                continue
            P(f"| {ds} | {m} | {s} | {len(r)} | " + " | ".join(fmt(mean([x[k] for x in r])) for k in
              ("hit4", "hit10", "mrr", "map", "p5", "r5", "r10", "r20")) + " |")

# ---------- 4.3 answer ----------
P("\n\n## 4.3 Answer quality\n")
P("*Table 4.3 — accuracy = alias-aware containment (primary); token-F1 = SQuAD-style, comparable to "
  "Ammann et al. answer-F1; EM = strict equality; Fail% = runs that errored (counted wrong).*\n")
P("| Dataset | Model | System | n | Accuracy | 95% CI (bootstrap) | Token-F1 | EM | Fail% |")
P("|---|---|---|---:|---:|:---:|---:|---:|---:|")
for ds in ("MuSiQue", "MultiHop"):
    for m in MODELS:
        for s in ALL:
            r = cells.get((ds, m, s))
            if not r:
                continue
            lo, hi = boot_ci([1.0 if x["acc"] else 0.0 for x in r])
            P(f"| {ds} | {m} | {s} | {len(r)} | {mean([x['acc'] for x in r]):.3f} | "
              f"[{lo:.3f}, {hi:.3f}] | " + " | ".join(fmt(mean([x[k] for x in r])) for k in
              ("f1", "em", "failed")) + " |")
P("\n*Intervals are 10,000-resample percentile bootstraps over the query sample (seed 42). They "
  "describe the precision of each estimate; they are not used for hypothesis testing (§1.7).*")

# ---------- 4.4 cost ----------
P("\n\n## 4.4 Cost and efficiency\n")
P("*Table 4.4 — per-query cost and effort. $/100 correct = cost per correct answer × 100. "
  "Cohere Rerank is metered separately and NOT included in cost_usd.*\n")
P("| Dataset | Model | System | Steps | Tok-in | Tok-out | Tok-total | $/query | $/100 correct | Latency p50 (ms) |")
P("|---|---|---|---:|---:|---:|---:|---:|---:|---:|")
for ds in ("MuSiQue", "MultiHop"):
    for m in MODELS:
        for s in ALL:
            r = cells.get((ds, m, s))
            if not r:
                continue
            ncorr = sum(x["acc"] for x in r)
            cpc = (sum(x["cost"] for x in r) / ncorr * 100) if ncorr else float("nan")
            P(f"| {ds} | {m} | {s} | {mean([x['steps'] for x in r]):.2f} | "
              f"{mean([x['ti'] for x in r]):.0f} | {mean([x['to'] for x in r]):.0f} | "
              f"{mean([x['tok'] for x in r]):.0f} | {mean([x['cost'] for x in r]):.5f} | "
              f"{fmt(cpc)} | {statistics.median([x['lat'] for x in r]):.0f} |")

# ---------- 4.5 substrate ----------
P("\n\n## 4.5 Retrieval substrate main effect  [H5]\n")
P("*Table 4.5 — hybrid minus dense-only, holding orchestration constant.*\n")
P("| Dataset | Model | Orchestration | Hits@10 hyb | dense | Δ | MRR@10 hyb | dense | Δ | "
  "MAP@10 Δ | Acc hyb | dense | Δ |")
P("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
wins = tot = 0
for ds in ("MuSiQue", "MultiHop"):
    for m in MODELS:
        for s in HYB:
            h, d = cells.get((ds, m, s)), cells.get((ds, m, s + "-minus"))
            if not h or not d:
                continue
            tot += 1
            ha, da = mean([x["acc"] for x in h]), mean([x["acc"] for x in d])
            if ha > da:
                wins += 1
            P(f"| {ds} | {m} | {LABEL[s]} | {mean([x['hit10'] for x in h]):.3f} | "
              f"{mean([x['hit10'] for x in d]):.3f} | {mean([x['hit10'] for x in h])-mean([x['hit10'] for x in d]):+.3f} | "
              f"{mean([x['mrr'] for x in h]):.3f} | {mean([x['mrr'] for x in d]):.3f} | "
              f"{mean([x['mrr'] for x in h])-mean([x['mrr'] for x in d]):+.3f} | "
              f"{mean([x['map'] for x in h])-mean([x['map'] for x in d]):+.3f} | "
              f"{ha:.3f} | {da:.3f} | {ha-da:+.3f} |")
P(f"\n**Hybrid > dense-only on accuracy in {wins} of {tot} cells.**")

# ---------- 4.6 orchestration within substrate ----------
P("\n\n## 4.6 Orchestration effect within each substrate  [H1a, H1b]\n")
P("*Table 4.6 — each strategy against the single-pass baseline of its own arm.*\n")
P("| Dataset | Model | Substrate | System | Accuracy | Δ vs single-pass | MRR@10 | R@20 | Tokens | × tokens |")
P("|---|---|---|---|---:|---:|---:|---:|---:|---:|")
for ds in ("MuSiQue", "MultiHop"):
    for m in MODELS:
        for arm, base, group in (("Hybrid", "A", HYB), ("Dense-only", "A-minus", DEN)):
            b = cells.get((ds, m, base))
            if not b:
                continue
            ba, bt = mean([x["acc"] for x in b]), mean([x["tok"] for x in b])
            for s in group:
                r = cells.get((ds, m, s))
                if not r:
                    continue
                a, t = mean([x["acc"] for x in r]), mean([x["tok"] for x in r])
                P(f"| {ds} | {m} | {arm} | {s} | {a:.3f} | {a-ba:+.3f} | "
                  f"{mean([x['mrr'] for x in r]):.3f} | {mean([x['r20'] for x in r]):.3f} | "
                  f"{t:.0f} | {t/bt:.2f}× |")

# ---------- 4.7 substitution ----------
P("\n\n## 4.7 Substitution: orchestration versus substrate investment  [H1b — central result]\n")
P("*Table 4.7 — the substrate gap under single-pass, and how much of it each orchestration "
  "recovers WITHOUT upgrading the retriever. Recovery = (X-minus − A-minus) / (A − A-minus).*\n")
P("| Dataset | Model | A (hybrid) | A-minus (dense) | Substrate gap | Strategy | Dense-arm acc | Recovery |")
P("|---|---|---:|---:|---:|---|---:|---:|")
for ds in ("MuSiQue", "MultiHop"):
    for m in MODELS:
        A, Am = cells.get((ds, m, "A")), cells.get((ds, m, "A-minus"))
        if not A or not Am:
            continue
        a, am = mean([x["acc"] for x in A]), mean([x["acc"] for x in Am])
        gap = a - am
        for s in ("B-minus", "F-minus", "F-seq-minus"):
            r = cells.get((ds, m, s))
            if not r:
                continue
            v = mean([x["acc"] for x in r])
            rec = (v - am) / gap * 100 if abs(gap) > 1e-9 else float("nan")
            P(f"| {ds} | {m} | {a:.3f} | {am:.3f} | {gap:+.3f} | {s} | {v:.3f} | "
              f"{'—' if rec != rec else f'{rec:.0f}%'} |")

P("\n*Table 4.7b — the same contrast summarised: orchestration gain by substrate.*\n")
P("| Dataset | Strategy | Mean Δ on HYBRID arm | Mean Δ on DENSE arm | Difference |")
P("|---|---|---:|---:|---:|")
for ds in ("MuSiQue", "MultiHop"):
    for s in ("B", "F", "F-seq"):
        dh, dd = [], []
        for m in MODELS:
            A, Am = cells.get((ds, m, "A")), cells.get((ds, m, "A-minus"))
            X, Xm = cells.get((ds, m, s)), cells.get((ds, m, s + "-minus"))
            if not all((A, Am, X, Xm)):
                continue
            dh.append(mean([x["acc"] for x in X]) - mean([x["acc"] for x in A]))
            dd.append(mean([x["acc"] for x in Xm]) - mean([x["acc"] for x in Am]))
        if dh:
            P(f"| {ds} | {LABEL[s]} | {mean(dh):+.3f} | {mean(dd):+.3f} | {mean(dd)-mean(dh):+.3f} |")

# ---------- 4.8 by question type ----------
P("\n\n## 4.8 Accuracy by question type and hop depth  [RQ1]\n")
P("*Table 4.8 — hybrid arm, pooled over the three models.*\n")
P("| Dataset | Question type | n per model | Single-pass | Iterative | Parallel | Sequential | Best |")
P("|---|---|---:|---:|---:|---:|---:|---|")
for ds in ("MuSiQue", "MultiHop"):
    qts = sorted({x["qtype"] for m in MODELS for x in cells.get((ds, m, "A"), []) if x["qtype"]})
    for qt in qts:
        row, vals = [], {}
        for s in HYB:
            rs = [x for m in MODELS for x in cells.get((ds, m, s), []) if x["qtype"] == qt]
            vals[s] = mean([x["acc"] for x in rs])
            row.append(len(rs) // 3)
        best = max(vals, key=lambda k: vals[k])
        P(f"| {ds} | {qt} | {row[0]} | " + " | ".join(f"{vals[s]:.3f}" for s in HYB) +
          f" | {LABEL[best]} |")

# ---------- 4.9 rank stability ----------
P("\n\n## 4.9 Strategy ranking by model  [H4]\n")
P("*Table 4.9 — hybrid arm; strategies ordered best→worst by accuracy within each cell.*\n")
P("| Dataset | Model | Rank 1 | Rank 2 | Rank 3 | Rank 4 |")
P("|---|---|---|---|---|---|")
for ds in ("MuSiQue", "MultiHop"):
    for m in MODELS:
        order = sorted(HYB, key=lambda s: -mean([x["acc"] for x in cells.get((ds, m, s), [])]))
        P(f"| {ds} | {m} | " + " | ".join(
            f"{LABEL[s]} ({mean([x['acc'] for x in cells[(ds, m, s)]]):.3f})" for s in order) + " |")

# ---------- 4.10 evidence + failure attribution ----------
P("\n\n## 4.10 Evidence found versus delivered, and failure attribution  [RQ4, Gap 3]\n")
P("*Table 4.10 — complete-gold rate in the union of everything retrieved vs in the answering "
  "context. The gap is evidence found and then evicted by the 20-chunk budget. "
  "MultiHop null_query excluded (no gold by construction).*\n")
P("| Dataset | Model | System | Found (union) | Delivered (context) | Evicted | Accuracy |")
P("|---|---|---|---:|---:|---:|---:|")
for ds in ("MuSiQue", "MultiHop"):
    for m in MODELS:
        for s in HYB:
            r = [x for x in cells.get((ds, m, s), [])
                 if x["has_gold"] and not (ds == "MultiHop" and x["qtype"] == "null_query")]
            if not r:
                continue
            u, c = mean([x["in_union"] for x in r]), mean([x["complete"] for x in r])
            P(f"| {ds} | {m} | {s} | {u:.3f} | {c:.3f} | {u-c:+.3f} | "
              f"{mean([x['acc'] for x in r]):.3f} |")

P("\n*Table 4.10b — failure attribution for the iterative agent, by termination mode. "
  "SEARCH = gold never assembled (more steps might help); BUDGET = gold found then evicted; "
  "GENERATE = gold delivered, answer still wrong.*\n")
P("| Dataset | Model | Termination | n | Errors | SEARCH | BUDGET | GENERATE |")
P("|---|---|---|---:|---:|---:|---:|---:|")
for ds in ("MuSiQue", "MultiHop"):
    for m in MODELS:
        rs = [x for x in cells.get((ds, m, "B"), [])
              if x["has_gold"] and not (ds == "MultiHop" and x["qtype"] == "null_query")]
        for lab, pred in (("Self (<5)", lambda x: x["steps"] < MAX_STEPS),
                          ("Budget-forced (=5)", lambda x: x["steps"] >= MAX_STEPS)):
            g = [x for x in rs if pred(x)]
            errs = [x for x in g if not x["acc"]]
            if not errs:
                continue
            se = sum(1 for x in errs if not x["in_union"])
            bu = sum(1 for x in errs if x["in_union"] and not x["complete"])
            ge = sum(1 for x in errs if x["complete"])
            P(f"| {ds} | {m} | {lab} | {len(g)} | {len(errs)} | {se/len(errs):.1%} | "
              f"{bu/len(errs):.1%} | {ge/len(errs):.1%} |")

P("\n*Table 4.10c — the generation ceiling. Restricted to queries where the COMPLETE gold evidence "
  "reached the generator: how often the answer is still wrong. 'Unconverted' = the generator had "
  "everything it needed and failed to connect it. MultiHop null_query excluded.*\n")
P("| Dataset | Model | System | n with complete gold | Accuracy given gold | **Unconverted** | "
  "Acc without complete gold | Evidence value |")
P("|---|---|---|---:|---:|---:|---:|---:|")
for ds in ("MuSiQue", "MultiHop"):
    for m in MODELS:
        for s in HYB:
            r = [x for x in cells.get((ds, m, s), [])
                 if x["has_gold"] and not (ds == "MultiHop" and x["qtype"] == "null_query")]
            got = [x for x in r if x["complete"]]
            notgot = [x for x in r if not x["complete"]]
            if not got:
                continue
            ag, an = mean([x["acc"] for x in got]), mean([x["acc"] for x in notgot])
            P(f"| {ds} | {m} | {s} | {len(got)} | {ag:.3f} | **{1-ag:.3f}** | "
              f"{fmt(an)} | {fmt(ag-an) if an == an else '—'} |")

P("\n*Table 4.10d — share of ALL errors that occurred with the complete gold evidence already in "
  "context (i.e. attributable to generation, not retrieval).*\n")
P("| Dataset | Model | Single-pass | Iterative | Parallel-decomp | Sequential-decomp |")
P("|---|---|---:|---:|---:|---:|")
for ds in ("MuSiQue", "MultiHop"):
    for m in MODELS:
        row = []
        for s in HYB:
            r = [x for x in cells.get((ds, m, s), [])
                 if x["has_gold"] and not (ds == "MultiHop" and x["qtype"] == "null_query")]
            errs = [x for x in r if not x["acc"]]
            row.append(mean([x["complete"] for x in errs]) if errs else float("nan"))
        P(f"| {ds} | {m} | " + " | ".join(fmt(v) for v in row) + " |")

# ---------- 4.11 termination ----------
P("\n\n## 4.11 Termination behaviour and selective answering  [RQ4]\n")
P("*Table 4.11 — the iterative agent split by whether it stopped on its own or exhausted its "
  "budget. Single-pass has no termination decision (always one retrieval); its columns report "
  "accuracy on THE SAME queries, as a difficulty control.*\n")
P("| Dataset | Model | B subset | n | Coverage | Accuracy B | Accuracy A (same queries) | Δ |")
P("|---|---|---|---:|---:|---:|---:|---:|")
for ds in ("MuSiQue", "MultiHop"):
    for m in MODELS:
        A = {x["qid"]: x for x in cells.get((ds, m, "A"), [])}
        B = {x["qid"]: x for x in cells.get((ds, m, "B"), [])}
        keys = set(A) & set(B)
        if not keys:
            continue
        for lab, pred in (("Self-terminated", lambda q: B[q]["steps"] < MAX_STEPS),
                          ("Budget-forced", lambda q: B[q]["steps"] >= MAX_STEPS)):
            qs = [q for q in keys if pred(q)]
            if not qs:
                continue
            ab, aa = mean([B[q]["acc"] for q in qs]), mean([A[q]["acc"] for q in qs])
            P(f"| {ds} | {m} | {lab} | {len(qs)} | {len(qs)/len(keys):.1%} | {ab:.3f} | "
              f"{aa:.3f} | {ab-aa:+.3f} |")

# ---------- 4.12 decomposition reliability ----------
P("\n\n## 4.12 Decomposition reliability by model  [H7]\n")
P("*Table 4.12 — share of queries where the decomposer emitted no sub-questions (n_steps = 1), "
  "meaning the strategy silently degrades to single-pass.*\n")
P("| Dataset | Model | System | Empty decomposition | Decomposed | Acc when empty | Acc when decomposed |")
P("|---|---|---|---:|---:|---:|---:|")
for ds in ("MuSiQue", "MultiHop"):
    for m in MODELS:
        for s in ("F", "F-seq"):
            r = cells.get((ds, m, s))
            if not r:
                continue
            e = [x for x in r if x["steps"] == 1]
            dcmp = [x for x in r if x["steps"] > 1]
            P(f"| {ds} | {m} | {s} | {len(e)/len(r):.1%} | {len(dcmp)/len(r):.1%} | "
              f"{fmt(mean([x['acc'] for x in e]))} | {fmt(mean([x['acc'] for x in dcmp]))} |")

# ---------- 4.14 external comparison ----------
def ext_row(ds, m, s):
    r = cells.get((ds, m, s), [])
    return (mean([x["hit4"] for x in r]), mean([x["hit10"] for x in r]),
            mean([x["mrr"] for x in r]), mean([x["map"] for x in r]))


P("\n\n## 4.14 Comparison with published MultiHop-RAG results\n")
P("*Table 4.14 — this study's retrieval measures against published figures on the same benchmark. "
  "All rows retrieve over ~256-token passages with URL-keyed gold, so Hits@k and MRR@10 are "
  "defined identically; see the caveats below before drawing conclusions.*\n")
P("| Source | Retrieval substrate | Orchestration | Hits@4 | Hits@10 | MRR@10 | MAP@10 |")
P("|---|---|---|---:|---:|---:|---:|")
P("| Ammann, Golde & Akbik (2025) | dense FAISS (bge-large) **+ bge-reranker-large** | "
  "decomposition + rerank | — | 0.872 | 0.635 | — |")
P("| Multi-Meta-RAG (Poliakov & Shvai, 2024) | dense + LLM metadata filtering | none | — | — | "
  "0.675 | — |")
P("| Multi-Meta-RAG baseline (ibid.) | dense | none | — | — | 0.602 | — |")
for m in MODELS:
    h4, h10, mr, mp = ext_row("MultiHop", m, "A")
    P(f"| **This study** ({m}) | hybrid BM25+dense+RRF+rerank | **none (single-pass)** | "
      f"{h4:.3f} | {h10:.3f} | **{mr:.3f}** | {mp:.3f} |")
for m in MODELS:
    h4, h10, mr, mp = ext_row("MultiHop", m, "A-minus")
    P(f"| This study ({m}) | dense kNN only, **no reranker** | none (single-pass) | "
      f"{h4:.3f} | {h10:.3f} | {mr:.3f} | {mp:.3f} |")
for m in MODELS:
    h4, h10, mr, mp = ext_row("MultiHop", m, "F-minus")
    P(f"| This study ({m}) | dense kNN only, **no reranker** | parallel decomposition | "
      f"{h4:.3f} | {h10:.3f} | {mr:.3f} | {mp:.3f} |")

P("""
**Reading.** The tuned hybrid substrate carrying **no orchestration at all** reaches MRR@10 0.764–0.769,
above the 0.635 reported for a decomposition-plus-reranking pipeline over a dense substrate, and above
the 0.675 of metadata-filtered dense retrieval. Within this study, adding decomposition to the weakened
dense arm raises MRR@10 from 0.486 to 0.491–0.507 — the same direction Ammann et al. report, at smaller
magnitude — while the substrate change alone contributes +0.278 to +0.283. The external comparison
therefore places the substitution finding against an independent reference point: the orchestration
gains published in this literature are of a size that substrate engineering supplies outright.

**Caveats — state these wherever the comparison is used.**

1. **The dense arms are not equivalent.** Ammann et al.'s dense pipeline includes a cross-encoder
   reranker (bge-reranker-large); this study's `-minus` arm has **no reranker at all**, and is therefore
   a weaker substrate than theirs. Their 0.635 is not a lower bound on unorchestrated dense retrieval.
2. **Different components throughout**: embedding model (BAAI/llm-embedder here vs bge-large-en-v1.5),
   reranker (Cohere Rerank 3.5 vs bge-reranker-large), generator, and decoding temperature
   (0 here; reported as 0.8 for Ammann et al., a detail verified from a single reading of the paper and
   requiring confirmation against the published PDF before citation).
3. **Different query samples.** This study evaluates a 200-question seeded stratified subset; published
   figures are over their own evaluation sets. Sampling differences of a few points are expected.
4. **Comparable on granularity and gold.** Both retrieve ~256-token passages scored against URL-keyed
   gold articles, which is the axis that most often invalidates such comparisons; it holds here.
5. Figures for Ammann et al. and Multi-Meta-RAG are as reported in those papers and are **not**
   re-computed by this study; Multi-Meta-RAG's relative Hits@4 gain differs between its arXiv and
   Springer versions, so the version cited should be stated.
""")

# ---------- 4.13 pareto ----------
P("\n\n## 4.13 Accuracy–cost Pareto frontier  [RQ2, H6]\n")
P("*Table 4.13 — all 8 systems × 3 models per dataset, ranked by accuracy. A configuration is "
  "dominated if another achieves ≥ accuracy at ≤ cost.*\n")
for ds in ("MuSiQue", "MultiHop"):
    pts = []
    for m in MODELS:
        for s in ALL:
            r = cells.get((ds, m, s))
            if not r:
                continue
            pts.append((f"{m} / {s}", mean([x["acc"] for x in r]), mean([x["cost"] for x in r])))
    P(f"\n**{ds}**\n")
    P("| Configuration | Accuracy | $/query | Pareto |")
    P("|---|---:|---:|---|")
    for name, a, c in sorted(pts, key=lambda t: -t[1]):
        dominated = any(a2 >= a and c2 <= c and (a2 > a or c2 < c) for _, a2, c2 in pts)
        P(f"| {name} | {a:.3f} | {c:.5f} | {'—' if dominated else '**on frontier**'} |")
