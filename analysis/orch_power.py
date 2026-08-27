"""Retrospective power / required-N for the McNemar orchestration contrasts.

Uses the OBSERVED discordance structure to ask: how many queries per model would
be needed to detect this effect at 80% power, uncorrected and Holm-corrected?
"""
import math
import os
import sys
from collections import defaultdict

sys.path.insert(0, "/app")
import psycopg
from src.evaluation.metrics import _article_id

EXPERIMENTS = {50: ("musique", "DeepSeek-V3"), 51: ("musique", "Qwen3"), 53: ("musique", "Nova-Lite"),
               54: ("multihop", "DeepSeek-V3"), 56: ("multihop", "Qwen3"), 57: ("multihop", "Nova-Lite")}
MODELS = ("DeepSeek-V3", "Qwen3", "Nova-Lite")
DSN = os.environ["DATABASE_URL"].replace("postgresql+psycopg://", "postgresql://")

# inverse normal CDF (Acklam) - avoids a scipy dependency
def z(p):
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00]
    pl = 0.02425
    if p < pl:
        q = math.sqrt(-2 * math.log(p))
        return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    if p > 1 - pl:
        return -z(1 - p)
    q = p - 0.5
    r = q * q
    return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1)


def required_n(b, c, n_pairs, alpha, power=0.80):
    m = b + c
    if m == 0 or b == c:
        return None
    p = max(b, c) / m
    psi = m / n_pairs
    za, zb = -z(alpha / 2), -z(1 - power)
    num = (za * 0.5 + zb * math.sqrt(p * (1 - p))) ** 2
    den = (p - 0.5) ** 2
    m_req = num / den
    return m_req / psi


with psycopg.connect(DSN) as conn, conn.cursor() as cur:
    cur.execute("""
        SELECT r.experiment_id, r.system, r.query_id, r.is_correct, r.retrieved_chunk_ids,
               q.relevant_chunk_ids, q.metadata->>'question_type' AS qtype
        FROM runs r JOIN queries q ON q.id = r.query_id WHERE r.experiment_id = ANY(%s)
    """, (list(EXPERIMENTS),))
    by = defaultdict(dict)
    for eid, s, qid, corr, ret, rel, qt in cur.fetchall():
        ds, model = EXPERIMENTS[eid]
        by[(ds, model, s)][qid] = dict(correct=bool(corr), qtype=qt)

print("=" * 112)
print("RETROSPECTIVE POWER — queries PER MODEL needed for 80% power on the pooled contrast")
print("  alpha=.05 uncorrected ; alpha=.0083 = Holm floor for a 6-test pooled family")
print("  (pooled n = 3 models x queries; per-model figure = pooled / 3)")
print("=" * 112)
print(f"{'dataset':9} {'contrast':12} {'b':>4} {'c':>4} {'disc%':>7} {'delta':>7} "
      f"{'N/model @.05':>13} {'N/model @Holm':>14} {'have':>6}")
print("-" * 112)
for ds in ("musique", "multihop"):
    have = 150 if ds == "musique" else 176
    for s in ("B", "F", "F-seq"):
        b = c = n = 0
        for m in MODELS:
            amap, xmap = by[(ds, m, "A")], by[(ds, m, s)]
            for q in set(amap) & set(xmap):
                if ds == "multihop" and amap[q]["qtype"] == "null_query":
                    continue
                n += 1
                if amap[q]["correct"] and not xmap[q]["correct"]:
                    b += 1
                elif not amap[q]["correct"] and xmap[q]["correct"]:
                    c += 1
        n05 = required_n(b, c, n, 0.05)
        nho = required_n(b, c, n, 0.05 / 6)
        f05 = f"{n05/3:13.0f}" if n05 else f"{'n/a':>13}"
        fho = f"{nho/3:14.0f}" if nho else f"{'n/a':>14}"
        print(f"{ds:9} {s+' vs A':12} {b:4d} {c:4d} {(b+c)/n*100:6.1f}% {(c-b)/n:+7.3f} "
              f"{f05} {fho} {have:6d}")
    print()

print("Read: 'N/model' is how many queries per model the SAME effect size would need to")
print("reach significance. Where it exceeds 'have', the study is underpowered for that")
print("contrast — the effect may be real but this sample cannot establish it.")
