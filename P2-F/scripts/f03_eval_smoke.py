#!/usr/bin/env python3
"""Smoke evaluation of decoded IS segments against known elements.
Usage: f03_eval_smoke.py <segs.tsv> <truth.tsv> <tracks.npz> [genome_id_for_events]
truth.tsv: either synthetic truth (copy family b0 b1 ...) or splits_DP1_v1 rows (ev genome family b0 b1 ...),
filtered by genome when the 4th arg is given. 0-based half-open coordinates everywhere (R1 P0-01).
Prints one JSON line: occupancy, bp precision/recall (synthetic: vs all copies; real: recall vs events, precision
proxy = IS bp inside events or P2-A anchor loci +-2 kb), per-element acc0/2/10/50 by best-overlap segment."""
import sys, json
import numpy as np, pandas as pd

S = pd.read_csv(sys.argv[1], sep="\t"); T = pd.read_csv(sys.argv[2], sep="\t")
z = np.load(sys.argv[3]); N = len(z["seq"])
real = len(sys.argv) > 4
if real: T = T[T.genome == sys.argv[4]]
isb = np.zeros(N, bool)
for b0, b1 in zip(S.b0, S.b1): isb[b0:b1] = True
tb = np.zeros(N, bool)
for b0, b1 in zip(T.b0, T.b1): tb[b0:b1] = True
res = dict(n_seg=len(S), occupancy=round(isb.mean(), 4), truth_frac=round(tb.mean(), 4),
           bp_recall=round((isb & tb).sum() / max(1, tb.sum()), 3))
if real:
    ok = tb.copy(); a = z["anc"].astype(bool)
    idx = np.where(np.diff(np.concatenate([[0], a.astype(np.int8), [0]])))[0].reshape(-1, 2)
    for s, e in idx: ok[max(0, s - 2000):e + 2000] = True
    res["bp_prec_proxy"] = round((isb & ok).sum() / max(1, isb.sum()), 3)
else:
    res["bp_prec"] = round((isb & tb).sum() / max(1, isb.sum()), 3)
rows = []
sb0, sb1 = S.b0.values, S.b1.values
for _, r in T.iterrows():
    ov = np.minimum(sb1, r.b1) - np.maximum(sb0, r.b0)
    if len(ov) == 0 or ov.max() <= 0:
        rows.append(dict(fam=r.family, called=0, err=np.inf)); continue
    k = ov.argmax(); err = max(abs(sb0[k] - r.b0), abs(sb1[k] - r.b1))
    rows.append(dict(fam=r.family, called=1, err=err))
R = pd.DataFrame(rows)
for t in (0, 2, 10, 50): res[f"acc{t}"] = round((R.err <= t).mean(), 3)
res["called"] = round(R.called.mean(), 3)
res["by_fam_acc10"] = {f: round((g.err <= 10).mean(), 2) for f, g in R.groupby("fam")}
print(json.dumps(res))
