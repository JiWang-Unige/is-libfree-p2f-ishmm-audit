#!/usr/bin/env python3
"""Post-hoc (F-14): paired cluster bootstrap of the truth-free copy-vote boundary (d02, f in grid) vs maxB12 and U2
on S-elem acc2. Same bootstrap as f05 (elem_cl_v1, 10,000, seed 20261209). f is chosen post hoc (4 values): reported
as an upper-leaning exploratory number, not a preregistered comparison.
Usage: d03_vote_vs_maxb12.py <d02_tf.tsv> <seed1 pred_events.tsv> <p2a pred.tsv> <selem_events.tsv>"""
import sys
import numpy as np, pandas as pd
d02, pe, p2a, sel = sys.argv[1:5]
V = pd.read_csv(d02, sep="\t").set_index("ev"); S = pd.read_csv(sel, sep="\t").set_index("ev")
P = pd.read_csv(pe, sep="\t"); A = pd.read_csv(p2a, sep="\t")
evs = sorted(S.index); cl = S.loc[evs, "elem_cl_v1"].values
mx = A[A.method == "maxB12"].set_index("ev").c2.reindex(evs).fillna(0).values
u2 = P[P.method == "U2"].set_index("ev").c2.reindex(evs).fillna(0).values
uc = np.unique(cl); ix = [np.flatnonzero(cl == c) for c in uc]; rng = np.random.default_rng(20261209)
B = [np.concatenate([ix[j] for j in rng.integers(0, len(uc), len(uc))]) for _ in range(10000)]
def boot(d):
    b = np.array([d[i].mean() for i in B]) * 100
    return d.mean() * 100, np.percentile(b, 2.5), np.percentile(b, 97.5)
for f in ["0.0", "0.25", "0.5", "0.75"]:
    dl, dr = V.loc[evs, f"dL_{f}"].values, V.loc[evs, f"dR_{f}"].values
    v = ((np.abs(dl) <= 2) & (np.abs(dr) <= 2)).astype(float)
    print(f"f={f}: acc2 {v.mean():.3f} | vote - maxB12 {boot(v - mx)} | vote - U2 {boot(v - u2)}")
