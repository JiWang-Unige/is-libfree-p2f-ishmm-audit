#!/usr/bin/env python3
"""Post-hoc diagnostic (not in PREREG; F-14): boundary from a copy-majority vote instead of cov > 0.
For each S-elem event, body cov = median cov over [b0, b1); walk outward/inward from the truth-overlapping cov>0 run
and place each boundary at the first/last position with cov >= f * body cov. acc2/acc10 for f in a grid.
Uses truth only to pick the run (like the event-centred best-overlap rule) and the body median (oracle-ish, flagged).
Usage: d02_cov_vote.py <selem_events.tsv> <tracks_dir> <out.tsv> [truthfree]
(truthfree: body cov = median cov of the cov>0 run itself, no truth coordinates used for the threshold)"""
import sys
import numpy as np, pandas as pd
ev, td, out = sys.argv[1:4]; TF = len(sys.argv) > 4 and sys.argv[4] == "truthfree"
E = pd.read_csv(ev, sep="\t")
FR = [0.0, 0.25, 0.5, 0.75]
R = []
for g, sub in E.groupby("genome"):
    cov = np.load(f"{td}/{g}.npz")["cov"].astype(np.int32); N = len(cov)
    for e in sub.itertuples():
        b0, b1 = int(e.b0), int(e.b1)
        body = cov[b0:b1]; m_or = np.median(body) if len(body) else 0
        # truth-free body estimate: median cov inside the cov>0 run that overlaps the event centre (TF mode)
        on0 = cov > 0; m_tf = 0
        if on0[b0:b1].any():
            idx = np.flatnonzero(on0[b0:b1]) + b0; c = idx[np.argmin(np.abs(idx - (b0 + b1) // 2))]
            lo = c
            while lo > 0 and on0[lo - 1]: lo -= 1
            hi = c + 1
            while hi < N and on0[hi]: hi += 1
            m_tf = np.median(cov[lo:hi])
        m = m_tf if TF else m_or
        row = dict(ev=e.ev, family=e.family, body_cov=m)
        for f in FR:
            thr = max(1, f * m)
            on = cov >= thr
            if not on[b0:b1].any(): row[f"dL_{f}"] = np.nan; row[f"dR_{f}"] = np.nan; continue
            # run containing the most covered truth position nearest the centre
            idx = np.flatnonzero(on[b0:b1]) + b0
            c = idx[np.argmin(np.abs(idx - (b0 + b1) // 2))]
            lo = c
            while lo > 0 and on[lo - 1]: lo -= 1
            hi = c + 1
            while hi < N and on[hi]: hi += 1
            row[f"dL_{f}"] = lo - b0; row[f"dR_{f}"] = hi - b1
        R.append(row)
D = pd.DataFrame(R); D.to_csv(out, sep="\t", index=False)
print("events", len(D), "median body cov", D.body_cov.median())
for f in FR:
    dl, dr = D[f"dL_{f}"], D[f"dR_{f}"]
    ok = dl.notna()
    print(f"f={f}: acc2 {((dl.abs() <= 2) & (dr.abs() <= 2)).mean():.3f}  acc10 {((dl.abs() <= 10) & (dr.abs() <= 10)).mean():.3f}"
          f"  med dL {dl[ok].median():.1f} dR {dr[ok].median():.1f}")
