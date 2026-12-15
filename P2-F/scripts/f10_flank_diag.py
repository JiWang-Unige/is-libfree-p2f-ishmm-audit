#!/usr/bin/env python3
"""R1 §5.1 diagnostic: does copy consistency extend past the true IS boundary?
For every S-elem event: per-position consistency of the partner bases (all available slots must match) at
offsets -30..+10 around b0 (outside = negative) and -10..+30 around b1 (outside = positive), and the conserved-flank
length (consecutive positions outside the body where >= 1 partner exists and all partners match). Correlates the
model's outward error (U1: -dL at the left, dR at the right) with the conserved-flank length (Spearman).
Usage: f10_flank_diag.py <events.tsv> <tracks_dir> <pred_events.tsv> <out_prefix>"""
import sys
import numpy as np, pandas as pd
from scipy.stats import spearmanr
evf, td, pf, out = sys.argv[1:5]
EV = pd.read_csv(evf, sep="\t"); P = pd.read_csv(pf, sep="\t"); P = P[P.method == "U1"].set_index("ev")
OFF_L = np.arange(-30, 11); OFF_R = np.arange(-10, 31)
rows, curves = [], []
for g, ge in EV.groupby("genome"):
    z = np.load(f"{td}/{g}.npz"); s = z["seq"]; c = z["cpb"]; N = len(s)
    def cons(t):
        if t < 0 or t >= N: return np.nan
        m = c[t] < 4
        return float((c[t][m] == s[t]).all()) if m.any() else np.nan
    for e in ge.itertuples():
        L = [cons(e.b0 + o) for o in OFF_L]            # position b0+o ; o<0 is outside (flank)
        R = [cons(e.b1 - 1 + o) for o in OFF_R]        # last body base is b1-1 ; o>0 is outside
        def run(vals):
            n = 0
            for v in vals:
                if v == 1.0: n += 1
                else: break
            return n
        fl = run([cons(e.b0 - k) for k in range(1, 41)]); fr = run([cons(e.b1 - 1 + k) for k in range(1, 41)])
        p = P.loc[e.ev] if e.ev in P.index else None
        rows.append(dict(ev=e.ev, family=e.family, flank_cons_L=fl, flank_cons_R=fr,
                         out_err_L=(-p.dL if p is not None and p.called == 1 else np.nan),
                         out_err_R=(p.dR if p is not None and p.called == 1 else np.nan)))
        curves.append(dict(ev=e.ev, family=e.family, **{f"L{o}": v for o, v in zip(OFF_L, L)}, **{f"R{o}": v for o, v in zip(OFF_R, R)}))
D = pd.DataFrame(rows); C = pd.DataFrame(curves)
D.to_csv(out + "_events.tsv", sep="\t", index=False)
C.drop(columns="ev").groupby("family").mean(numeric_only=True).assign(n=C.groupby("family").size()).to_csv(
    out + "_curve_by_family.tsv", sep="\t", float_format="%.3f")
C.drop(columns=["ev", "family"]).mean().to_frame("all").T.to_csv(out + "_curve_all.tsv", sep="\t", float_format="%.3f")
res = []
for side in "LR":
    d = D[[f"flank_cons_{side}", f"out_err_{side}"]].dropna()
    rho, p = spearmanr(d.iloc[:, 0], d.iloc[:, 1]) if len(d) > 5 else (np.nan, np.nan)
    res.append(dict(side=side, n=len(d), spearman=rho, p=p, median_flank_cons=d.iloc[:, 0].median(),
                    median_out_err=d.iloc[:, 1].median()))
fam = D.groupby("family")[["flank_cons_L", "flank_cons_R", "out_err_L", "out_err_R"]].median().assign(n=D.groupby("family").size())
pd.DataFrame(res).to_csv(out + "_corr.tsv", sep="\t", index=False, float_format="%.3f")
fam.to_csv(out + "_family.tsv", sep="\t", float_format="%.1f")
print(pd.DataFrame(res).to_string(index=False)); print(fam.sort_values("n", ascending=False).head(15).to_string())
