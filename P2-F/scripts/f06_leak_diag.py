#!/usr/bin/env python3
"""R1 P0-02 test 2: how much do the structural tracks at position t depend on x_t itself?
On a 300-kb chunk of one genome, flip x_t at 40 random positions (20 inside other-copy regions, 20 elsewhere),
recompute all tracks from scratch (self-BLAST + IR/TSD) and report, per track, the fraction of flips that change the
track value at t or within +-25 bp (cpb: any of the three partner slots). Usage: f06_leak_diag.py <genome.fna> <out.tsv>"""
import sys, os, tempfile
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import f00_tracks as T
fna, out = sys.argv[1:3]
seq = T.read_fasta(fna)
z0 = None
def tracks(s):
    with tempfile.NamedTemporaryFile("w", suffix=".fna", delete=False, dir=os.environ.get("TMPDIR", "/tmp")) as f:
        f.write(">c\n" + "".join("ACGTN"[i] for i in s) + "\n"); p = f.name
    rows = T.self_blast(p, len(s)); cpb, cov, _ = T.map_hsps(rows, s, len(s))
    irl, irr, tl, tr, _, _ = T.ir_tracks(s); os.remove(p)
    return dict(cov=cov, cpb=cpb, irl=irl, irr=irr, tsdl=tl, tsdr=tr)
# chunk with the most repeat coverage among 10 candidate windows
rng = np.random.default_rng(7); best = None
for st in rng.integers(0, len(seq) - 300000, 10):
    c = seq[st:st + 300000]; tc = tracks(c)
    if best is None or (tc["cov"] > 0).sum() > (best[1]["cov"] > 0).sum(): best = (st, tc, c)
st, base, chunk = best
inside = np.where(base["cov"] > 0)[0]; outside = np.where(base["cov"] == 0)[0]
pick = list(rng.choice(inside, min(20, len(inside)), replace=False)) + list(rng.choice(outside, 20, replace=False))
rows = []
for t in pick:
    s2 = chunk.copy(); s2[t] = (s2[t] + 1) % 4 if s2[t] < 4 else 0
    tt = tracks(s2)
    for k in base:
        rows.append(dict(pos=int(t), inside=bool(base["cov"][t] > 0), track=k,
                         changed_at_t=bool(np.any(base[k][t] != tt[k][t])),
                         changed_pm25=bool((base[k][max(0, t - 25):t + 26] != tt[k][max(0, t - 25):t + 26]).any())))
R = pd.DataFrame(rows); R.to_csv(out, sep="\t", index=False)
print(R.groupby(["track", "inside"])[["changed_at_t", "changed_pm25"]].mean().to_string())
