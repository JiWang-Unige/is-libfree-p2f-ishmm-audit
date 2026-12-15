#!/usr/bin/env python3
"""Post-hoc diagnostic (not in PREREG; F-14): do self-blastn HSP ends between IS copies extend past the truth
boundaries, and is the overhang genuinely homologous? For each S-elem event in the given genomes, take the
de-duplicated HSPs (same filters as f00) whose query span covers the event by >= 80%, and report the signed
overhang of the HSP ends beyond b0/b1 (0-based half-open) plus identity inside the overhang.
Usage: d01_hsp_overhang.py <selem_events.tsv> <fna_dir> <out.tsv> genome [genome ...]"""
import sys, os
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import f00_tracks as F

ev, fdir, out = sys.argv[1:4]; G = sys.argv[4:]
E = pd.read_csv(ev, sep="\t")
R = []
for g in G:
    fna = f"{fdir}/{g}__chr.fna"; seq = F.read_fasta(fna); N = len(seq)
    rows = F.dedupe(F.self_blast(fna, N))
    for e in E[E.genome == g].itertuples():
        b0, b1 = int(e.b0), int(e.b1)
        for r in rows:
            qs, qe = int(r[0]) - 1, int(r[1])                     # 0-based half-open
            ov = min(qe, b1) - max(qs, b0)
            if ov < 0.8 * (b1 - b0): continue
            qseq, sseq = r[6].strip(), r[7].strip()
            # identity inside the left / right overhang (alignment columns mapped to query positions outside [b0,b1))
            qpos = qs; inL = []; inR = []
            for a, b in zip(qseq, sseq):
                if a != "-":
                    if qpos < b0: inL.append(a == b)
                    elif qpos >= b1: inR.append(a == b)
                    qpos += 1
            R.append(dict(ev=e.ev, family=e.family, L_over=b0 - qs, R_over=qe - b1,
                          L_id=np.mean(inL) if inL else np.nan, R_id=np.mean(inR) if inR else np.nan,
                          pident=float(r[4]), hsp_len=int(r[5])))
D = pd.DataFrame(R); D.to_csv(out, sep="\t", index=False)
print(len(D), "HSPs over", D.ev.nunique(), "events")
print(D[["L_over", "R_over"]].describe(percentiles=[.1, .25, .5, .75, .9]).round(1).to_string())
for side in "LR":
    pos = D[D[f"{side}_over"] > 0]
    print(side, "overhang>0:", len(pos), "median id in overhang", round(pos[f"{side}_id"].median(), 3),
          "| overhang 1-15 bp:", int(((D[f'{side}_over'] > 0) & (D[f'{side}_over'] <= 15)).sum()))
