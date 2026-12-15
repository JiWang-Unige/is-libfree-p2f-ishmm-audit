#!/usr/bin/env python3
"""Q3 (PREREG §5.5): target-genome fine-tuning vs equal-compute non-target continued training, from U1.
Picks the 10 S-elem genomes with the most hard-family events; for each: (a) train 100 more steps on the target,
(b) 100 more steps on one fixed non-target pool genome (not an S-elem genome); decode the target with both.
Usage: f11_q3.py <sets_dir> <u1_run_dir> <out_dir> <cores>   (calls f01 via subprocess; resumable)"""
import sys, os, subprocess, json
import pandas as pd
sd, u1, od, cores = sys.argv[1:5]; os.makedirs(od, exist_ok=True)
P = "/home/ji/envs/te_benchmark/bin/python"
S = pd.read_csv(f"{sd}/selem_events.tsv", sep="\t")
hard = S[S.family.isin(["IS110", "IS200_IS605", "IS630"])]
top = hard.genome.value_counts().head(10).index.tolist()
pool = [g for g in open(f"{sd}/pool_genomes.txt").read().split() if g not in set(S.genome)]
ctrl = pool[0]
json.dump(dict(targets=top, control_genome=ctrl), open(f"{od}/q3_design.json", "w"), indent=1)
def sh(cmd):
    subprocess.run(f"ulimit -v 16000000; taskset -c {cores} " + cmd, shell=True, check=True, executable="/bin/bash")
for g in top:
    for arm, src in (("target", g), ("control", ctrl)):
        R = f"{od}/{arm}_{g}"
        if not os.path.exists(f"{R}/segs/{g}.segs.tsv"):
            os.makedirs(f"{R}/segs", exist_ok=True)
            sh(f"{P} scripts/f01_ishmm.py train --level U1 --copyfac --tracks tracks/{src}.npz --out {R} --steps 100 "
               f"--threads 4 --seed 1 --lr 1e-3 --init {u1}/model.pt > {R}/train.out 2>&1")
            sh(f"{P} scripts/f01_ishmm.py decode --model {R}/model.pt --tracks tracks/{g}.npz --out {R}/segs/{g}.segs.tsv --threads 4 > {R}/decode.out 2>&1")
import numpy as np
rows = []
for g in top:
    ge = S[S.genome == g]
    for arm, d in (("U1", f"{u1}/segs"), ("target", f"{od}/target_{g}/segs"), ("control", f"{od}/control_{g}/segs")):
        Sg = pd.read_csv(f"{d}/{g}.segs.tsv", sep="\t"); s0, s1 = Sg.b0.values, Sg.b1.values
        for e in ge.itertuples():
            err = np.inf
            if len(s0):
                ov = np.minimum(s1, e.b1) - np.maximum(s0, e.b0); j = ov.argmax()
                if ov[j] > 0: err = max(abs(s0[j] - e.b0), abs(s1[j] - e.b1))
            rows.append(dict(genome=g, ev=e.ev, family=e.family, arm=arm, c2=err <= 2, c10=err <= 10))
R = pd.DataFrame(rows); R.to_csv(f"{od}/q3_events.tsv", sep="\t", index=False)
summ = R.groupby("arm")[["c2", "c10"]].mean().assign(n=R.groupby("arm").size())
hardm = R[R.family.isin(["IS110", "IS200_IS605", "IS630"])].groupby("arm")[["c2", "c10"]].mean()
summ.join(hardm, rsuffix="_hard").to_csv(f"{od}/q3_summary.tsv", sep="\t", float_format="%.4f")
print(summ.join(hardm, rsuffix="_hard").to_string())
