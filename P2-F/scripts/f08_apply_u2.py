#!/usr/bin/env python3
"""Apply the frozen U2 configuration (u2_final.json from S-elem) to segs of its base model, without any selection.
Usage: f08_apply_u2.py <u2_final.json> <base_segs_dir_U1> <base_segs_dir_U1mix> <out_dir> <genome ids...>"""
import sys, json, os
import pandas as pd
cfg = json.load(open(sys.argv[1])); src = {"U1": sys.argv[2], "U1mix": sys.argv[3]}[cfg["base"]]
od = sys.argv[4]; os.makedirs(od, exist_ok=True)
for g in sys.argv[5:]:
    S = pd.read_csv(f"{src}/{g}.segs.tsv", sep="\t")                       # fail-closed: raises if missing
    S["b0"] += cfg["trim"]; S["b1"] -= cfg["trim"]
    S = S[(S.b1 - S.b0) >= max(int(cfg["minlen"]), 1)]
    S.to_csv(f"{od}/{g}.segs.tsv.tmp", sep="\t", index=False); os.replace(f"{od}/{g}.segs.tsv.tmp", f"{od}/{g}.segs.tsv")
print("applied", cfg, "to", len(sys.argv) - 5, "genomes")
