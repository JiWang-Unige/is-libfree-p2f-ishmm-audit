#!/usr/bin/env python3
"""Fresh synthetic panel for the formal §6.1 verdict (R1 P0-09). Built before any formal model is trained; nobody
looks at panel results before the PREREG freeze. Hosts: 4 S-elem genomes with the fewest P2-A anchor loci (synthetic
genomes are new sequences; no labels are read from hosts). Donors: one random S-elem event per family (seed
2026121201), resolved ends, genome not a host; only the body sequence is used.
Writes <out_dir>/donors.tsv and hosts.txt. Usage: f09_panel.py <sets_dir> <anchors_dir> <out_dir>"""
import sys, os
import numpy as np, pandas as pd
sd, ad, od = sys.argv[1:4]; os.makedirs(od, exist_ok=True)
S = pd.read_csv(f"{sd}/selem_events.tsv", sep="\t")
gen = sorted(S.genome.unique())
cnt = sorted((sum(1 for _ in open(f"{ad}/{g}.loci.tsv")) - 1, g) for g in gen)
hosts = [g for _, g in cnt[:4]]
rng = np.random.default_rng(2026121201)
def path(g):
    for d in ["/home/ji/p2a/raw/data/chrom", "/home/ji/p2a/raw/venue/X4ws/data/chrom"]:
        p = f"{d}/{g}__chr.fna"
        if os.path.exists(p): return p
rows = []
for fam in ["IS110", "IS200_IS605", "IS630", "IS3", "IS4", "IS5", "IS1", "IS256", "IS30", "ISL3", "IS66"]:
    c = S[(S.family == fam) & (S.resL == "unamb") & (S.resR == "unamb") & ~S.genome.isin(hosts)]
    d = c.iloc[rng.integers(len(c))]
    rows.append(f"{path(d.genome)}\t{d.b0}\t{d.b1}\t{fam}\t{d.ev}")
open(f"{od}/donors.tsv", "w").write("\n".join(rows) + "\n")
open(f"{od}/hosts.txt", "w").write("\n".join(f"{g}\t{path(g)}" for g in hosts) + "\n")
print("hosts", hosts); print("\n".join(rows))
