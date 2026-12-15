#!/usr/bin/env python3
"""Synthetic IS-insertion genome for the P2-F mechanism smoke (known truth at every copy).

Host: one D-P1 genome with all transposase loci (P2-A anchors) +-3 kb and all self-repeat regions (cov>0, from
f00 tracks) cut out, concatenated, first HOSTLEN bp. Donor IS: exact truth bodies [b0,b1] of D-P1 events from
other genomes (one per family). Each donor is inserted COPIES times (random orientation, random position,
family TSD duplicated from the target site, 0.5% per-copy substitutions); a few copies are 5'/3' truncated.
Usage: f02_synth.py <host.fna> <host_tracks.npz> <host_anchors.loci.tsv> <donors.tsv> <out_prefix> [seed] [mode]
donors.tsv: genome_path  b0  b1  family  (truth v2: 0-based half-open, body = G[b0:b1])
mode: easy (smoke default) | hard (R1 P1-06: host repeats kept, per-copy divergence U(0, 4%), 20% truncated
      copies, insertions 3-8 kb apart) | none (negative control: host only, host repeats removed, no insertion)
      | nonehard (R2 P0-09 negative control: host repeats KEPT, transposase loci +-3 kb removed, no insertion;
      residual IS lacking a detectable transposase cannot be excluded and is reported as such)
Writes <out>.fna and <out>.truth.tsv (copy, family, b0, b1, strand, tsd, truncated), 0-based half-open.
"""
import sys
import numpy as np

host_fa, trk, anc, donors, out = sys.argv[1:6]
seed = int(sys.argv[6]) if len(sys.argv) > 6 else 1
mode = sys.argv[7] if len(sys.argv) > 7 else "easy"
rng = np.random.default_rng(seed)
HOSTLEN = 1_500_000
TSD = {"IS1": 9, "IS3": 4, "IS4": 10, "IS5": 4, "IS30": 3, "IS256": 8, "ISL3": 8, "IS66": 8, "IS1182": 0,
       "IS110": 0, "IS200_IS605": 0, "IS630": 2, "IS21": 5, "IS481": 5, "IS6": 8, "IS1380": 4, "new": 4}
COPIES = {"IS110": 5, "IS200_IS605": 5, "IS630": 4, "IS3": 4, "IS4": 3, "IS5": 4, "IS1": 3, "IS256": 3,
          "IS30": 2, "ISL3": 2, "IS66": 1, "IS21": 1}
CMP = str.maketrans("ACGT", "TGCA")


def readfa(p):
    return "".join(l.strip().upper() for l in open(p) if not l.startswith(">"))


h = readfa(host_fa)
z = np.load(trk); keep = (z["cov"] == 0) if mode not in ("hard", "nonehard") else np.ones(len(h), bool)
for l in open(anc):
    if l.startswith("locus"): continue
    f = l.split("\t"); keep[max(0, int(f[1]) - 3000):int(f[2]) + 3000] = False     # anchors are 0-based half-open
host = "".join(np.array(list(h))[keep][:HOSTLEN])
assert len(host) == HOSTLEN

els = []
for l in open(donors):
    if l.startswith("#") or not l.strip(): continue
    p, b0, b1, fam = l.split()[:4]
    els.append((fam, readfa(p)[int(b0):int(b1)]))

ins = []   # (pos in host, family, seq, strand, tsd, trunc)
for fam, s in els:
    for c in range(COPIES.get(fam, 2)):
        x = s
        trunc = ""
        if (mode == "hard" and c > 0 and rng.random() < 0.2) or (mode != "hard" and c == 1 and len(ins) % 5 == 0):
            k = int(len(x) * rng.uniform(0.4, 0.8))
            if rng.random() < 0.5: x, trunc = x[:k], "3p"
            else: x, trunc = x[-k:], "5p"
        x = np.array(list(x))
        mut = rng.random(len(x)) < (rng.uniform(0, 0.04) if mode == "hard" else 0.005)
        x[mut] = rng.choice(list("ACGT"), mut.sum()); x = "".join(x)
        strand = "+" if rng.random() < 0.5 else "-"
        if strand == "-": x = x.translate(CMP)[::-1]
        ins.append((int(rng.integers(20000, HOSTLEN - 20000)), fam, x, strand, TSD.get(fam, 4), trunc))
if mode in ("none", "nonehard"): ins = []
ins.sort()
gap = 3000 if mode == "hard" else 8000
sp = ins[:1]
for r in ins[1:]:
    if r[0] - sp[-1][0] >= gap: sp.append(r)
ins = sp
outs, truth, prev, cur = [], [], 0, 0
for k, (p, fam, x, strand, t, trunc) in enumerate(ins):
    outs.append(host[prev:p]); cur += p - prev
    b0 = cur; outs.append(x); cur += len(x); b1 = cur          # 0-based half-open
    tsd = host[p - t:p] if t else ""
    outs.append(tsd); cur += len(tsd)             # target site duplicated: host[p-t:p] | IS | host[p-t:p] host[p:]
    prev = p
    truth.append((f"syn{k}", fam, b0, b1, strand, t, trunc or "full"))
outs.append(host[prev:])
g = "".join(outs)
with open(out + ".fna", "w") as f:
    f.write(">synth\n")
    for i in range(0, len(g), 80): f.write(g[i:i + 80] + "\n")
with open(out + ".truth.tsv", "w") as f:
    f.write("copy\tfamily\tb0\tb1\tstrand\ttsd\ttrunc\n")
    for r in truth: f.write("\t".join(map(str, r)) + "\n")
print(f"genome {len(g)} bp, {len(truth)} copies, IS fraction {sum(r[3]-r[2] for r in truth)/len(g):.4f}")
