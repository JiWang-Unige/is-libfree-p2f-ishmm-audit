#!/usr/bin/env python3
"""P2-F single-seed sets with auditable isolation (PREREG §2; R1 P0-05).
Reads only the ev / assembly / split columns of sealed v2 (no coordinates, no truth of sealed events).
Writes in <out_dir>:
  excluded_genomes.tsv   genome, reason (supplement T-FAMILY genome | smoke | synthetic host/donor)
  selem_events.tsv       S-elem events (P2-A A1 S-elem list) not in excluded genomes, splits_DP1_v1 columns
  sspecies_events.tsv    panel12 main events, not excluded, not supplement (evaluated once with the frozen U2)
  eval_genomes.txt / sspecies_genomes.txt / pool_genomes.txt (32, seed 20261212, eligible D-P1)
  isolation_assertions.txt, input_sha256.tsv
Every assertion failure aborts (fail-closed).
Usage: f04_sets.py <splits_DP1_v1.tsv> <manifest_v2.tsv> <dp1_tfamily_supplement.tsv> <selem_events.txt> <out_dir>
       <panel12_truth_v2_o.tsv>   (R2 P0-05: independent flag, same rule as P2-A a05b_events_b0.py)"""
import sys, os, re, hashlib
import numpy as np, pandas as pd

sp, man, suppe, sel, od, p12t = sys.argv[1:7]
os.makedirs(od, exist_ok=True)
acc_core = lambda a: re.sub(r"^GC[AF]_", "", a).split(".")[0]          # GCF/GCA alias and version insensitive
E = pd.read_csv(sp, sep="\t")
V = pd.read_csv(man, sep="\t", usecols=["ev", "assembly", "split"])
SU = pd.read_csv(suppe, sep="\t")
sealed_asm = set(V[V.split.str.startswith("T-")].assembly)
supp = set(SU.genome)
smoke = {"GCF_013488105.1", "GCF_901543625.1"}
synth = {"GCF_037713025.1", "GCF_000018185.1", "GCF_000017085.1", "GCF_000364385.3", "GCF_000520895.1",
         "GCF_000784925.1", "GCF_001077555.2", "GCF_001573085.1"}
reason = {}
for g in supp: reason[g] = "supplement_T-FAMILY_genome"
for g in smoke: reason.setdefault(g, "smoke")
for g in synth: reason.setdefault(g, "synthetic_host_or_donor")
excl = set(reason)
pd.DataFrame(sorted(reason.items()), columns=["genome", "reason"]).to_csv(f"{od}/excluded_genomes.tsv", sep="\t", index=False)

S = E[E.ev.isin(set(open(sel).read().split())) & ~E.genome.isin(excl)]
P12 = pd.read_csv(p12t, sep="\t").set_index("ev")
indep = E.ev.map(P12.independent)
resolved = (E.resL != "unresolved") & (E.resR != "unresolved") & E.resL.notna() & E.resR.notna()
P = E[(E.source == "p1_panel12") & (E.inclusion == "main") & (indep == 1) & resolved & ~E.genome.isin(excl)
      & ~E.ev.isin(set(SU.ev))]                 # R2 P0-05: P2-A a05b rule (main, independent) + both ends resolved
elig = sorted(set(E.genome) - excl)
pool = sorted(np.random.default_rng(20261212).choice(elig, 32, replace=False))

A = []
def check(name, cond):
    A.append(f"{'OK  ' if cond else 'FAIL'} {name}")
    if not cond:
        open(f"{od}/isolation_assertions.txt", "w").write("\n".join(A) + "\n"); sys.exit(f"assertion failed: {name}")
core_sealed = {acc_core(a) for a in sealed_asm}
for nm, gs in [("pool", pool), ("S-elem", S.genome.unique()), ("S-species", P.genome.unique())]:
    check(f"{nm} genomes ∩ sealed T-* assemblies (alias/version-insensitive) = 0",
          not ({acc_core(g) for g in gs} & core_sealed))
    check(f"{nm} genomes ∩ supplement genomes = 0", not (set(gs) & supp))
    check(f"{nm} genomes ∩ smoke/synthetic genomes = 0", not (set(gs) & (smoke | synth)))
check("supplement events: all 72 rows present and their genomes count = 44", len(SU) == 72 and len(supp) == 44)
check("supplement events ∩ S-elem/S-species events = 0", not (set(SU.ev) & (set(S.ev) | set(P.ev))))
check("D-P1 events ∩ sealed v2 events = 0", not (set(E.ev) & set(V[V.split.str.startswith("T-")].ev)))
res = lambda D: (D.resL != "unresolved") & (D.resR != "unresolved") & D.resL.notna() & D.resR.notna()
check("all D-P1, sealed and pool/eval accessions are RefSeq GCF_ (no GCA/GCF alias pairs possible)",
      all(str(a).startswith("GCF_") for a in set(E.genome) | sealed_asm | set(pool)))
check("S-elem events are inclusion=main with both ends resolved", (S.inclusion == "main").all() and res(S).all())
check("S-elem events are all from P2-A A1 S-elem list", set(S.ev) <= set(open(sel).read().split()))
check("S-species events are inclusion=main, both ends resolved, independent==1 (P2-A a05b rule)",
      (P.inclusion == "main").all() and res(P).all() and (P.ev.map(P12.independent) == 1).all())
check("one row per event", S.ev.is_unique and P.ev.is_unique)
open(f"{od}/isolation_assertions.txt", "w").write("\n".join(A) + "\n")

S.to_csv(f"{od}/selem_events.tsv", sep="\t", index=False)
P.to_csv(f"{od}/sspecies_events.tsv", sep="\t", index=False)
open(f"{od}/eval_genomes.txt", "w").write("\n".join(sorted(S.genome.unique())) + "\n")
open(f"{od}/sspecies_genomes.txt", "w").write("\n".join(sorted(P.genome.unique())) + "\n")
open(f"{od}/pool_genomes.txt", "w").write("\n".join(pool) + "\n")
with open(f"{od}/input_sha256.tsv", "w") as f:
    for p in (sp, man, suppe, sel, p12t):
        f.write(f"{p}\t{hashlib.sha256(open(p, 'rb').read()).hexdigest()}\n")
print(open(f"{od}/isolation_assertions.txt").read())
print(f"excluded {len(excl)}; S-elem {len(S)} events / {S.genome.nunique()} genomes; S-species {len(P)} / "
      f"{P.genome.nunique()}; eligible {len(elig)}; pool 32 (overlap with S-elem genomes "
      f"{len(set(pool) & set(S.genome))}, with S-species genomes {len(set(pool) & set(P.genome))})")
