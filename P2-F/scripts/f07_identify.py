#!/usr/bin/env python3
"""Q1 verdict (PREREG v1 §6.1): operational recoverability of IS structure per supervision level.
Inputs: fresh synthetic panel (never looked at before the freeze: 3 hard + 1 easy positives, 2 negative controls:
synp_neg1 = host repeats removed, synp_neg2 = host repeats kept (R2 P0-09)),
decoded by every frozen model; S-elem outputs of f05 (genome_summary.tsv, metrics.tsv).
Usage: f07_identify.py <panel_dir> <selem_out_dir> <out.json> [--seed2 <seed2_q1.json>] name=segs_dir_on_panel ...
panel_dir: synp*.truth.tsv + tracks synp*.npz (0-based half-open truth); negative control synp_neg*.
Criteria per level L (all must hold):
  non-degenerate : synthetic occupancy / truth fraction (pooled over positive panel genomes) in [0.3, 3];
                   occupancy <= 1% on EACH negative control; S-elem median occupancy / anchor-reference ratio in [0.3, 3]
  element-level  : synthetic bp-F1 (pooled) >= 0.5 and >= max(AnchorOnly, CopyOnly) on the same panel;
                   S-elem median event bp recall >= 0.5 and median precision proxy >= 0.5
  boundary-level : synthetic acc10 >= 0.5 (best-overlap, all copies) and S-elem acc10 >= 0.5
Answer = the lowest level that meets all three. Mechanism status (R2 P0-10): U1 failing non-degenerate at seed 1
gives PENDING_SEED2_CONFIRMATION; STOP-mechanism only if the other seed's q1 json (--seed2, run at seed 2 with
the seed-1 json) shows U1 failing as well. The Q1 mechanism
status never overrides the Q2 head-to-head verdict of f05. U2-OOF S-elem acc10 is reported next to the in-sample
U2final acc10 (R2 P1-04).
"""
import sys, json, glob, os
import numpy as np, pandas as pd

pdir, sel, out = sys.argv[1:4]
rest = sys.argv[4:]; seed2 = None
if rest and rest[0] == "--seed2": seed2 = rest[1]; rest = rest[2:]
MODELS = dict(x.split("=", 1) for x in rest)
POS = ["synp_h1", "synp_h2", "synp_h3", "synp_e1"]; NEG = ["synp_neg1", "synp_neg2"]       # R2 P0-12: exact panel
found = {os.path.basename(p).replace(".truth.tsv", "") for p in glob.glob(f"{pdir}/synp*.truth.tsv")}
assert found == set(POS + NEG), f"FAIL-CLOSED panel membership {sorted(found)}"
for g in POS + NEG: assert os.path.exists(f"{pdir}/{g}.npz"), f"FAIL-CLOSED missing {g}.npz"
pos = [f"{pdir}/{g}.truth.tsv" for g in POS]; neg = [f"{pdir}/{g}.truth.tsv" for g in NEG]


def runs(mask):
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return np.where(d == 1)[0], np.where(d == -1)[0]


def segs(name, gid):
    if name == "AnchorOnly": return runs(np.load(f"{pdir}/{gid}.npz")["anc"].astype(bool))
    if name == "CopyOnly": return runs(np.load(f"{pdir}/{gid}.npz")["cov"] > 0)
    p = f"{MODELS[name]}/{gid}.segs.tsv"
    assert os.path.exists(p), f"FAIL-CLOSED missing {p}"
    S = pd.read_csv(p, sep="\t"); return S.b0.values, S.b1.values


R = {}
for name in list(MODELS) + ["AnchorOnly", "CopyOnly"]:
    tp = fp = fn = 0; occ = tru = 0; n10 = nel = 0
    for tf in pos:
        gid = os.path.basename(tf).replace(".truth.tsv", "")
        T = pd.read_csv(tf, sep="\t"); N = len(np.load(f"{pdir}/{gid}.npz")["seq"])
        s0, s1 = segs(name, gid)
        isb = np.zeros(N, bool); tb = np.zeros(N, bool)
        for x, y in zip(s0, s1): isb[x:y] = True
        for x, y in zip(T.b0, T.b1): tb[x:y] = True
        tp += (isb & tb).sum(); fp += (isb & ~tb).sum(); fn += (~isb & tb).sum(); occ += isb.sum(); tru += tb.sum()
        for r in T.itertuples():
            nel += 1
            if len(s0) == 0: continue
            ov = np.minimum(s1, r.b1) - np.maximum(s0, r.b0); j = ov.argmax()
            if ov[j] > 0 and max(abs(s0[j] - r.b0), abs(s1[j] - r.b1)) <= 10: n10 += 1
    negocc = []
    for tf in neg:
        gid = os.path.basename(tf).replace(".truth.tsv", "")
        N = len(np.load(f"{pdir}/{gid}.npz")["seq"]); s0, s1 = segs(name, gid)
        negocc.append((s1 - s0).sum() / N)
    R[name] = dict(neg_occupancy_each=[float(x) for x in negocc], syn_bpF1=2 * tp / max(1, 2 * tp + fp + fn), syn_bp_prec=tp / max(1, tp + fp), syn_bp_rec=tp / max(1, tp + fn),
                   syn_occ_ratio=occ / max(1, tru), syn_acc10=n10 / max(1, nel), neg_occupancy=float(np.max(negocc)))
GS = pd.read_csv(f"{sel}/genome_summary.tsv", sep="\t").set_index("method")
MT = pd.read_csv(f"{sel}/metrics.tsv", sep="\t").set_index("method")
triv = max(R["AnchorOnly"]["syn_bpF1"], R["CopyOnly"]["syn_bpF1"])
V = {}
for name in MODELS:
    r = R[name]; g = GS.loc[name]
    acc10 = MT.loc["U2final(in-sample)" if name == "U2final" else name, "acc10"]   # S-elem: U2final selected in-sample
    nd = 0.3 <= r["syn_occ_ratio"] <= 3 and r["neg_occupancy"] <= 0.01 and 0.3 <= g["ratio"] <= 3
    el = r["syn_bpF1"] >= 0.5 and r["syn_bpF1"] >= triv and g["event_bp_recall"] >= 0.5 and g["prec_proxy"] >= 0.5
    bd = r["syn_acc10"] >= 0.5 and acc10 >= 0.5
    V[name] = dict(**r, selem_ratio=g["ratio"], selem_event_bp_recall=g["event_bp_recall"], selem_prec_proxy=g["prec_proxy"],
                   selem_acc10=acc10, selem_acc10_U2oof=(MT.loc["U2", "acc10"] if name == "U2final" else None),
                   non_degenerate=bool(nd), element_level=bool(el), boundary_level=bool(bd))
order = [x for x in ["U0a", "U0b", "U1", "U2final"] if x in V]
ans = next((x for x in order if V[x]["non_degenerate"] and V[x]["element_level"] and V[x]["boundary_level"]), None)
elem = next((x for x in order if V[x]["non_degenerate"] and V[x]["element_level"]), None)
u1_fail = bool("U1" in V and not V["U1"]["non_degenerate"])
if not u1_fail: mech = "U1_NON_DEGENERATE"
elif seed2 is None: mech = "PENDING_SEED2_CONFIRMATION"
else:
    s2 = json.load(open(seed2))["levels"]["U1"]["non_degenerate"]
    mech = "STOP-mechanism" if not s2 else "NOT_CONFIRMED_AT_SEED2"
res = dict(levels=V, trivial=dict(AnchorOnly=R["AnchorOnly"], CopyOnly=R["CopyOnly"]),
           lowest_level_all_three=ans, lowest_level_element=elem,
           mechanism_status=mech,
           wording="operational recoverability under the specified model, evidence and training budget")
json.dump(res, open(out, "w"), indent=1, default=float)
print(json.dumps(res, indent=1, default=float))
