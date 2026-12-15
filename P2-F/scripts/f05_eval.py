#!/usr/bin/env python3
"""P2-F single-seed evaluation, PREREG v1 §4/§6 (revised after ChatGPT R1).

Usage:
  f05_eval.py --setting S-elem    --events sets/selem_events.tsv    --tracks tracks --p2a_pred PRED --pairs PAIRS \
              --out OUT --models U0a=DIR U0b=DIR U1=DIR U1mix=DIR [--extra NAME=DIR ...]
  f05_eval.py --setting S-species --events sets/sspecies_events.tsv --tracks tracks --p2a_pred PRED_SPECIES \
              --out OUT --models ... --u2_final OUT_SELEM/u2_final.json
Conventions: 0-based half-open everywhere (truth v2 body = G[b0:b1]); segs files from f01 decode.
Fail-closed (R1 P0-12): a missing/unreadable segs file for any (model, genome) aborts; an empty but valid segs file
is a genuine "no call".
Outputs: pred_events.tsv, metrics.tsv, family.tsv, signed_errors.tsv, strata.tsv, onetoone.tsv, genome.tsv,
genome_summary.tsv, u2_oof_choices.tsv, u2_grid_oof.tsv, u2_final.json (S-elem), budget_curve.tsv (S-elem),
delta_oracle.tsv, complement.tsv, gates.tsv, verdict.json
"""
import argparse, json, os, sys
import numpy as np, pandas as pd
from scipy.optimize import linear_sum_assignment

ap = argparse.ArgumentParser()
for k in ("setting", "events", "tracks", "p2a_pred", "pairs", "out", "u2_final"): ap.add_argument("--" + k)
ap.add_argument("--models", nargs="+", required=True); ap.add_argument("--extra", nargs="*", default=[])
ap.add_argument("--boot", type=int, default=10000)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
EV = pd.read_csv(a.events, sep="\t")
if not EV.ev.is_unique: sys.exit("FAIL-CLOSED: duplicate event ids")
EV = EV.set_index("ev")
evs = np.array(sorted(EV.index)); EV = EV.loc[evs]
fam = EV.family.values; cl = EV.elem_cl_v1.values
HARD = ["IS110", "IS200_IS605", "IS630"]; hard = np.isin(fam, HARD)
U2BASES = ["U1", "U1mix"]                     # tie-break order (R1 P0-06): U1 first
TRIMS = list(range(0, 17, 2)); MINLEN = [0, 400]
GENOMES = sorted(EV.genome.unique())
MODELS = dict(m.split("=", 1) for m in a.models + a.extra)


def runs(mask):
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return np.where(d == 1)[0], np.where(d == -1)[0]


TRK = {}
def trk(g):
    if g not in TRK:
        z = np.load(f"{a.tracks}/{g}.npz"); TRK.clear()
        TRK[g] = dict(N=len(z["seq"]), cov=z["cov"].copy(), anc=z["anc"].astype(bool))
    return TRK[g]


# ---------------------------------------------------------------- load segments (fail-closed) + trivial baselines
SEG = {}
for name, d in MODELS.items():
    for g in GENOMES:
        p = f"{d}/{g}.segs.tsv"
        if not os.path.exists(p): sys.exit(f"FAIL-CLOSED: missing {p}")
        S = pd.read_csv(p, sep="\t")
        if list(S.columns[:2]) != ["b0", "b1"]: sys.exit(f"FAIL-CLOSED: bad header {p}")
        N = trk(g)["N"]; b0v, b1v = S.b0.values, S.b1.values                  # R2 P0-12: legal coordinates
        if len(S) and not (np.isfinite(b0v).all() and np.isfinite(b1v).all() and (b0v >= 0).all() and (b1v <= N).all()
                           and (b0v < b1v).all() and (b0v[1:] >= b1v[:-1]).all()):
            sys.exit(f"FAIL-CLOSED: illegal/overlapping segment coordinates in {p}")
        SEG[(name, g)] = (S.b0.values.astype(np.int64), S.b1.values.astype(np.int64))
for g in GENOMES:                                          # R1 P0-09 trivial baselines (no training)
    t = trk(g)
    SEG[("AnchorOnly", g)] = runs(t["anc"])
    SEG[("CopyOnly", g)] = runs(t["cov"] > 0)
RAW = list(MODELS) + ["AnchorOnly", "CopyOnly"]


def transform(seg, trim, minlen):
    s0, s1 = seg[0] + trim, seg[1] - trim
    k = (s1 - s0) >= max(minlen, 1)
    return s0[k], s1[k]


def match(seg, ge):
    """legacy event-centred matching: per event the segment with the largest overlap (P2-A comparable)."""
    s0, s1 = seg; out = []
    for e in ge.itertuples():
        if len(s0) == 0: out.append((0, np.nan, np.nan)); continue
        ov = np.minimum(s1, e.b1) - np.maximum(s0, e.b0)
        j = ov.argmax()
        out.append((1, s0[j], s1[j]) if ov[j] > 0 else (0, np.nan, np.nan))
    return out


def event_table(name, trim=0, minlen=0, base=None):
    rows = []
    for g, ge in EV.groupby("genome"):
        seg = transform(SEG[(base or name, g)], trim, minlen)
        for e, (c, pL, pR) in zip(ge.index, match(seg, ge)):
            rows.append((e, c, pL, pR))
    T = pd.DataFrame(rows, columns=["ev", "called", "pL", "pR"]).set_index("ev").loc[evs]
    T["dL"] = T.pL - EV.b0; T["dR"] = T.pR - EV.b1
    T["err"] = np.where(T.called == 1, np.maximum(T.dL.abs(), T.dR.abs()), np.inf)
    for t in (0, 2, 5, 10, 50): T[f"c{t}"] = (T.err <= t).astype(int)
    T["method"] = name
    return T


# ---------------------------------------------------------------- raw P2-F tables and U2 grid
TAB = {n: event_table(n) for n in RAW}
GRID = {}
for b in U2BASES:
    for t in TRIMS:
        for ml in MINLEN:
            GRID[(b, t, ml)] = event_table(f"{b}|{t}|{ml}", t, ml, base=b)
keys = sorted(GRID, key=lambda k: (U2BASES.index(k[0]), k[1], k[2]))   # deterministic tie-break order


def choose(mask):
    """argmax acc2 over the grid on events in mask; ties -> U1 before U1mix, smaller trim, smaller minlen."""
    best, bk = -1, None
    for k in keys:
        v = GRID[k].c2.values[mask].mean() if mask.any() else 0.0
        if v > best + 1e-12: best, bk = v, k
    return bk, best


fold = EV.fold_v1.values
if a.setting == "S-elem":
    ch, parts = [], []
    gridrows = []
    for f in sorted(np.unique(fold)):
        tr, te = fold != f, fold == f
        k, v = choose(tr)
        ch.append(dict(fold=f, base=k[0], trim=k[1], minlen=k[2], train_acc2=v, heldout_acc2=GRID[k].c2.values[te].mean()))
        for kk in keys: gridrows.append(dict(fold=f, base=kk[0], trim=kk[1], minlen=kk[2],
                                             train_acc2=GRID[kk].c2.values[tr].mean(), heldout_acc2=GRID[kk].c2.values[te].mean()))
        parts.append(GRID[k][te])
    pd.DataFrame(ch).to_csv(f"{a.out}/u2_oof_choices.tsv", sep="\t", index=False, float_format="%.4f")
    pd.DataFrame(gridrows).to_csv(f"{a.out}/u2_grid_oof.tsv", sep="\t", index=False, float_format="%.4f")
    U2 = pd.concat(parts).loc[evs]; U2["method"] = "U2"
    kf, vf = choose(np.ones(len(evs), bool))
    json.dump(dict(base=kf[0], trim=kf[1], minlen=kf[2], selected_on="S-elem all folds", acc2_in_sample=vf),
              open(f"{a.out}/u2_final.json", "w"), indent=1)
    FINAL = kf
else:
    fz = json.load(open(a.u2_final)); FINAL = (fz["base"], fz["trim"], fz["minlen"])
    U2 = event_table("U2", FINAL[1], FINAL[2], base=FINAL[0])          # frozen, no selection on this setting
for g in GENOMES: SEG[("U2final", g)] = transform(SEG[(FINAL[0], g)], FINAL[1], FINAL[2])
TAB["U2"] = U2
if a.setting == "S-elem": TAB["U2final(in-sample)"] = event_table("U2final(in-sample)", FINAL[1], FINAL[2], base=FINAL[0])

# ---------------------------------------------------------------- P2-A methods on the same events
A = pd.read_csv(a.p2a_pred, sep="\t")
REQ = ["tool:ISEScan", "tool:ISEScan+TSD", "tool:digIS", "tool:digIS+TSD", "B0", "B1", "B2", "maxB12", "M1"]
A = A[A.ev.isin(evs) & A.method.isin(REQ)].copy()
if set(A.method) != set(REQ): sys.exit(f"FAIL-CLOSED: P2-A methods missing: {sorted(set(REQ) - set(A.method))}")
for m, g in A.groupby("method"):
    if len(g) != len(evs): sys.exit(f"FAIL-CLOSED: P2-A method {m} covers {len(g)}/{len(evs)} events")
    g = g.set_index("ev").loc[evs].copy()
    g["dL"] = g.pL - EV.b0; g["dR"] = g.pR - EV.b1; g["c50"] = (g.err <= 50).astype(int)
    TAB[m] = g[["called", "pL", "pR", "dL", "dR", "err", "c0", "c2", "c5", "c10", "c50"]].assign(method=m)
P = pd.concat([t.assign(ev=t.index) for t in TAB.values()], ignore_index=True)
P.to_csv(f"{a.out}/pred_events.tsv", sep="\t", index=False)
W = {m: TAB[m].c2.values.astype(float) for m in TAB}

# ---------------------------------------------------------------- bootstrap (element-cluster groups)
ucl, inv = np.unique(cl, return_inverse=True)
mem = [np.where(inv == k)[0] for k in range(len(ucl))]
rng = np.random.default_rng(20261209)
BS = [np.concatenate([mem[k] for k in rng.integers(0, len(ucl), len(ucl))]) for _ in range(a.boot)]


def boot(d, mask=None):
    m = np.ones(len(evs), bool) if mask is None else mask
    est = d[m].mean()
    bs = np.array([d[i][m[i]].mean() if m[i].any() else np.nan for i in BS]); bs = bs[~np.isnan(bs)]
    p = min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean()))
    return 100 * est, 100 * np.percentile(bs, 2.5), 100 * np.percentile(bs, 97.5), p


# ---------------------------------------------------------------- metrics
M = []
for m, T in TAB.items():
    c = T.called.values; a2 = T.c2.values.mean(); cond = T.c2.values.sum() / max(1, c.sum())
    M.append(dict(setting=a.setting, method=m, n=len(evs), acc2=a2, acc0=T.c0.mean(), acc5=T.c5.mean(), acc10=T.c10.mean(),
                  acc50=T.c50.mean(), coverage=c.mean(), cond_acc2=cond, ev_F1=2 * cond * a2 / (cond + a2) if cond + a2 else 0,
                  medL=np.nanmedian(T.dL), medR=np.nanmedian(T.dR), mad_L=np.nanmedian(T.dL.abs()), mad_R=np.nanmedian(T.dR.abs()),
                  **{f"acc2_{f}": T.c2.values[fam == f].mean() for f in HARD}, acc2_hard=T.c2.values[hard].mean(),
                  acc10_hard=T.c10.values[hard].mean(),
                  macro_acc2=pd.Series(T.c2.values).groupby(fam).mean().mean()))
MT = pd.DataFrame(M).sort_values("acc2", ascending=False)
MT.to_csv(f"{a.out}/metrics.tsv", sep="\t", index=False, float_format="%.4f")
FT = pd.DataFrame({m: pd.Series(W[m]).groupby(fam).mean() for m in W}); FT.insert(0, "n", pd.Series(fam).value_counts())
FT.sort_values("n", ascending=False).to_csv(f"{a.out}/family.tsv", sep="\t", float_format="%.3f")
SE = []                                                   # R1 P2-02: signed errors by family (P2-F methods)
for m in [x for x in ["U0b", "U1", "U1mix", "U2"] if x in TAB]:
    T = TAB[m]
    for f, g in T.groupby(fam):
        SE.append(dict(method=m, family=f, n=len(g), called=g.called.mean(), medL=np.nanmedian(g.dL), medR=np.nanmedian(g.dR),
                       **{f"q{q}{s_}": (np.nanpercentile(g[f"d{s_}"], q) if g.called.any() else np.nan)
                          for s_ in "LR" for q in (25, 75)},
                       len_bias=np.nanmedian((g.pR - g.pL) - (EV.loc[g.index, "b1"] - EV.loc[g.index, "b0"]))))
pd.DataFrame(SE).to_csv(f"{a.out}/signed_errors.tsv", sep="\t", index=False, float_format="%.1f")

# copy-number strata (R1 P1-05): median distinct-partner-locus coverage inside the true body
cn = np.zeros(len(evs))
for g in GENOMES:
    t = trk(g); ix = np.where(EV.genome.values == g)[0]
    for i in ix: cn[i] = np.median(t["cov"][EV.b0.values[i]:EV.b1.values[i]])
stratum = np.where(cn == 0, "0", np.where(cn <= 2, "(0,2]", ">2"))
ST = pd.DataFrame({m: pd.Series(W[m]).groupby(stratum).mean() for m in W}); ST.insert(0, "n", pd.Series(stratum).value_counts())
ST.to_csv(f"{a.out}/strata.tsv", sep="\t", float_format="%.3f")

# ---------------------------------------------------------------- one-to-one matching diagnostics (R1 P0-07)
OT = []
for m in [x for x in RAW + ["U2final"]]:
    n2 = n10 = merges = frags = 0
    for g in GENOMES:
        s0, s1 = SEG[(m, g)]; ge = EV[EV.genome == g]
        if len(s0) == 0: continue
        e0, e1 = ge.b0.values, ge.b1.values
        ov = np.maximum(0, np.minimum(s1[None, :], e1[:, None]) - np.maximum(s0[None, :], e0[:, None]))
        frags += int(((ov > 0).sum(1) > 1).sum()); merges += int(((ov > 0).sum(0) > 1).sum())
        r, c = linear_sum_assignment(-ov)
        keep = ov[r, c] > 0
        err = np.maximum(np.abs(s0[c] - e0[r]), np.abs(s1[c] - e1[r]))[keep]
        n2 += int((err <= 2).sum()); n10 += int((err <= 10).sum())
    OT.append(dict(method=m, acc2_1to1=n2 / len(evs), acc10_1to1=n10 / len(evs), events_fragmented=frags, segments_merging=merges))
pd.DataFrame(OT).to_csv(f"{a.out}/onetoone.tsv", sep="\t", index=False, float_format="%.4f")

# ---------------------------------------------------------------- genome-level over-calling (all raw + U2final)
GR = []
for m in RAW + ["U2final"]:
    for g in GENOMES:
        t = trk(g); N = t["N"]; s0, s1 = SEG[(m, g)]
        isb = np.zeros(N, bool)
        for x, y in zip(s0, s1): isb[x:y] = True
        tb = np.zeros(N, bool)
        for e in EV[EV.genome == g].itertuples(): tb[e.b0:e.b1] = True
        a0, a1 = runs(t["anc"]); ref = np.zeros(N, bool); ok = tb.copy()
        for x, y in zip(a0, a1): ref[max(0, x - 500):y + 500] = True; ok[max(0, x - 2000):y + 2000] = True
        GR.append(dict(method=m, genome=g, occupancy=isb.mean(), ref_frac=ref.mean(), seg_per_mb=len(s0) / N * 1e6,
                       prec_proxy=(isb & ok).sum() / max(1, isb.sum()), event_bp_recall=(isb & tb).sum() / max(1, tb.sum())))
GR = pd.DataFrame(GR); GR.to_csv(f"{a.out}/genome.tsv", sep="\t", index=False, float_format="%.4f")
GS = GR.assign(ratio=GR.occupancy / GR.ref_frac.clip(lower=1e-6)).groupby("method")[
    ["occupancy", "ratio", "seg_per_mb", "prec_proxy", "event_bp_recall"]].median()
GS.to_csv(f"{a.out}/genome_summary.tsv", sep="\t", float_format="%.4f")
GQ = GR.assign(ratio=GR.occupancy / GR.ref_frac.clip(lower=1e-6)).groupby("method")[
    ["occupancy", "ratio", "seg_per_mb", "prec_proxy", "event_bp_recall"]].quantile([0.1, 0.5, 0.9]).unstack()
GQ.columns = [f"{c}_P{int(q * 100)}" for c, q in GQ.columns]
GQ.to_csv(f"{a.out}/genome_quantiles.tsv", sep="\t", float_format="%.4f")          # R2 P1-03

# R2 P1-03: every genome-wide segment by length and by the evidence that supports it (hierarchical:
# overlaps a known truth event > within 2 kb of a transposase anchor > copy-supported (cov>0) > none).
# Segments outside known truth are "unverified calls", not false positives (D-P1 truth is incomplete).
SR = []
for m in RAW + ["U2final"]:
    for g in GENOMES:
        t = trk(g); N = t["N"]; s0, s1 = SEG[(m, g)]
        if len(s0) == 0: continue
        tb = np.zeros(N + 1, np.int64); an = np.zeros(N + 1, np.int64); cv = np.zeros(N + 1, np.int64)
        tm = np.zeros(N, bool)
        for e in EV[EV.genome == g].itertuples(): tm[e.b0:e.b1] = True
        a0, a1 = runs(t["anc"]); am = np.zeros(N, bool)
        for x, y in zip(a0, a1): am[max(0, x - 2000):y + 2000] = True
        tb[1:] = np.cumsum(tm); an[1:] = np.cumsum(am); cv[1:] = np.cumsum(t["cov"] > 0)
        L = s1 - s0
        sup = np.where(tb[s1] - tb[s0] > 0, "truth", np.where(an[s1] - an[s0] > 0, "anchor2kb",
                       np.where(cv[s1] - cv[s0] > 0, "copy_only", "none")))
        for k in ("truth", "anchor2kb", "copy_only", "none"):
            sel_ = sup == k
            if sel_.any(): SR.append(dict(method=m, genome=g, support=k, n=int(sel_.sum()), bp=int(L[sel_].sum()),
                                          len_P10=np.percentile(L[sel_], 10), len_P50=np.median(L[sel_]),
                                          len_P90=np.percentile(L[sel_], 90)))
SR = pd.DataFrame(SR); SR.to_csv(f"{a.out}/segments_by_support_genome.tsv", sep="\t", index=False, float_format="%.1f")
SRS = SR.groupby(["method", "support"]).agg(n=("n", "sum"), bp=("bp", "sum"), len_P50_median=("len_P50", "median"))
SRS["bp_frac"] = SRS.bp / SRS.groupby(level=0).bp.transform("sum")
SRS.to_csv(f"{a.out}/segments_by_support.tsv", sep="\t", float_format="%.4f")

# ---------------------------------------------------------------- delta oracle (R1 §5.2; diagnostic only)
DO = []
for b in U2BASES:
    T = TAB[b]; c = T.called.values == 1
    dL, dR = T.dL.values, T.dR.values
    sym = np.zeros(len(evs), bool)
    for d in range(0, 31):                       # best per-event symmetric inward shift
        sym |= c & (np.abs(dL + d) <= 2) & (np.abs(dR - d) <= 2)
    DO.append(dict(base=b, acc2_raw=T.c2.mean(), acc2_global_delta_best=max(GRID[(b, t, 0)].c2.mean() for t in TRIMS),
                   acc2_per_event_symmetric_oracle=sym.mean(),
                   frac_called_with_asym_gt4=np.mean(np.abs(dL[c] + dR[c]) > 4),        # R2 P1-03: signed asymmetry
                   note="per-event oracle searches d in 0..30 bp; U2 grid is 0..16 even"))
pd.DataFrame(DO).to_csv(f"{a.out}/delta_oracle.tsv", sep="\t", index=False, float_format="%.4f")

# ---------------------------------------------------------------- label-budget curve (S-elem; R1 §6; no retraining)
if a.setting == "S-elem":
    BR = []; rb = np.random.default_rng(20261212)
    for nb in [0, 5, 10, 25, 50, "all"]:
        reps = 1 if nb in (0, "all") else 20
        accs = []
        for r in range(reps):
            pred = np.zeros(len(evs))
            for f in sorted(np.unique(fold)):
                tr, te = fold != f, fold == f
                if nb == 0: k = ("U1", 0, 0)
                else:
                    if nb == "all": m = tr
                    else:
                        cls_tr = np.unique(cl[tr]); pick = rb.choice(cls_tr, min(nb, len(cls_tr)), replace=False)
                        m = tr & np.isin(cl, pick)
                    k, _ = choose(m)
                pred[te] = GRID[k].c2.values[te]
            accs.append(pred.mean())
        BR.append(dict(clusters=nb, reps=reps, acc2_mean=np.mean(accs), acc2_lo=np.percentile(accs, 2.5),
                       acc2_hi=np.percentile(accs, 97.5)))
    pd.DataFrame(BR).to_csv(f"{a.out}/budget_curve.tsv", sep="\t", index=False, float_format="%.4f")

# ---------------------------------------------------------------- complementarity (R1 P0-11)
COMP = {}
if a.setting == "S-elem" and not (a.pairs and os.path.exists(a.pairs)):
    sys.exit("FAIL-CLOSED: S-elem requires the P2-A pairs.tsv for the complementarity test (R2 P0-11)")
if a.pairs:
    pr = pd.read_csv(a.pairs, sep="\t")
    if not {"ev", "correct"} <= set(pr.columns) or not pr.correct.isin([0, 1]).all():
        sys.exit("FAIL-CLOSED: pairs.tsv lacks ev/correct or has non-binary correct")
    # deviation F-10: pairs.tsv also covers P2-A events outside this setting (e.g. S-species); the
    # integrity check is applied to the events of this evaluation set only.
    pr = pr[pr.ev.isin(set(evs))]
    if not set(pr.ev) <= set(pd.read_csv(a.p2a_pred, sep="\t", usecols=["ev"]).ev):
        sys.exit("FAIL-CLOSED: pairs.tsv events (in the evaluation set) not a subset of the P2-A pred.tsv events")
    print(f"pairs.tsv covers {pr.ev.nunique()}/{len(set(evs))} evaluation events", file=sys.stderr)
    if not set(pr.ev) & set(evs): sys.exit("FAIL-CLOSED: pairs.tsv shares no event with the evaluation set")
    orc = pr.groupby("ev").correct.max().reindex(evs).fillna(0).values.astype(float)
    uni = np.maximum(orc, W["U2"])
    resc = (uni > orc)
    est, lo, hi, _ = boot(uni - orc); esth, loh, hih, _ = boot(uni - orc, hard)
    ncl_resc = len(np.unique(cl[resc])); nfail_cl = len(np.unique(cl[orc == 0]))
    # one-sided 95% upper bound on the cluster-level rescue rate among oracle-failure clusters (Clopper-Pearson)
    from scipy.stats import beta
    if nfail_cl == 0: ub = 0.0
    elif ncl_resc >= nfail_cl: ub = 1.0
    else: ub = float(beta.ppf(0.95, ncl_resc + 1, nfail_cl - ncl_resc))
    # R3 P0-11: size-aware conservative event-level bound (pp). With cluster rescue-rate bound ub over the
    # nfail_cl failure clusters, at most m = ceil(ub * nfail_cl) clusters are rescued; worst case they are the m
    # clusters with the most oracle-failure events, and every failure event in them is rescued.
    fcnt = np.sort(pd.Series(cl[orc == 0]).value_counts().values)[::-1]
    m_ub = int(np.ceil(ub * nfail_cl - 1e-9)) if nfail_cl else 0
    gain_ub_pp = 100 * fcnt[:max(m_ub, ncl_resc)].sum() / len(evs)
    COMP = dict(p2a_oracle=orc.mean(), union=uni.mean(), gain_pp=est, ci_lo=lo, ci_hi=hi,
                gain_ub95_pp_conservative=gain_ub_pp,
                oracle_failures=int((orc == 0).sum()), oracle_failure_clusters=nfail_cl,
                rescued_events=int(resc.sum()), rescued_clusters=ncl_resc, rescue_rate_cluster_ub95=ub,
                hard_oracle=orc[hard].mean(), hard_union=uni[hard].mean(), hard_gain_pp=esth, hard_ci_lo=loh, hard_ci_hi=hih,
                hard_rescued_events=int(resc[hard].sum()),
                note="candidate-source potential only: U2 best-overlap segment as one extra candidate pair")
    pd.DataFrame([COMP]).to_csv(f"{a.out}/complement.tsv", sep="\t", index=False, float_format="%.4f")

# ---------------------------------------------------------------- gates and verdict (PREREG v1 §6.2)
G = {}
def gate(name, x, y, mask=None):
    if x in W and y in W:
        G[name] = dict(zip(["diff_pp", "ci_lo", "ci_hi", "p_boot"], boot(W[x] - W[y], mask)))
        G[name]["n"] = int(mask.sum()) if mask is not None else len(evs)
gate("PRIMARY U2 - maxB12", "U2", "maxB12")
gate("SECONDARY U2 - maxB12 | hard pooled", "U2", "maxB12", hard)
for f in HARD: gate(f"EXPL U2 - maxB12 | {f}", "U2", "maxB12", fam == f)
gate("SENS excl-U000: U2 - maxB12", "U2", "maxB12", cl != "U000")
for b in ["tool:ISEScan+TSD", "tool:digIS+TSD", "B0", "M1"]: gate(f"U2 - {b}", "U2", b)
gate("U2 - ISEScan+TSD | hard pooled", "U2", "tool:ISEScan+TSD", hard)
for x, y in [("U0b", "U0a"), ("U1", "U0b"), ("U2", "U1"), ("U1", "U1mix"), ("U1", "AnchorOnly"), ("U1", "CopyOnly")]:
    gate(f"LEVEL {x} - {y}", x, y)
for x in [n for n in MODELS if n not in ("U0a", "U0b", "U1", "U1mix")]: gate(f"DIAG {x} - U1", x, "U1")
ex = sorted([k for k in G if k.startswith("EXPL")], key=lambda k: G[k]["p_boot"])
for r, k in enumerate(ex):                                   # Holm over the three single-family tests
    G[k]["p_holm"] = min(1.0, max((len(ex) - j) * G[ex[j]]["p_boot"] for j in range(r + 1)))
GT = pd.DataFrame(G).T; GT.index.name = "comparison"
GT.to_csv(f"{a.out}/gates.tsv", sep="\t", float_format="%.3f")

pg, hg = G["PRIMARY U2 - maxB12"], G["SECONDARY U2 - maxB12 | hard pooled"]
hw = (pg["ci_hi"] - pg["ci_lo"]) / 2
comp_ok = bool(COMP) and COMP["ci_lo"] > 0 and COMP["gain_pp"] >= 2
# R2 P0-11: complementarity counts as excluded only when it was tested AND both the bootstrap CI and the
# conservative Clopper-Pearson-based bound are below +2 pp; otherwise STOP-performance cannot be reached.
comp_excluded = bool(COMP) and COMP["ci_hi"] < 2 and COMP["gain_ub95_pp_conservative"] < 2
if pg["diff_pp"] >= 5 and pg["ci_lo"] > 0: v = "GO"
elif pg["diff_pp"] >= -2 and hg["diff_pp"] >= 10 and hg["ci_lo"] > 0: v = "GO-specific"
elif hw <= 3 and pg["ci_hi"] < 2 and hg["ci_hi"] < 5 and comp_excluded: v = "STOP-performance"
elif (pg["diff_pp"] >= 0 and pg["ci_lo"] > -2) or comp_ok: v = "CONTINUE"
else: v = "INCONCLUSIVE"
VER = dict(setting=a.setting, verdict_headtohead=v, primary=pg, hard_pooled=hg, half_width=hw,
           complementarity_application_gain=comp_ok, u2_final=dict(zip(["base", "trim", "minlen"], map(str, FINAL))),
           rule="GO > GO-specific > STOP-performance > CONTINUE > INCONCLUSIVE; STOP-mechanism is decided in f07 (§6.1)")
json.dump(VER, open(f"{a.out}/verdict.json", "w"), indent=1, default=float)
print(MT[["method", "acc2", "acc10", "acc50", "coverage", "acc2_hard", "acc10_hard", "medL", "medR"]].to_string(index=False))
print(GT[["diff_pp", "ci_lo", "ci_hi", "n"]].to_string()); print(GS.to_string())
print(json.dumps(VER, default=float, indent=1)[:1500])
