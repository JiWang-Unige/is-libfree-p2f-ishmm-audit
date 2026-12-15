#!/usr/bin/env python3
"""P2-F unit tests requested by ChatGPT R1 (P0-01, P0-02, P0-03, P1-03, P1-04). Plain asserts; run:
   python test_p2f.py  (from the scripts directory; needs torch, numpy)
Writes PASS/FAIL lines; exits non-zero on the first failure."""
import itertools, sys, os
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import f01_ishmm as M
import f00_tracks as T

torch.manual_seed(0); rng = np.random.default_rng(0)
ok = lambda name: print("PASS", name, flush=True)

# ---- 1. forward logZ == brute-force sum over all paths (small K, T)
K, TT = 3, 5
A = torch.softmax(torch.randn(K, K, dtype=torch.float64), -1)
e = torch.randn(2, TT, K, dtype=torch.float64)
lz = M._forward_logz(e, A)
for b in range(2):
    tot = []
    for path in itertools.product(range(K), repeat=TT):
        sc = np.log(1 / K) + e[b, 0, path[0]].item()
        for t in range(1, TT): sc += np.log(A[path[t - 1], path[t]].item()) + e[b, t, path[t]].item()
        tot.append(sc)
    bf = np.logaddexp.reduce(tot)
    assert abs(bf - lz[b].item()) < 1e-9, (bf, lz[b].item())
ok("forward logZ vs enumeration")

# ---- 2. gradient check of the forward recursion (double precision)
e2 = torch.randn(1, 4, K, dtype=torch.float64, requires_grad=True)
L2 = torch.randn(K, K, dtype=torch.float64, requires_grad=True)
assert torch.autograd.gradcheck(lambda e_, l_: M._forward_logz(e_, torch.softmax(l_, -1)), (e2, L2))
ok("gradcheck forward (emissions + transitions)")

# ---- 3. Viterbi == brute-force argmax, incl. forbidden transitions (-inf)
E = rng.normal(size=(6, K)).astype(np.float32)
lA = np.log(rng.dirichlet(np.ones(K), K)).astype(np.float32); lA[0, 2] = -np.inf; lA[2, 1] = -np.inf
best, bp = -np.inf, None
for path in itertools.product(range(K), repeat=6):
    sc = -np.log(K) + E[0, path[0]] + sum(lA[path[t - 1], path[t]] + E[t, path[t]] for t in range(1, 6))
    if sc > best: best, bp = sc, path
vp = M.viterbi(E, lA)
assert tuple(vp) == bp, (vp, bp)
ok("Viterbi vs enumeration with hard mask")

# ---- 4. segments are 0-based half-open and round-trip with a body mask
path = np.zeros(30, np.int64); path[5:12] = M.NH; path[20:30] = M.NH + 1
st, en = M.segments(path)
assert list(st) == [5, 20] and list(en) == [12, 30]
mask = np.zeros(30, bool)
for s, e_ in zip(st, en): mask[s:e_] = True
assert (mask == (path >= M.NH)).all()
ok("segments 0-based half-open round trip")

# ---- 5. blind spot: base emission logits at t do not depend on x_t when tracks are held fixed (all levels)
for level in ("U0a", "U0b", "U1"):
    m = M.ISHMM(level, copyfac=True).double()
    Tn = 300
    seq = torch.tensor(rng.integers(0, 4, (1, Tn)))
    cpb = torch.full((1, Tn, 3), 4); trk = torch.rand(1, Tn, 5, dtype=torch.float64)
    sig = torch.zeros(1, Tn, 5, dtype=torch.long); anc = torch.zeros(1, Tn, dtype=torch.long)
    x1 = torch.nn.functional.one_hot(seq, 5).double().transpose(1, 2)
    def logits(sq):
        x = torch.nn.functional.one_hot(sq, 5).double().transpose(1, 2)
        h = torch.cat([m.left(x), m.right(x.flip(-1)).flip(-1)], 1)
        if m.trk is not None:
            t_ = m.trk(trk.transpose(1, 2)); h = h + torch.cat([t_, t_], 1)
        return m.out(m.mix(h.transpose(1, 2)))
    t0 = 150; s2 = seq.clone(); s2[0, t0] = (s2[0, t0] + 1) % 4
    a, b = logits(seq), logits(s2)
    assert torch.allclose(a[0, t0], b[0, t0]), level           # position t itself unchanged
    assert not torch.allclose(a[0, t0 + 1], b[0, t0 + 1])       # neighbours do see x_t (sanity)
ok("blind-spot: logits at t independent of x_t (tracks fixed)")

# ---- 6. HSP base mapping: plus strand with gaps, minus strand, extension, self-fallback guard
LUT = "ACGT"
def mk(n): return rng.integers(0, 4, n).astype(np.uint8)
def s2str(a): return "".join(LUT[i] for i in a)
host = mk(3000); rep = mk(400)
seq = host.copy(); seq[500:900] = rep                                   # copy A (query side)
rc = (3 - rep[::-1]).astype(np.uint8); seq[2000:2400] = rc              # copy B on the minus strand
N = len(seq)
# BLAST-like row for query A (1-based 501..900) vs subject B minus strand (2400..2001); sseq in query orientation
row = ["501", "900", "2400", "2001", "100", "400", s2str(rep), s2str(rep)]
cpb, cov, nk = T.map_hsps([row], seq, N)
assert nk == 1 and (cpb[500:900, 0] == seq[500:900]).all()
# extension left of query start: partner = complement of subject base just above 2400 (minus strand)
assert cpb[499, 0] == T.COMP[seq[2400]] and cpb[460, 0] == T.COMP[seq[2439]]
assert (cov[500:900] == 1).all() and cov[499] == 0
# gapped: query has an insertion relative to subject (gap in sseq) -> that query base gets no partner
qs = s2str(rep[:200]) + s2str(rep[200:210]) + s2str(rep[210:])
ss = s2str(rep[:200]) + "-" * 10 + s2str(rep[210:])
row2 = ["501", "900", "2400", "2011", "97", "400", qs, ss]
cpb2, _, _ = T.map_hsps([row2], seq, N)
assert (cpb2[700:710, 0] == 4).all() and (cpb2[500:700, 0] == seq[500:700]).all() and (cpb2[710:900, 0] == seq[710:900]).all()
# duplicate HSP for the same partner locus is removed by dedupe
cpb3, cov3, nk3 = T.map_hsps([row, row[:]], seq, N)
assert nk3 == 1 and (cov3[500:900] == 1).all() and (cpb3[500:900, 1] == 4).all()
# self / overlapping diagonal dropped
row4 = ["501", "900", "601", "1000", "100", "400", s2str(rep), s2str(rep)]
assert T.map_hsps([row4], seq, N)[2] == 0
# R2 P0-03: two partially overlapping HSPs (50 bp on query and subject) to the SAME partner pass HSP-level dedupe,
# but the shared positions must count one partner, not two
seq5 = host.copy(); seq5[500:900] = rep; seq5[2000:2400] = rep          # plus-strand copy B
rA = ["501", "700", "2001", "2200", "100", "200", s2str(rep[:200]), s2str(rep[:200])]
rB = ["651", "900", "2151", "2400", "100", "250", s2str(rep[150:]), s2str(rep[150:])]
st = {}
cpb5, cov5, nk5 = T.map_hsps([rA, rB], seq5, N, st)
assert nk5 == 2 and (cov5[500:900] == 1).all() and (cpb5[500:900, 1] == 4).all() and st["dup_pairs"] == 130   # 50 aligned + 2x40 extension pairs that coincide with the other HSP
assert (cpb5[500:900, 0] == seq5[500:900]).all()                      # plus strand partner bases
# query-side gap (subject has an extra base): query positions stay contiguous, partner base skipped
qs6 = s2str(rep[:100]) + "-" + s2str(rep[100:])
ss6 = s2str(rep[:100]) + "A" + s2str(rep[100:])
r6 = ["501", "900", "2001", "2401", "99", "401", qs6, ss6]
cpb6, cov6, _ = T.map_hsps([r6], seq5, N)
assert (cpb6[500:900, 0] == seq5[500:900]).all() and (cov6[500:900] == 1).all()
# a genuinely different partner copy at the same query positions adds a second slot and cov 2
seq7 = seq5.copy(); seq7[1200:1600] = rep
r7 = ["501", "900", "1201", "1600", "100", "400", s2str(rep), s2str(rep)]
rB7 = ["501", "900", "2001", "2400", "100", "400", s2str(rep), s2str(rep)]
cpb7, cov7, _ = T.map_hsps([r7, rB7], seq7, N)
assert (cov7[500:900] == 2).all() and (cpb7[500:900, 1] < 4).all()
ok("HSP mapping: plus/minus, query/subject gaps, extension, HSP + per-position partner dedupe, self-diagonal")

# ---- 7. anchors are 0-based half-open
import tempfile
with tempfile.NamedTemporaryFile("w", suffix=".tsv", delete=False) as f:
    f.write("locus\tlo\thi\tstrand\tfamily\tbest_evalue\tn_hits\tprof_cov\nx:0\t0\t10\t+\tNA\t1e-9\t1\t1\n")
a = T.anchors(f.name, 50)
assert a[:10].all() and not a[10:].any()
try:
    T.anchors("/nonexistent.tsv", 50); raise SystemExit("FAIL anchors missing file not raised")
except AssertionError:
    pass
ok("anchors 0-based half-open, missing file fails closed")
print("ALL TESTS PASSED")
