#!/usr/bin/env python3
"""P2-F label-free input tracks for one genome (no truth, no IS library).

Usage: f00_tracks.py <genome.fna> <out.npz> <anchors.loci.tsv | NONE>
(R1 P0-01/P0-03/P0-12: single-record FASTA asserted; anchors 0-based half-open as written by P2-A a01_anchor.py;
 a missing anchor file is an error unless NONE is given explicitly; HSPs de-duplicated per partner locus.)

Outputs (all length N = genome length, 0-based positions):
  seq    uint8   A0 C1 G2 T3 N4
  cpb    uint8   (N,3) partner base from up to 3 other genomic copies (self-blastn HSPs, gapped alignment mapped
                 base-by-base, then ungapped extension of EXT bp beyond each HSP end); 4 = no partner
  cov    uint8   number of distinct partner loci (de-duplicated HSPs) covering the position (capped 15), before extension
  irl    uint8   best inverted-repeat arm score (matches in a 25-bp arm, seed k=8) whose OUTER-LEFT edge is here,
                 partner arm 200..8000 bp to the right
  irr    uint8   same, OUTER-RIGHT edge of the right arm
  tsdl/tsdr uint8 longest exact direct repeat (2..14 bp) flanking an IR pair (score >= IRMIN) just outside its edges
  anc    int8    1 inside a transposase locus (P2-A anchors: pyrodigal+pyhmmer on ISEScan/digIS profiles), else 0
                 (only used by supervision level U1/U2; it is a label-free generic-profile signal)
Self-hits are removed (same locus on the diagonal). Requires blastn/makeblastdb (BLASTBIN env).
"""
import sys, os, subprocess, tempfile
import numpy as np

BLAST = os.environ.get("BLASTBIN", "/home/ji/envs/p2a/bin")
EXT = 40          # ungapped extension beyond HSP ends (bp)
MINLEN = 150      # min HSP length
PID = 75          # min % identity
K = 8; ARM = 25; DMIN, DMAX = 200, 8000; IRMIN = 15
LUT = np.full(256, 4, np.uint8)
for i, c in enumerate(b"ACGT"): LUT[c] = i; LUT[c + 32] = i
COMP = np.array([3, 2, 1, 0, 4], np.uint8)


def read_fasta(p):
    nrec = sum(1 for l in open(p, "rb") if l.startswith(b">"))
    assert nrec == 1, f"{p}: {nrec} records; BLAST coordinates assume a single record"
    s = b"".join(l.strip() for l in open(p, "rb") if not l.startswith(b">"))
    return LUT[np.frombuffer(s, np.uint8)]


def self_blast(fna, N):
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR", "/tmp")) as td:
        db = f"{td}/db"
        subprocess.run([f"{BLAST}/makeblastdb", "-in", fna, "-dbtype", "nucl", "-out", db], check=True,
                       stdout=subprocess.DEVNULL)
        out = subprocess.run([f"{BLAST}/blastn", "-task", "megablast", "-query", fna, "-db", db,
                              "-perc_identity", str(PID), "-evalue", "1e-20", "-num_threads", "4",
                              "-max_target_seqs", "1", "-max_hsps", "5000",
                              "-outfmt", "6 qstart qend sstart send pident length qseq sseq"],
                             check=True, capture_output=True, text=True).stdout
    rows = [l.split("\t") for l in out.splitlines() if l]
    return rows


def dedupe(rows):
    """keep the longest HSP per (query region, partner locus): an HSP is dropped when a longer kept HSP overlaps it
    by >= 50% of the shorter on the query AND on the subject. Self / overlapping-diagonal HSPs are dropped."""
    H = []
    for r in rows:
        qs, qe, ss, se = (int(x) for x in r[:4]); L = int(r[5])
        lo, hi = min(ss, se), max(ss, se)
        if L < MINLEN or not (hi < qs or lo > qe): continue
        H.append((L, qs, qe, lo, hi, r))
    H.sort(key=lambda h: -h[0])
    keep = []; kq = np.zeros((0, 4), np.int64)
    for h in H:
        L, qs, qe, lo, hi, r = h
        if len(kq):
            oq = np.minimum(kq[:, 1], qe) - np.maximum(kq[:, 0], qs) + 1
            os_ = np.minimum(kq[:, 3], hi) - np.maximum(kq[:, 2], lo) + 1
            dup = (oq >= 0.5 * np.minimum(kq[:, 1] - kq[:, 0] + 1, qe - qs + 1)) & \
                  (os_ >= 0.5 * np.minimum(kq[:, 3] - kq[:, 2] + 1, hi - lo + 1))
            if dup.any(): continue
        keep.append(r); kq = np.vstack([kq, [qs, qe, lo, hi]])
    return keep


PW = 10   # partner coordinates within PW bp at the same query position = the same partner copy (R2 P0-03)


def map_hsps(rows, seq, N, stats=None):
    """Map de-duplicated HSPs base-by-base to (query pos, partner pos, partner base, HSP length, is_ext) pairs,
    then de-duplicate per query position: partners whose subject coordinates lie within PW bp of each other are one
    copy (keep the pair from the longest HSP). cov = distinct aligned partners; cpb = top-3 distinct partners by
    HSP length (aligned or extension)."""
    Q, S, B, Ls, X = [], [], [], [], []
    nkept = 0
    for r in dedupe(rows):
        qs, qe, ss, se = (int(x) for x in r[:4]); L = int(r[5])
        qseq, sseq = r[6].strip(), r[7].strip()
        plus = se >= ss
        qpos, spos = qs - 1, ss - 1
        qi = []; si = []; sb = []
        for a, b in zip(qseq, sseq):
            if a != "-" and b != "-":
                qi.append(qpos); si.append(spos); sb.append(b)
            if a != "-": qpos += 1
            if b != "-": spos += 1 if plus else -1
        sbv = LUT[np.frombuffer("".join(sb).encode(), np.uint8)]   # already in query orientation (blast prints)
        qa, qb = qs - 1, qe - 1
        sa, sb_ = ss - 1, se - 1
        own = lambda x: qa - EXT <= x <= qb + EXT          # partner must not fall back into this copy
        eq, es, eb = [], [], []
        for d in range(1, EXT + 1):
            q = qa - d; s_ = sa - d if plus else sa + d
            if 0 <= q < N and 0 <= s_ < N and not own(s_):
                eq.append(q); es.append(s_); eb.append(seq[s_] if plus else COMP[seq[s_]])
            q = qb + d; s_ = sb_ + d if plus else sb_ - d
            if 0 <= q < N and 0 <= s_ < N and not own(s_):
                eq.append(q); es.append(s_); eb.append(seq[s_] if plus else COMP[seq[s_]])
        n1, n2 = len(qi), len(eq)
        Q += [np.array(qi, np.int64), np.array(eq, np.int64)]
        S += [np.array(si, np.int64), np.array(es, np.int64)]
        B += [sbv, np.array(eb, np.uint8)]
        Ls += [np.full(n1 + n2, L, np.int32)]
        X += [np.zeros(n1, bool), np.ones(n2, bool)]
        nkept += 1
    cpb = np.full((N, 3), 4, np.uint8); cov = np.zeros(N, np.uint16)
    if nkept == 0:
        if stats is not None: stats.update(pairs=0, dup_pairs=0, dupfrac=0.0)
        return cpb, cov.astype(np.uint8), 0
    Q = np.concatenate(Q); S = np.concatenate(S); B = np.concatenate(B); Ls = np.concatenate(Ls); X = np.concatenate(X)
    o = np.lexsort((S, Q)); Q, S, B, Ls, X = Q[o], S[o], B[o], Ls[o], X[o]
    newc = np.ones(len(Q), bool); newc[1:] = (Q[1:] != Q[:-1]) | (S[1:] - S[:-1] > PW)
    cid = np.cumsum(newc) - 1                                  # partner cluster id (per query position)
    # representative of each cluster: longest HSP, aligned preferred over extension
    o2 = np.lexsort((X, -Ls, cid)); first = np.ones(len(o2), bool); first[1:] = cid[o2][1:] != cid[o2][:-1]
    rep = o2[first]
    qR, bR, lR = Q[rep], B[rep], Ls[rep]
    alignedc = np.zeros(cid[-1] + 1, bool); np.logical_or.at(alignedc, cid, ~X)
    np.add.at(cov, Q[newc][alignedc[cid[newc]]], 1)
    # top-3 clusters per query position by HSP length
    o3 = np.lexsort((-lR, qR)); qR, bR = qR[o3], bR[o3]
    st = np.ones(len(qR), bool); st[1:] = qR[1:] != qR[:-1]
    rank = np.arange(len(qR)) - np.maximum.accumulate(np.where(st, np.arange(len(qR)), 0))
    k = rank < 3
    cpb[qR[k], rank[k]] = bR[k]
    if stats is not None:
        stats.update(pairs=int(len(Q)), dup_pairs=int(len(Q) - newc.sum()), dupfrac=float(1 - newc.sum() / len(Q)))
    return cpb, np.minimum(cov, 15).astype(np.uint8), nkept


def ir_tracks(seq):
    N = len(seq)
    s = seq.astype(np.int64); ok = s < 4
    s4 = np.where(ok, s, 0)
    n = N - K + 1
    code = np.zeros(n, np.int64); rcode = np.zeros(n, np.int64); bad = np.zeros(n, bool)
    for j in range(K):
        code = code * 4 + s4[j:j + n]
        rcode = rcode * 4 + (3 - s4[K - 1 - j:K - 1 - j + n])
        bad |= ~ok[j:j + n]
    key = (code << 24) | np.arange(n)
    key[bad] = -1
    order = np.sort(key[~bad])
    qlo = (rcode << 24) | (np.arange(n) + DMIN)
    qhi = (rcode << 24) | np.minimum(np.arange(n) + DMAX, (1 << 24) - 1)
    lo = np.searchsorted(order, qlo); hi = np.searchsorted(order, qhi, side="right")
    lo[bad] = 0; hi[bad] = 0
    cnt = hi - lo
    I = np.repeat(np.arange(n), cnt)
    off = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    P = order[np.repeat(lo, cnt) + off] & ((1 << 24) - 1)
    # pair (I,P): s[I+d] pairs with comp(s[P+K-1-d]); score 25-bp arms with outer edge I+d0, d0 in [-17,0]
    D = np.arange(-17, K + 17)
    starts = np.arange(0, 18)                      # index into D for d0=-17..0
    Ls, Rs, Ss = [], [], []
    for c0 in range(0, len(I), 100000):
        Ic, Pc = I[c0:c0 + 100000], P[c0:c0 + 100000]
        li = Ic[:, None] + D[None, :]; ri = Pc[:, None] + K - 1 - D[None, :]
        lic, ric = np.clip(li, 0, N - 1), np.clip(ri, 0, N - 1)
        m = (li >= 0) & (li < N) & (ri >= 0) & (ri < N) & (s4[lic] == 3 - s4[ric]) & ok[lic] & ok[ric]
        cs = np.concatenate([np.zeros((len(Ic), 1), np.int32), np.cumsum(m, 1, dtype=np.int32)], 1)
        sc = cs[:, starts + ARM] - cs[:, starts]
        sc = np.where(m[:, starts], sc, 0)         # first base of arm must match (sharp outer edge)
        b = sc.argmax(1); best = sc[np.arange(len(Ic)), b]   # best score, ties -> outermost
        keep = best >= IRMIN
        Ls.append((Ic + D[b])[keep]); Rs.append((Pc + K - 1 - D[b])[keep]); Ss.append(best[keep])
    L = np.concatenate(Ls) if Ls else np.zeros(0, np.int64); R = np.concatenate(Rs) if Rs else L.copy()
    S = (np.concatenate(Ss) if Ss else np.zeros(0)).astype(np.uint8); keep = S
    irl = np.zeros(N, np.uint8); irr = np.zeros(N, np.uint8)
    np.maximum.at(irl, L, S); np.maximum.at(irr, R, S)
    tsdl = np.zeros(N, np.uint8); tsdr = np.zeros(N, np.uint8)
    for l, r in zip(L, R):
        t = 0
        for tt in range(2, 15):
            if l - tt < 0 or r + tt >= N: break
            a_, b_ = seq[l - tt:l], seq[r + 1:r + 1 + tt]
            if (a_ < 4).all() and np.array_equal(a_, b_): t = tt
        if t:
            tsdl[l] = max(tsdl[l], t); tsdr[r] = max(tsdr[r], t)
    return irl, irr, tsdl, tsdr, int(len(L)), int(len(I))


def anchors(p, N):
    """P2-A loci: lo/hi are 0-based half-open (a01_anchor.py: g.begin - 1, g.end)."""
    a = np.zeros(N, np.int8)
    if p == "NONE": return a
    assert os.path.exists(p), f"anchor file missing: {p}"
    for l in open(p):
        if l.startswith("locus"): continue
        f = l.split("\t"); lo, hi = int(f[1]), int(f[2])
        assert 0 <= lo < hi <= N, (p, lo, hi, N)
        a[lo:hi] = 1
    return a


if __name__ == "__main__":
    fna, out = sys.argv[1], sys.argv[2]
    anc_p = sys.argv[3]
    seq = read_fasta(fna); N = len(seq)
    rows = self_blast(fna, N)
    st = {}
    cpb, cov, nh = map_hsps(rows, seq, N, st)
    irl, irr, tsdl, tsdr, nir, npair = ir_tracks(seq)
    tmp = out + ".tmp.npz"
    np.savez_compressed(tmp, seq=seq, cpb=cpb, cov=cov, irl=irl, irr=irr, tsdl=tsdl, tsdr=tsdr, anc=anchors(anc_p, N),
                        dupfrac=np.float32(st["dupfrac"]), version=np.array("tracks_v1"))
    os.replace(tmp, out)
    print(f"{os.path.basename(fna)} N={N} hsps={nh} ir_pairs={nir}/{npair} cov>0={np.mean(cov>0):.4f} "
          f"cpb>0={np.mean(cpb[:,0]<4):.4f} dup_pairs={st['dup_pairs']}/{st['pairs']} ({st['dupfrac']:.4f})", flush=True)
