#!/usr/bin/env python3
"""P2-F: Vipsania-style IS-structure model = blind-spot sequence encoder + embedded IS-topology HMM.

R1 wording (ChatGPT P0-02, P1-01): a self-supervised IS-topology structured model with blind-spot sequence
prediction and sequence-derived structural evidence. The training objective is a composite emission objective
(HMM path-summed score of per-position emission potentials), NOT a normalised joint sequence likelihood and not a
strict MLM once the label-free tracks (computed from the full sequence) are used. The 'L'/'R' chains are generic
left/right boundary states (no complementarity constraint): they must not be read as TIRs.
Coordinates: decode writes 0-based half-open segments [b0, b1) as truth v2 (body = G[b0:b1]).

Vipsania (Gaius-Augustus/Vipsania 1.1.0, bricks2marble AnnotationHMM) trains an MLM with an HMM layer whose
states are wired as a gene structure; the HMM has a trainable "stream" emitter over the network embedding plus
FROZEN biological emitters (genetic code, splice signals) and a repeats emitter. We transfer the idea to IS:

  states: 3 host states | per IS class c (C classes): left boundary chain L1..Lm -> body B (self loop) -> right
  boundary chain R1..Rm (generic boundary states, not TIRs)
  emission potential of base x_t in state k (the sequence encoder does not read x_t; with tracks in the encoder
  this is no longer a strict blind-spot MLM, see above):
      p_k(x_t) = w_k * copy(x_t)  +  (1 - w_k) * softmax(W_k h_t)[x_t]          (copy term only if enabled)
      h_t = f(left context x_<t, right context x_>t [, label-free tracks])
      copy(x_t) = mean over other genomic copies of (1-eps if x_t == partner base else eps/3)
  optional label-free observation channels (signal emitters, learned per state group):
      binned IR-arm score at outer-left / outer-right edge, binned flanking direct-repeat (TSD) length
  optional transposase anchor channel (U1/U2): P(anchor | host) is FIXED at 1e-3 (soft constraint that
      anchored ORFs sit in IS states); P(anchor | IS states) is learned.
Objective: negative composite emission objective (forward-algorithm path sum; no event labels at any level).
Diagnostic --notrkenc (R2 P1-01): no track convolution into the encoder.

Levels (flags): U0a seq only; U0b + copy + signal channels + tracks in encoder; U1 = U0b + anchor channel.
Input tracks must carry version tracks_v1 (f00 with per-position partner de-duplication, R2 P0-03/P0-12).
Usage (train+decode one genome or a pool):
  f01_ishmm.py train --level U0b --tracks a.npz[,b.npz] --out run_dir [--steps 400 --seed 1 --init model.pt]
  f01_ishmm.py decode --model run_dir/model.pt --tracks a.npz --out a.segs.tsv
"""
import argparse, os, time, json
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

NH, M_CH = 3, 4                      # host states, TIR chain length


def build_topology(C):
    names = [f"H{i}" for i in range(NH)]
    for c in range(C):
        names += [f"L{j}c{c}" for j in range(M_CH)] + [f"Bc{c}"] + [f"R{j}c{c}" for j in range(M_CH)]
    K = len(names); ix = {n: i for i, n in enumerate(names)}
    allow = np.zeros((K, K), bool); fixed = np.zeros((K, K), bool)
    for i in range(NH):
        for j in range(NH): allow[ix[f"H{i}"], ix[f"H{j}"]] = True
        for c in range(C): allow[ix[f"H{i}"], ix[f"L0c{c}"]] = True
    for c in range(C):
        for j in range(M_CH - 1):
            allow[ix[f"L{j}c{c}"], ix[f"L{j+1}c{c}"]] = fixed[ix[f"L{j}c{c}"], ix[f"L{j+1}c{c}"]] = True
            allow[ix[f"R{j}c{c}"], ix[f"R{j+1}c{c}"]] = fixed[ix[f"R{j}c{c}"], ix[f"R{j+1}c{c}"]] = True
        allow[ix[f"L{M_CH-1}c{c}"], ix[f"Bc{c}"]] = fixed[ix[f"L{M_CH-1}c{c}"], ix[f"Bc{c}"]] = True
        allow[ix[f"Bc{c}"], ix[f"Bc{c}"]] = allow[ix[f"Bc{c}"], ix[f"R0c{c}"]] = True
        for i in range(NH): allow[ix[f"R{M_CH-1}c{c}"], ix[f"H{i}"]] = True
    # state groups for signal emitters: 0 host, 1 L-first, 2 L-other, 3 body, 4 R-other, 5 R-last
    grp = np.zeros(K, np.int64)
    for n, i in ix.items():
        if n[0] == "H": grp[i] = 0
        elif n.startswith("L0"): grp[i] = 1
        elif n[0] == "L": grp[i] = 2
        elif n[0] == "B": grp[i] = 3
        elif n.startswith(f"R{M_CH-1}"): grp[i] = 5
        else: grp[i] = 4
    return names, allow, fixed, grp


def init_logits(names, allow, body_len=1200.0, entry=2e-4):
    K = len(names); L = np.full((K, K), -1e4, np.float32)
    C = sum(1 for n in names if n.startswith("L0"))         # per-class entry prob; total entry = C * entry
    for i, n in enumerate(names):
        js = np.where(allow[i])[0]
        if n[0] == "H":
            for j in js:
                L[i, j] = np.log(entry) if names[j][0] == "L" else np.log((1 - entry * C) / NH)
        elif n[0] == "B":
            for j in js:
                L[i, j] = np.log(1 - 1 / body_len) if j == i else np.log(1 / body_len)
        else:
            for j in js: L[i, j] = 0.0
    return L


def binned(z):
    irl = np.digitize(z["irl"], [15, 18, 21]).astype(np.uint8)      # 0: none, 1: 15-17, 2: 18-20, 3: 21+
    irr = np.digitize(z["irr"], [15, 18, 21]).astype(np.uint8)
    tl = np.digitize(z["tsdl"], [2, 5, 9]).astype(np.uint8)
    tr = np.digitize(z["tsdr"], [2, 5, 9]).astype(np.uint8)
    cv = np.digitize(z["cov"], [1, 2, 4]).astype(np.uint8)            # 0: no other copy, 1: 1, 2: 2-3, 3: 4+
    return np.stack([irl, irr, tl, tr, cv], -1)


TRACKS_VERSION = "tracks_v1"   # R2 P0-12: refuse stale track files built before the per-partner de-duplication


def load(p):
    z = np.load(p)
    assert "version" in z.files and str(z["version"]) == TRACKS_VERSION, f"FAIL-CLOSED stale tracks {p}"
    trk = np.stack([np.minimum(z["cov"], 15) / 15.0, z["irl"] / 25.0, z["irr"] / 25.0,
                    z["tsdl"] / 14.0, z["tsdr"] / 14.0], -1).astype(np.float16)
    return dict(seq=z["seq"].astype(np.uint8), cpb=z["cpb"].astype(np.uint8), trk=trk, sig=binned(z),
                anc=z["anc"].astype(np.uint8))


def totensor(k, v):
    return torch.tensor(v.astype(np.float32 if k == "trk" else np.int64))


class Causal(nn.Module):
    """sees x[<= t-1] only (input shifted by one, causal dilated convs)."""
    def __init__(self, cin, d, dils=(1, 2, 4, 8, 16, 32), k=5):
        super().__init__()
        self.inp = nn.Conv1d(cin, d, 1)
        self.convs = nn.ModuleList([nn.Conv1d(d, d, k, dilation=q) for q in dils])
        self.pads = [(k - 1) * q for q in dils]
    def forward(self, x):                       # x: B,C,T
        x = F.pad(x, (1, 0))[..., :-1]
        h = self.inp(x)
        for c, p in zip(self.convs, self.pads):
            h = h + F.gelu(c(F.pad(h, (p, 0))))
        return h


class ISHMM(nn.Module):
    def __init__(self, level, C=2, d=48, covobs=True, copyfac=False, hostlearn=False, anc_host=1e-3, notrkenc=False):
        super().__init__()
        self.hostlearn = hostlearn  # R1 P0-04 diagnostic: host learns its own partner-match rate instead of fixed 1/4
        self.anc_host = anc_host    # R1 P0-04 sensitivity: fixed P(anchor | host)
        self.copyfac = copyfac   # F-06: per-copy factorised partner-base channel instead of the mixture
        self.level = level; self.use_copy = level != "U0a"; self.use_sig = level != "U0a"
        self.use_cov = self.use_sig and covobs        # F-05: copy-presence observation channel
        self.use_anc = level in ("U1", "U2")
        self.names, allow, fixed, grp = build_topology(C)
        K = self.K = len(self.names)
        self.register_buffer("allow", torch.tensor(allow)); self.register_buffer("grp", torch.tensor(grp))
        self.tlog = nn.Parameter(torch.tensor(init_logits(self.names, allow)))
        self.left = Causal(5, d); self.right = Causal(5, d)
        ntrk = 5 if self.use_sig else 0
        # R2 P1-01 diagnostic: notrkenc drops the track convolution into the encoder (discrete track emissions kept)
        self.trk = nn.Conv1d(ntrk, d, 9, padding=4) if ntrk and not notrkenc else None
        self.mix = nn.Sequential(nn.Linear(2 * d, d), nn.GELU())
        self.out = nn.Linear(d, K * 4)
        nn.init.normal_(self.out.weight, std=0.05)
        self.wlogit = nn.Parameter(torch.where(torch.tensor(grp) == 0, -3.0, 1.0)
                                   + 0.1 * torch.randn(K))          # copy-mixing weight per state
        self.sig = nn.Parameter(torch.zeros(6, 4, 4))                  # group x channel x bin (log-probs via softmax)
        cinit = torch.tensor([[3.0, 0, 0, 0]] + [[0.0, 1, 1, 1]] * 5)  # host starts favouring "no other copy"
        self.covp = nn.Parameter(cinit)                                 # group x cov-bin logits (learned)
        self.anc = nn.Parameter(torch.zeros(6))                         # logit P(anchor | group); host fixed
        self.eps = 0.02
        self.epslogit = nn.Parameter(torch.full((6,), float(np.log(0.03 / 0.97))))
        self.hostlogit = nn.Parameter(torch.tensor(float(np.log(0.25 / 0.75))))

    def trans(self):
        L = self.tlog.masked_fill(~self.allow, -1e4)
        return torch.softmax(L, -1)

    def emissions(self, seq, cpb, trk, sig, anc):
        """seq B,T ; cpb B,T,3 ; trk B,T,5 ; sig B,T,4 ; anc B,T -> log e  B,T,K"""
        x1 = F.one_hot(seq, 5).float().transpose(1, 2)
        hl = self.left(x1)
        hr = self.right(x1.flip(-1)).flip(-1)
        h = torch.cat([hl, hr], 1)
        if self.trk is not None:
            t = self.trk(trk.transpose(1, 2)); h = h + torch.cat([t, t], 1)
        h = self.mix(h.transpose(1, 2))
        q = F.log_softmax(self.out(h).view(*seq.shape, self.K, 4), -1)       # B,T,K,4
        xs = seq.clamp(max=3)
        lp = q.gather(-1, xs[..., None, None].expand(*seq.shape, self.K, 1))[..., 0]   # B,T,K
        if self.use_copy and self.copyfac:
            # observation of each partner base c: IS states P(p_c == x_t) = 1 - eps_g (learned per group),
            # host fixed 1/4 (partner unrelated). Contributes sum_c log P(p_c | x_t, state).
            has = (cpb < 4).float(); mt = (cpb == xs[..., None]).float() * has
            nm = mt.sum(-1); nh = has.sum(-1)                               # matches, partners  (B,T)
            e = torch.sigmoid(self.epslogit)[self.grp]                      # K
            lm = torch.log1p(-e); lx = torch.log(e / 3)
            lc = nm[..., None] * lm + (nh - nm)[..., None] * lx              # B,T,K
            host = (self.grp == 0)
            if self.hostlearn:
                th = torch.sigmoid(self.hostlogit)
                lh = nm * torch.log(th) + (nh - nm) * torch.log((1 - th) / 3)
            else:
                lh = nh * np.log(0.25)
            lc = torch.where(host, lh[..., None].expand_as(lc), lc)
            lp = lp + lc
        elif self.use_copy:
            has = cpb < 4
            mt = torch.where(cpb == xs[..., None], 1 - self.eps, self.eps / 3) * has
            n = has.sum(-1)
            pc = mt.sum(-1) / n.clamp(min=1)
            w = torch.sigmoid(self.wlogit)
            mixd = torch.logaddexp(torch.log(w) + torch.log(pc.clamp(min=1e-9))[..., None], torch.log1p(-w) + lp)
            lp = torch.where((n > 0)[..., None], mixd, lp)
        lp = torch.where((seq == 4)[..., None], torch.zeros_like(lp), lp)       # N: no evidence
        if self.use_sig:
            ls = F.log_softmax(self.sig, -1)                 # 6,4,4
            g = ls[self.grp]                                 # K,4,4
            for ch in range(4):
                lp = lp + g[:, ch, :].T[sig[..., ch]]        # B,T,K
        if self.use_cov:
            lc = F.log_softmax(self.covp, -1)[self.grp]      # K,4
            lp = lp + lc.T[sig[..., 4]]
        if self.use_anc:
            a = self.anc.clone(); a = torch.cat([torch.tensor([float(np.log(self.anc_host) - np.log1p(-self.anc_host))], dtype=a.dtype), a[1:]])
            la = F.logsigmoid(a)[self.grp]; lna = F.logsigmoid(-a)[self.grp]
            lp = lp + torch.where(anc[..., None] > 0, la, lna)
        return lp

    def nll(self, e):
        """scaled forward algorithm; e: B,T,K log emissions -> mean -log p per base"""
        B, T, K = e.shape
        return -_forward_logz(e, self.trans()).sum() / (B * T)


@torch.jit.script
def _forward_logz(e: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
    mx = e.max(-1, keepdim=True).values
    em = torch.exp(e - mx)
    K = e.shape[2]
    alpha = em[:, 0] / K
    c = alpha.sum(-1, keepdim=True)
    logZ = torch.log(c[:, 0]) + mx[:, 0, 0]
    alpha = alpha / c
    for t in range(1, e.shape[1]):
        alpha = torch.mm(alpha, A) * em[:, t]
        c = alpha.sum(-1, keepdim=True)
        logZ = logZ + torch.log(c[:, 0]) + mx[:, t, 0]
        alpha = alpha / c
    return logZ


def windows(D, T, n, rng):
    out = {k: [] for k in ("seq", "cpb", "trk", "sig", "anc")}
    for _ in range(n):
        g = D[rng.integers(len(D))]
        s = rng.integers(0, len(g["seq"]) - T)
        for k in out: out[k].append(g[k][s:s + T])
    return {k: totensor(k, np.stack(v)) for k, v in out.items()}


def train(a):
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    torch.set_num_threads(a.threads)
    D = [load(p) for p in a.tracks.split(",")]
    m = ISHMM(a.level, C=a.C, covobs=not a.no_covobs, copyfac=a.copyfac, hostlearn=a.hostlearn, anc_host=a.anc_host,
              notrkenc=a.notrkenc)
    if a.init: m.load_state_dict(torch.load(a.init))
    opt = torch.optim.Adam(m.parameters(), lr=a.lr)
    os.makedirs(a.out, exist_ok=True)
    log = open(f"{a.out}/train.log", "a"); t0 = time.time()
    json.dump(vars(a), open(f"{a.out}/args.json", "w"))
    for step in range(a.steps):
        b = windows(D, a.T, a.batch, rng)
        e = m.emissions(b["seq"], b["cpb"], b["trk"], b["sig"], b["anc"])
        loss = m.nll(e)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        if step % 20 == 0 or step == a.steps - 1:
            A = m.trans().detach().numpy()
            bl = [1 / (1 - A[i, i]) for i, n in enumerate(m.names) if n[0] == "B"]
            entry = A[:NH][:, [i for i, n in enumerate(m.names) if n.startswith("L0")]].sum(1).mean()
            msg = f"step {step} nll {loss.item():.4f} bodylen {[round(x) for x in bl]} entry {entry:.2e} " \
                  f"w {np.round(torch.sigmoid(m.wlogit).detach().numpy()[[0, NH, NH + M_CH]], 2).tolist()} {time.time()-t0:.0f}s"
            print(msg, flush=True); log.write(msg + "\n"); log.flush()
            torch.save(m.state_dict(), f"{a.out}/model.pt")
    json.dump(vars(a) | {"steps_done": a.steps}, open(f"{a.out}/args.json", "w"))


def viterbi(E, lA):
    """E: (N,K) log emissions, lA: (K,K) log transitions (-inf = forbidden), uniform start. Returns best path."""
    N, K = E.shape
    bp = np.zeros((N, K), np.int8); v = E[0] - np.log(K)
    for t in range(1, N):
        sc = v[:, None] + lA
        bp[t] = sc.argmax(0); v = sc.max(0) + E[t]
    path = np.zeros(N, np.int64); path[-1] = v.argmax()
    for t in range(N - 1, 0, -1): path[t - 1] = bp[t, path[t]]
    return path


def segments(path):
    """maximal runs of non-host states -> 0-based half-open [start, end)."""
    isst = path >= NH
    d = np.diff(np.concatenate([[0], isst.astype(np.int8), [0]]))
    return np.where(d == 1)[0], np.where(d == -1)[0]


@torch.no_grad()
def decode(a):
    torch.set_num_threads(a.threads)
    args = json.load(open(os.path.join(os.path.dirname(a.model), "args.json")))
    m = ISHMM(args["level"], C=args["C"], covobs=not args.get("no_covobs", True), copyfac=args.get("copyfac", False),
              hostlearn=args.get("hostlearn", False), anc_host=args.get("anc_host", 1e-3),
              notrkenc=args.get("notrkenc", False))
    miss = m.load_state_dict(torch.load(a.model, weights_only=True), strict=False)
    assert set(miss.missing_keys) <= {"epslogit", "hostlogit"} and not miss.unexpected_keys, miss
    m.eval()
    g = load(a.tracks); N = len(g["seq"]); K = m.K
    E = np.zeros((N, K), np.float32); CH, PAD = 200000, 400
    for s in range(0, N, CH):
        lo, hi = max(0, s - PAD), min(N, s + CH + PAD)
        b = {k: totensor(k, v[lo:hi][None]) for k, v in g.items()}
        e = m.emissions(b["seq"], b["cpb"], b["trk"], b["sig"], b["anc"])[0].numpy()
        E[s:min(N, s + CH)] = e[s - lo:s - lo + min(CH, N - s)]
    At = m.trans().numpy(); allow = m.allow.numpy()
    lA = np.where(allow, np.log(np.maximum(At, 1e-38)), -np.inf).astype(np.float32)   # R1 P1-03: hard topology mask
    path = viterbi(E, lA)
    st, en = segments(path)
    cls = [m.names[path[s]][-1] for s in st]
    with open(a.out + ".tmp", "w") as f:
        f.write("b0\tb1\tcls\n")
        for s, e_, c in zip(st, en, cls): f.write(f"{s}\t{e_}\t{c}\n")       # 0-based half-open
    os.replace(a.out + ".tmp", a.out)                       # atomic: a segs file exists only after success
    print(f"decoded {len(st)} segments, IS fraction {(path >= NH).mean():.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd")
    ap.add_argument("--level", default="U0b"); ap.add_argument("--tracks"); ap.add_argument("--out")
    ap.add_argument("--model"); ap.add_argument("--init"); ap.add_argument("--C", type=int, default=2)
    ap.add_argument("--steps", type=int, default=400); ap.add_argument("--T", type=int, default=6144)
    ap.add_argument("--batch", type=int, default=12); ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--seed", type=int, default=1); ap.add_argument("--no_covobs", action="store_true"); ap.add_argument("--copyfac", action="store_true")
    ap.add_argument("--hostlearn", action="store_true"); ap.add_argument("--anc_host", type=float, default=1e-3); ap.add_argument("--notrkenc", action="store_true"); ap.add_argument("--threads", type=int, default=6)
    a = ap.parse_args()
    train(a) if a.cmd == "train" else decode(a)
