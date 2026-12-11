"""Shared code for the neural experiments of Supplementary Section S10 (v91):
exact teacher (bitmask recursion), the hierarchical policy of the release (vectorised, checkpoint-compatible),
a capacity-matched flat graph network, and evaluation against exact answers."""
import math, random, csv, pickle, os, sys
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch
from torch import nn
torch.set_num_threads(1)
REPO = Path(os.environ.get("PCJ_RESEARCH", Path(__file__).resolve().parents[2]))  # research/ of this repository

def released():
    src = (REPO / "hgtflow" / "prototype.py").read_text()
    part = src[src.index("def modular_graph"):src.index("class HierarchicalPolicy")]
    ns = dict(np=np, math=math, lru_cache=lru_cache, random=random); exec(part, ns)
    return ns["modular_graph"], ns["ExactMerger"]

class Problem:
    """One interface network with scores: every state, its legal splits, their exact probabilities."""
    def __init__(self, adj, W, join_weight="interfaces"):
        """join_weight "interfaces": mean crossing score x log(1 + number), the weighting of the manuscript; "time": the summed crossing scores divided
        by the time of the join (subunits of the new subcomplex - 1), as pcjigsaw-analyse --join-weight time."""
        self.join_weight = join_weight
        self.adj = np.asarray(adj, dtype=np.float32); self.W = np.asarray(W, dtype=np.float32); n = self.n = len(adj); N = 1 << n
        nb = [sum(1 << j for j in range(n) if adj[i][j]) for i in range(n)]
        conn = bytearray(N)
        for m in range(1, N):
            found = m & -m; todo = found
            while todo:
                q = todo & -todo; todo -= q
                nx = nb[q.bit_length() - 1] & m & ~found; found |= nx; todo |= nx
            conn[m] = found == m
        EC = [0] * N; EW = [0.0] * N
        for m in range(1, N):
            low = m & -m; i = low.bit_length() - 1; rest = m ^ low; x = nb[i] & rest; c = 0; w = 0.0
            while x:
                q = x & -x; x -= q; c += 1; w += float(self.W[i, q.bit_length() - 1])
            EC[m] = EC[rest] + c; EW[m] = EW[rest] + w
        order = sorted((m for m in range(1, N) if conn[m]), key=lambda m: bin(m).count("1"))
        logZ = {}; st = {}
        for m in order:
            if m & (m - 1) == 0: logZ[m] = 0.0; continue
            anchor = m & -m; rest = m ^ anchor; sub = rest; A = []; Bp = []; pot = []; L = []
            while True:
                a = sub | anchor; b = m ^ a
                if b and conn[a] and conn[b]:
                    c = EC[m] - EC[a] - EC[b]; w = EW[m] - EW[a] - EW[b]; p = w / (bin(m).count("1") - 1) if join_weight == "time" else (w / c) * math.log1p(c)
                    A.append(a); Bp.append(b); pot.append(p); L.append(logZ[a] + logZ[b] + p)
                if sub == 0: break
                sub = (sub - 1) & rest
            L = np.array(L); mx = L.max(); z = mx + math.log(np.exp(L - mx).sum()); logZ[m] = z
            p = np.exp(L - z); st[m] = (np.array(A, dtype=np.int64), np.array(Bp, dtype=np.int64), np.array(pot, dtype=np.float32), (p / p.sum()).astype(np.float32))
        self.logZ = logZ; self.states = st; self.full = N - 1
        self.bits = torch.tensor(((np.arange(N)[:, None] >> np.arange(n)[None]) & 1).astype(np.float32))
        self.tadj = torch.tensor(self.adj); self.tW = torch.tensor(self.W)
        self.choice = [m for m in st if len(st[m][0]) > 1]
    def exact_reach(self):
        r = {self.full: 1.0}
        for m in sorted(self.states, key=lambda m: -bin(m).count("1")):
            rm = r.get(m, 0.0)
            if rm == 0.0: continue
            A, B, _, p = self.states[m]
            for a, b, pr in zip(A.tolist(), B.tolist(), p.tolist()):
                if a & (a - 1): r[a] = r.get(a, 0.0) + rm * pr
                if b & (b - 1): r[b] = r.get(b, 0.0) + rm * pr
        return r

def arc_problem(cache="arc_problem.pkl", scores=None, join_weight="interfaces"):
    """scores: a JSON file {"chainA+chainB": score} that replaces the atom pairs as the score of each interface of 7ARC."""
    if scores or join_weight != "interfaces": cache = "arc_problem_%s_%s.pkl" % (join_weight, os.path.splitext(os.path.basename(scores))[0] if scores else "atom_pairs")
    if os.path.exists(cache): return pickle.load(open(cache, "rb"))
    rows = list(csv.DictReader(open(REPO / "results" / "7arc_contacts_annotated.csv")))
    if scores:
        import json as _json
        sc = _json.load(open(scores)); sc = sc.get("scores", sc)
        for r in rows: r["atom_pairs"] = sc[r["chain_a"] + "+" + r["chain_b"]] if r["chain_a"] + "+" + r["chain_b"] in sc else sc[r["chain_b"] + "+" + r["chain_a"]]
    chains = sorted({r["chain_a"] for r in rows} | {r["chain_b"] for r in rows}); idx = {c: i for i, c in enumerate(chains)}; n = len(chains)
    vals = np.array([math.log1p(float(r["atom_pairs"])) for r in rows]); mean = vals.mean(); sd = max(vals.std(), 1.0)
    adj = np.zeros((n, n), dtype=np.float32); W = np.zeros((n, n), dtype=np.float32)
    for r in rows:
        i, j = idx[r["chain_a"]], idx[r["chain_b"]]; adj[i, j] = adj[j, i] = 1
        W[i, j] = W[j, i] = float(np.clip((math.log1p(float(r["atom_pairs"])) - mean) / sd, -1.5, 1.5))
    P = Problem(adj, W, join_weight); P.reach = P.exact_reach(); pickle.dump(P, open(cache, "wb")); return P

class Encoder(nn.Module):
    def __init__(self, nin, d=32, heads=4, layers=2):
        super().__init__(); self.proj = nn.Linear(nin, d)
        self.layers = nn.ModuleList([nn.MultiheadAttention(d, heads, batch_first=True) for _ in range(layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(d) for _ in range(layers)])
    def encode(self, x, adj):                         # x: (batch, n, nin)
        n = adj.shape[0]; h = self.proj(x)
        bias = torch.where((adj > 0) | torch.eye(n, dtype=torch.bool), 0.0, -5.0)
        for layer, norm in zip(self.layers, self.norms):
            out, _ = layer(h, h, h, attn_mask=bias, need_weights=False); h = norm(h + out)
        return h

def split_scalars(P, A, B):
    n = P.n; nz = torch.einsum("si,ij,sj->s", A, P.tadj, B).clamp(min=1.0); score = torch.einsum("si,ij,sj->s", A, P.tadj * P.tW, B) / nz
    return torch.stack([A.sum(1) / n, B.sum(1) / n, nz / n, score, score.abs()], 1)

class Hierarchical(Encoder):
    """The released policy: one encoding of the subunits, then pooled representations of the subcomplex and its two parts."""
    def __init__(self, d=32, flow_head=False):
        super().__init__(3, d); self.scorer = nn.Sequential(nn.Linear(4 * d + 5, 64), nn.ReLU(), nn.Linear(64, 1))
        self.flow = nn.Sequential(nn.Linear(d + 2, 64), nn.ReLU(), nn.Linear(64, 1)) if flow_head else None
    def node_h(self, P, mask):
        n = P.n; M = P.bits[mask]
        x = torch.cat([P.tadj.sum(-1, keepdim=True) / max(1, n - 1), (P.tadj * P.tW).sum(-1, keepdim=True) / max(1, n - 1), M[:, None]], -1)
        return self.encode(x[None], P.tadj)[0], M
    def forward(self, P, mask, a_idx, b_idx):
        h, M = self.node_h(P, mask); A = P.bits[a_idx]; B = P.bits[b_idx]
        parent = (M @ h) / M.sum(); z1 = (A @ h) / A.sum(1, keepdim=True); z2 = (B @ h) / B.sum(1, keepdim=True)
        f = torch.cat([parent.expand(len(A), -1), z1 + z2, (z1 - z2).abs(), z1 * z2, split_scalars(P, A, B)], 1)
        return self.scorer(f).squeeze(-1)
    def log_flow(self, P, masks):                     # learned log F(S) for a list of subcomplexes (used by detailed balance)
        out = []
        for m in masks:
            if m & (m - 1) == 0: out.append(torch.zeros(())); continue
            h, M = self.node_h(P, m); k = M.sum()
            out.append(self.flow(torch.cat([(M @ h) / k, (k / P.n)[None], torch.log(k)[None]]))[0] * (k - 1.0))
        return torch.stack(out)

class Flat(Encoder):
    """Capacity-matched flat graph network: the split is written into the node features, and one global
    pooling over all subunits feeds the scorer. No pooled representation of the subcomplex or of its parts."""
    def __init__(self, d=32, hidden=220, flow_head=False):
        super().__init__(4, d); self.scorer = nn.Sequential(nn.Linear(d + 5, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        self.flow = nn.Sequential(nn.Linear(d + 2, 64), nn.ReLU(), nn.Linear(64, 1)) if flow_head else None
    def log_flow(self, P, masks):                     # learned log F(S): the subcomplex is marked in the node features, one global pooling
        n = P.n; idx = torch.tensor(masks); M = P.bits[idx]; k = M.sum(1)
        base = torch.cat([P.tadj.sum(-1, keepdim=True) / max(1, n - 1), (P.tadj * P.tW).sum(-1, keepdim=True) / max(1, n - 1)], -1)
        x = torch.cat([base[None].expand(len(M), -1, -1), M[..., None], torch.zeros_like(M)[..., None]], -1)
        g = self.encode(x, P.tadj).mean(1)
        return self.flow(torch.cat([g, (k / n)[:, None], torch.log(k)[:, None]], 1)).squeeze(-1) * (k - 1.0)
    def forward(self, P, mask, a_idx, b_idx, chunk=2048):
        n = P.n; outs = []
        base = torch.cat([P.tadj.sum(-1, keepdim=True) / max(1, n - 1), (P.tadj * P.tW).sum(-1, keepdim=True) / max(1, n - 1)], -1)
        for i in range(0, len(a_idx), chunk):
            A = P.bits[a_idx[i:i + chunk]]; B = P.bits[b_idx[i:i + chunk]]
            x = torch.cat([base[None].expand(len(A), -1, -1), A[..., None], B[..., None]], -1)
            g = self.encode(x, P.tadj).mean(1)
            outs.append(self.scorer(torch.cat([g, split_scalars(P, A, B)], 1)).squeeze(-1))
        return torch.cat(outs)

def nparams(m): return sum(p.numel() for p in m.parameters())

@torch.no_grad()
def evaluate(model, P, reach=None, states=None):
    """Mean total variation per state against exact; optionally the divergence between tree distributions."""
    tv = []; size = []; kl = 0.0; res = {}
    for m in (states or P.choice):
        A, B, _, p = P.states[m]; q = torch.softmax(model(P, m, torch.from_numpy(A), torch.from_numpy(B)), 0).numpy()
        tv.append(0.5 * np.abs(q - p).sum()); size.append(bin(m).count("1"))
        if reach is not None: kl += reach.get(m, 0.0) * float(np.sum(p * np.log(np.maximum(p, 1e-300) / np.maximum(q, 1e-300))))
        if m == P.full:
            small = np.minimum(P.bits[A].sum(1).numpy(), P.bits[B].sum(1).numpy())
            res["tv_full_complex"] = float(tv[-1]); res["mass_on_single_chain_splits"] = float(q[small == 1].sum()); res["exact_mass_on_single_chain_splits"] = float(p[small == 1].sum())
    tv = np.array(tv); size = np.array(size); res["mean_tv"] = float(tv.mean()); res["states"] = int(len(tv))
    res["mean_tv_by_size"] = {int(s): float(tv[size == s].mean()) for s in sorted(set(size))}
    if reach is not None: res["kl_trees_nats"] = kl
    return res

def uniform_baseline(P, reach=None):
    class U(nn.Module):
        def forward(self, P, m, a, b): return torch.zeros(len(a))
    return evaluate(U(), P, reach)

def benchmark_graphs():
    """The 24 synthetic networks of the released frozen-checkpoint benchmark (same generator and seed)."""
    modular_graph, _ = released(); rng = random.Random(20261114); out = []
    for n in (6, 8, 9):
        for gi in range(8):
            adj, w, _ = modular_graph(n, rng, modular=(gi % 2 == 0)); out.append((n, Problem(adj, w)))
    return out

def eval_benchmark(model, graphs):
    res = {}
    for n in (6, 8, 9):
        res[n] = float(np.mean([evaluate(model, P)["mean_tv"] for k, P in graphs if k == n]))
    return res
