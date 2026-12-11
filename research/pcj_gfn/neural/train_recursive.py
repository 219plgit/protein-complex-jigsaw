"""A network that mirrors the exact recursion Z(S) = sum over splits of w(A,B) Z(A) Z(B).
It learns ONE quantity, log F(S), from a graph encoder run on the subcomplex S alone (interfaces outside S are not seen).
The policy has no head of its own: a split of S into A and B is scored by log w(A,B) + log F(A) + log F(B).
  --mode flow     trained on 7ARC from the weights alone: at each visited state, (log F(S) - logsumexp over its splits)^2
  --mode distill  log F(S) regressed on exact log Z(S) on synthetic networks of 6-14 subunits, then applied to 7ARC
The exact calculation on 7ARC is used only afterwards, to evaluate."""
import argparse, json, random, time, math, os
import numpy as np, torch
from torch import nn
from common_v2 import *
ap = argparse.ArgumentParser(); ap.add_argument("--mode", required=True); ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--steps", type=int, default=600); ap.add_argument("--batch", type=int, default=4); ap.add_argument("--graphs", type=int, default=96)
ap.add_argument("--minutes", type=float, default=0); ap.add_argument("--beta", type=float, default=1.0, help="multiplies the 7ARC interface scores (stronger weights)"); ap.add_argument("--ablate", default="none", help="none | scalars (no graph encoder: four numbers describing S) | wl (no learned encoder: the four numbers and fixed Weisfeiler-Lehman features of S) | wl2 (a richer refinement: four rounds, three channels, sums as well as means) | size (log F depends on the size of S only)"); ap.add_argument("--smoke", action="store_true")
ap.add_argument("--exact-base", type=int, default=0, help="subcomplexes of this size or fewer take their exact log Z from the recursion itself, which is cheap there (the number of subsets of size k is polynomial); the network then learns only the sizes whose cost motivates a sampler. 0 keeps the published behaviour")
ap.add_argument("--join-weight", default="interfaces", help="interfaces (the weighting of the manuscript) | time (crossing scores divided by the time of the join)")
ap.add_argument("--scores", default=None, help="JSON file with a score for each interface of 7ARC, in place of the atom pairs (flow mode)")
ap.add_argument("--outdir", default="results"); ap.add_argument("--equal", action="store_true", help="no weights: every score is set to zero, so that every assembly tree has the same weight (flow mode)")
a = ap.parse_args(); random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); t0 = time.time()

def arc(beta):
    P = arc_problem(scores=a.scores, join_weight=a.join_weight)
    if beta != 1.0: P = Problem(P.adj, beta * P.W, a.join_weight); P.reach = P.exact_reach()
    if a.equal: P = Problem(P.adj, 0.0 * P.W, a.join_weight); P.reach = P.exact_reach()
    return P

class Recursive(Encoder):
    def __init__(self, d=32, hidden=128):
        super().__init__(3, d); self.heads = 4; self.flow = nn.Sequential(nn.Linear(2 * d + 4, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        if Recursive.ablate == "wl":                  # fixed Weisfeiler-Lehman features in place of the learned encoder (12,289 parameters are used)
            self.flow_wl = nn.Sequential(nn.Linear(4 + 3 * 30, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        if Recursive.ablate == "wl2":                 # a richer fixed refinement: four rounds, three channels, four pooled statistics
            n2 = 4 + 4 * 3 * 31                   # the features span orders of magnitude, so they are standardised before the head
            self.flow_wl2 = nn.Sequential(nn.LayerNorm(n2), nn.Linear(n2, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))
    ablate = "none"; exact_base = 0; exact_logZ = None
    @staticmethod
    def wl_features(A, AW, M, deg, strength, k, rounds=3):
        """Weisfeiler-Lehman refinement with fixed aggregation (nothing is learned here). Each subunit starts from its number of interfaces
        and their summed score inside the subcomplex; every round appends what its neighbours carry (their mean, and their score-weighted
        mean). The subcomplex is described by the mean, maximum and spread of each channel over its subunits: 3 x (2+4+8+16) = 90 numbers,
        which do not depend on the order or the names of the subunits."""
        h = torch.stack([deg / 4.0, strength / 4.0], -1) * M[..., None]; d = deg.clamp(min=1.0)[..., None]; out = []
        for r in range(rounds + 1):
            mean = h.sum(1) / k[:, None]; mx = (h + (M[..., None] - 1) * 1e4).max(1).values
            sd = ((((h - mean[:, None, :]) ** 2) * M[..., None]).sum(1) / k[:, None]).sqrt()
            out += [mean, mx, sd]
            if r < rounds: h = torch.cat([0.5 * (h + torch.bmm(A, h) / d), torch.bmm(AW, h) / d], -1) * M[..., None]
        return torch.cat(out, 1)
    @staticmethod
    def wl2_features(A, AW, M, deg, strength, k, rounds=4):
        """As wl_features, with three things added and nothing learned: a third starting channel, a signed logarithm of the summed score
        of a subunit inside the subcomplex, which keeps large and small interfaces apart where the linear scale saturates; a fourth round
        of refinement; and a signed logarithm of the sum of each channel over the subunits, beside their mean, maximum and spread, which
        keeps the size of the subcomplex in every channel. The scores can be negative (the weighting with time) and a plain sum makes the
        policy overflow, hence the signed logarithm in both places. 4 statistics x 3 x 31 channels, 372 numbers in all."""
        slog = lambda x: torch.sign(x) * torch.log1p(x.abs())
        h = torch.stack([deg / 4.0, strength / 4.0, slog(strength)], -1) * M[..., None]
        d = deg.clamp(min=1.0)[..., None]; out = []
        for r in range(rounds + 1):
            tot = (h * M[..., None]).sum(1); mean = tot / k[:, None]
            mx = (h + (M[..., None] - 1) * 1e4).max(1).values
            sd = ((((h - mean[:, None, :]) ** 2) * M[..., None]).sum(1) / k[:, None]).sqrt()
            out += [mean, mx, sd, slog(tot)]
            if r < rounds: h = torch.cat([0.5 * (h + torch.bmm(A, h) / d), torch.bmm(AW, h) / d], -1) * M[..., None]
        return torch.cat(out, 1)
    def log_flow(self, P, idx, chunk=4096):
        """log F for a tensor of subcomplex bitmasks; exactly 0 for a single subunit."""
        outs = []
        for i in range(0, len(idx), chunk):
            M = P.bits[idx[i:i + chunk]]; k = M.sum(1); pair = M[:, :, None] * M[:, None, :]; A = P.tadj[None] * pair
            deg = A.sum(-1); e = deg.sum(1) / 2; strength = (A * P.tW[None]).sum(-1)
            sc = torch.stack([torch.log(k), e / k, (e - k + 1) / k, (A * P.tW[None]).sum((1, 2)) / (2 * e.clamp(min=1))], 1)
            if self.ablate == "wl":                   # four numbers and fixed Weisfeiler-Lehman features; no learned encoder
                outs.append(self.flow_wl(torch.cat([sc, self.wl_features(A, A * P.tW[None], M, deg, strength, k)], 1)).squeeze(-1) * (k - 1.0)); continue
            if self.ablate == "wl2":                  # the richer refinement
                outs.append(self.flow_wl2(torch.cat([sc, self.wl2_features(A, A * P.tW[None], M, deg, strength, k)], 1)).squeeze(-1) * (k - 1.0)); continue
            if self.ablate != "none":                 # ablations: the graph encoder is not used
                if self.ablate == "size": sc = sc * torch.tensor([1.0, 0.0, 0.0, 0.0])
                outs.append(self.flow(torch.cat([torch.zeros(len(M), 2 * self.proj.out_features), sc], 1)).squeeze(-1) * (k - 1.0)); continue
            x = torch.stack([deg / 4.0, strength / 4.0, M], -1); h = self.proj(x)
            eye = torch.eye(P.n, dtype=torch.bool)[None]
            bias = torch.where((A > 0) | eye, 0.0, -5.0) + torch.where(M[:, None, :] > 0, 0.0, -1e4) * (~eye)   # nothing outside S is attended to
            bias = bias.repeat_interleave(self.heads, 0)
            for layer, norm in zip(self.layers, self.norms):
                out, _ = layer(h, h, h, attn_mask=bias, need_weights=False); h = norm(h + out)
            mean = (M[..., None] * h).sum(1) / k[:, None]; mx = (h + (M[..., None] - 1) * 1e4).max(1).values
            outs.append(self.flow(torch.cat([mean, mx, sc], 1)).squeeze(-1) * (k - 1.0))
        out = torch.cat(outs)
        if self.exact_base:                           # the base of the recursion is taken exactly where it is cheap to have it
            k = P.bits[idx].sum(1); small = k <= self.exact_base
            if bool(small.any()):
                fixed = torch.tensor([self.exact_logZ[int(m)] for m in idx[small].tolist()], dtype=out.dtype)
                out = torch.where(small, torch.zeros_like(out), out) + torch.zeros_like(out).masked_scatter(small, fixed)
        return out
    def forward(self, P, m, a_idx, b_idx):            # same interface as the other networks: scores of the splits of state m
        f = self.log_flow(P, torch.cat([a_idx, b_idx])); return torch.from_numpy(P.states[m][2]) + f[:len(a_idx)] + f[len(a_idx):]

class Table(nn.Module):
    """The same policy, with log F of every subcomplex computed once (one encoder pass per subcomplex)."""
    def __init__(self, model, P):
        super().__init__(); ms = torch.tensor(sorted(P.logZ)); self.t = torch.zeros(1 << P.n)
        with torch.no_grad(): self.t[ms] = model.log_flow(P, ms)
    def forward(self, P, m, a_idx, b_idx): return torch.from_numpy(P.states[m][2]) + self.t[a_idx] + self.t[b_idx]

Recursive.ablate = a.ablate; Recursive.exact_base = a.exact_base; model = Recursive(); abl = ("" if a.ablate == "none" else a.ablate + "_") + ("" if a.beta == 1.0 else f"beta{a.beta:g}_") + ("" if a.join_weight == "interfaces" else a.join_weight + "_") + ("" if not a.scores else os.path.splitext(os.path.basename(a.scores))[0] + "_") + ("equal_" if a.equal else ""); os.makedirs(a.outdir, exist_ok=True); opt = torch.optim.Adam(model.parameters(), lr=1e-3); hist = []; desc = {}
if a.mode == "flow":
    P = arc(a.beta); steps = 5 if a.smoke else a.steps; done = 0; start = 0; ck = f"{a.outdir}/recursive_flow_{abl}{a.seed}.ckpt"
    if a.exact_base: Recursive.exact_logZ = P.logZ; abl = f"base{a.exact_base}_" + abl; ck = f"{a.outdir}/recursive_flow_{abl}{a.seed}.ckpt"
    if os.path.exists(ck):                              # resume an interrupted run (the random stream restarts at the checkpoint)
        c = torch.load(ck); model.load_state_dict(c["model"]); opt.load_state_dict(c["opt"]); start = c["step"]; hist = c["hist"]; t0 -= c["elapsed"]; print("resumed at step", start, flush=True)
    for step in range(start, steps):
        if step % 50 == 0 and step > start: torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), step=step, hist=hist, elapsed=time.time() - t0), ck)
        eps = max(0.0, 0.1 * (1 - step / (0.7 * steps))); visited = set()
        with torch.no_grad():                         # sample trees top-down with the current policy
            for _ in range(a.batch):
                todo = [P.full]
                while todo:
                    m = todo.pop()
                    if m & (m - 1) == 0: continue
                    visited.add(m); A, B, pot, _ = P.states[m]; At = torch.from_numpy(A); Bt = torch.from_numpy(B)
                    pr = (1 - eps) * torch.softmax(model(P, m, At, Bt), 0) + eps / len(A); i = int(torch.multinomial(pr, 1)); todo += [int(A[i]), int(B[i])]
        vis = sorted(visited); need = set(vis)
        for m in vis: need.update(P.states[m][0].tolist()); need.update(P.states[m][1].tolist())
        need = torch.tensor(sorted(need)); f = model.log_flow(P, need); pos = {int(m): i for i, m in enumerate(need.tolist())}
        res = []
        for m in vis:
            A, B, pot, _ = P.states[m]; ia = torch.tensor([pos[x] for x in A.tolist()]); ib = torch.tensor([pos[x] for x in B.tolist()])
            res.append(f[pos[m]] - torch.logsumexp(torch.from_numpy(pot) + f[ia] + f[ib], 0))
        loss = (torch.stack(res) ** 2).mean(); opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 2.0); opt.step(); done = step + 1
        if step % 25 == 0 or step == steps - 1:
            z = float(f[pos[P.full]]); hist.append((step, float(loss), z, round(time.time() - t0)))
            print("recursive flow", a.seed, "step", step, "loss", round(float(loss), 4), "logZ", round(z, 2), "encodings", len(need), "s", round(time.time() - t0), flush=True)
        if a.minutes and time.time() - t0 > 60 * a.minutes: break
    desc = dict(steps=done, batch=a.batch, trajectories=done * a.batch)
else:
    modular_graph, _ = released(); rng = random.Random(a.seed); G = []
    for _ in range(4 if a.smoke else a.graphs):
        n = rng.randint(6, 9 if a.smoke else 14); adj, w, _ = modular_graph(n, rng, modular=rng.random() < 0.8); G.append(Problem(adj, w))
    by = []
    for Pg in G:
        d = {}
        for m in Pg.states: d.setdefault(bin(m).count("1"), []).append(m)
        by.append(d)
    steps = 20 if a.smoke else a.steps; build_s = time.time() - t0
    for step in range(steps):
        g = random.randrange(len(G)); Pg = G[g]; ms = [random.choice(by[g][random.choice(list(by[g]))]) for _ in range(64)]
        idx = torch.tensor(ms); k = Pg.bits[idx].sum(1); target = torch.tensor([Pg.logZ[m] for m in ms], dtype=torch.float32)
        loss = (((model.log_flow(Pg, idx) - target) / (k - 1)) ** 2).mean(); opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 2.0); opt.step()
        if step % 500 == 0: print("recursive distill", a.seed, "step", step, "loss", round(float(loss), 4), flush=True)
    desc = dict(train_networks=len(G), sizes=[6, 14], steps=steps, subcomplexes_per_step=64)
train_s = time.time() - t0; model.eval(); out = dict(arch="recursive", beta=a.beta, ablate=a.ablate, mode=a.mode, seed=a.seed, parameters=nparams(model), train_seconds=round(train_s, 1), **desc)
if a.ablate == "wl": out["parameters_used"] = nparams(model.flow_wl)
if a.ablate == "wl2": out["parameters_used"] = nparams(model.flow_wl2)
if a.mode == "distill": out["benchmark_tv"] = eval_benchmark(model, benchmark_graphs())
P = arc(a.beta); te = time.time(); T = Table(model, P); r = evaluate(T, P, P.reach, states=(P.choice[:200] if a.smoke else None)); out["arc"] = r; out["eval_seconds"] = round(time.time() - te, 1)
z = float(T.t[P.full]); out.update(exact_logZ=P.logZ[P.full], learned_logZ=z, logZ_error=z - P.logZ[P.full])
ks = np.array([bin(m).count("1") for m in P.states]); err = np.array([float(T.t[m]) - P.logZ[m] for m in P.states]); out["logF_abs_error_by_size"] = {int(s): float(np.abs(err[ks == s]).mean()) for s in sorted(set(ks))}
lw = []                                              # importance weights of sampled trees: needs no exact answer
with torch.no_grad():
    for _ in range(50 if a.smoke else 2000):
        todo = [P.full]; s = 0.0
        while todo:
            m = todo.pop()
            if m & (m - 1) == 0: continue
            A, B, pot, _ = P.states[m]; lp = torch.log_softmax(T(P, m, torch.from_numpy(A), torch.from_numpy(B)), 0); i = int(torch.multinomial(lp.exp(), 1))
            s += float(pot[i]) - float(lp[i]); todo += [int(A[i]), int(B[i])]
        lw.append(s)
lw = np.array(lw); mx = lw.max(); w = np.exp(lw - mx)
out["importance"] = dict(samples=len(lw), ESS=float(w.sum() ** 2 / (w ** 2).sum()), logZ_estimate=float(mx + math.log(w.mean()))); out["history"] = hist; out["seconds"] = round(time.time() - t0, 1)
tag = f"recursive_{a.mode}_{abl}{a.seed}" + ("_smoke" if a.smoke else "")
out["join_weight"] = a.join_weight; out["scores"] = "none (all trees equal)" if a.equal else (a.scores or "atom pairs"); out["uniform_tv"] = uniform_baseline(P, P.reach)["mean_tv"]
json.dump(out, open(f"{a.outdir}/{tag}.json", "w"), indent=1); torch.save(model.state_dict(), f"{a.outdir}/{tag}.pt")
print(tag, "params", out["parameters"], "logZ err", round(out["logZ_error"], 2), "| mean TV", round(r["mean_tv"], 3), "full", round(r.get("tv_full_complex", -1), 3), "KL", round(r["kl_trees_nats"], 2), "single-chain", round(r.get("mass_on_single_chain_splits", -1), 3),
      "ESS", round(out["importance"]["ESS"], 1), "bench", out.get("benchmark_tv"), "| eval s", out["eval_seconds"], "| s", out["seconds"], flush=True)
