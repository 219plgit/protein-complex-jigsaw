"""A GFlowNet that builds assembly trees in the direction of assembly (joins), with a fixed backward policy.
State: the current partition of the chains into assembled parts. Forward step: join two parts that share an interface (at most one choice
per interface, whatever the size of the complex). Backward policy: undo the last join of one of the parts with more than one chain, chosen
uniformly. Trained by trajectory balance; no list of the splits of a subcomplex is ever made.
Reward of a tree: product over its joins of w(A,B) = exp(mean crossing score * log(1 + number of crossing interfaces)), as in the exact model.
With --join-weight time the weight of a join is exp(sum of the crossing scores / time of the join), where the time is the number of chains of
the new part minus one (pcjigsaw-analyse --join-weight time): early joins count more."""
import sys, os, csv, json, math, time, argparse
import numpy as np, torch, torch.nn as nn
HERE = os.path.dirname(os.path.abspath(__file__))
JOIN_WEIGHT = "interfaces"          # or "time"; set by --join-weight
def join_logw(size, c, sc_off):
    """log weight of joining each pair of parts: size B x k, c and sc_off B x k x k (interfaces and summed scores between parts)."""
    if JOIN_WEIGHT == "time": return sc_off / (size.unsqueeze(2) + size.unsqueeze(1) - 1)
    return sc_off / c.clamp(min=1) * torch.log1p(c)
def load(problem):
    """-> names, adjacency (n x n 0/1), standardised scores (n x n)"""
    if problem == "7ARC":
        f = next(p for p in (os.path.join(HERE, "7arc_contacts_annotated.csv"), os.path.join(HERE, "..", "incomplete", "7arc_contacts_annotated.csv")) if os.path.exists(p))
        rows = [dict(a=r["chain_a"], b=r["chain_b"], pa=r["protein_a"], pb=r["protein_b"], atom_pairs=int(r["atom_pairs"])) for r in csv.DictReader(open(f))]
    else:
        f = next(p for p in (os.path.join(HERE, "c1_contacts.json"), os.path.join(HERE, "..", "c1", "c1_contacts.json")) if os.path.exists(p))
        rows = [dict(a=e["a"], b=e["b"], pa=e["protein_a"], pb=e["protein_b"], atom_pairs=e["atom_pairs"]) for e in json.load(open(f))[problem]["interfaces"]]
    name = {}
    for r in rows: name[r["a"]] = r["pa"]; name[r["b"]] = r["pb"]
    chains = sorted(name); idx = {c: i for i, c in enumerate(chains)}; n = len(chains)
    vals = np.array([math.log1p(r["atom_pairs"]) for r in rows]); mean = vals.mean(); sd = max(vals.std(), 1.0)
    A = np.zeros((n, n), dtype=np.float32); W = np.zeros((n, n), dtype=np.float32)
    for r in rows:
        i, j = idx[r["a"]], idx[r["b"]]; A[i, j] = A[j, i] = 1; W[i, j] = W[j, i] = float(np.clip((math.log1p(r["atom_pairs"]) - mean) / sd, -1.5, 1.5))
    return [name[c] for c in chains], A, W
class Net(nn.Module):
    """Graph network on the graph of parts: nodes are the assembled parts, edges the pairs of parts that share interfaces. One score per edge."""
    def __init__(self, d=48, layers=3):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(4, d), nn.SiLU(), nn.Linear(d, d))
        self.msg = nn.ModuleList([nn.Sequential(nn.Linear(d + 3, d), nn.SiLU(), nn.Linear(d, d)) for _ in range(layers)])
        self.upd = nn.ModuleList([nn.Sequential(nn.Linear(2 * d, d), nn.SiLU(), nn.Linear(d, d)) for _ in range(layers)])
        self.edge = nn.Sequential(nn.Linear(2 * d + 3 + d + 1, 2 * d), nn.SiLU(), nn.Linear(2 * d, d), nn.SiLU(), nn.Linear(d, 1))
        self.logZ = nn.Parameter(torch.zeros(1))
    def forward(self, size, cnt, sc, n):
        """size: B x k (chains in each of the k current parts); cnt, sc: B x k x k interfaces and summed scores between parts (diagonal = within).
        Only pairs of parts that share an interface are processed. Returns B x k x k logits (-1e30 where no join is possible), log w, mask."""
        B, k = size.shape; eye = torch.eye(k).unsqueeze(0)
        internal = torch.diagonal(cnt, dim1=1, dim2=2) / 2; internal_s = torch.diagonal(sc, dim1=1, dim2=2) / 2
        c = cnt * (1 - eye); mask = (c > 0).float(); mean = sc * (1 - eye) / c.clamp(min=1); logw = join_logw(size, c, sc * (1 - eye))
        b, i, j = mask.nonzero(as_tuple=True); ef = torch.stack([torch.log1p(c)[b, i, j], mean[b, i, j], logw[b, i, j]], -1)
        x = torch.stack([torch.log1p(size), size / n, torch.log1p(internal), internal_s / n], -1)
        h = self.inp(x); deg = mask.sum(2).clamp(min=1).unsqueeze(-1)
        for msg, upd in zip(self.msg, self.upd):
            m = torch.zeros_like(h).index_put((b, i), msg(torch.cat([h[b, j], ef], -1)), accumulate=True) / deg
            h = h + upd(torch.cat([h, m], -1))
        g = h.mean(1); frac = torch.full((B, 1), k / n)
        u = i < j; b, i, j, ef = b[u], i[u], j[u], ef[u]; hi = h[b, i]; hj = h[b, j]
        l = self.edge(torch.cat([hi + hj, (hi - hj).abs(), ef, g[b], frac[b]], -1)).squeeze(-1)
        logit = torch.full((B, k, k), -1e30).index_put((b, i, j), 2 * l + logw[b, i, j])
        return logit, logw, mask
def rollout(net, A, W, B, eps=0.0, policy="net", record=False):
    """Samples B trees by joins. Returns log P_F, log P_B, log R per tree; with record=True also the parts formed (bit masks)."""
    n = A.shape[0]; At = torch.tensor(A); AW = torch.tensor(A * W)
    M = torch.eye(n).unsqueeze(0).repeat(B, 1, 1)                                  # chain x part membership; one column per current part
    lpf = torch.zeros(B); lpb = torch.zeros(B); lr = torch.zeros(B); formed = [[] for _ in range(B)] if record else None
    bits = torch.tensor([float(2 ** i) for i in range(n)], dtype=torch.float64); r = torch.arange(B)
    for step in range(n - 1):
        k = n - step; size = M.sum(1); cnt = M.transpose(1, 2) @ At @ M; sc = M.transpose(1, 2) @ AW @ M; tri = torch.triu(torch.ones(k, k), 1).unsqueeze(0)
        if policy == "net": logit, logw, mask = net(size, cnt, sc, n); valid = mask * tri; flat = logit.reshape(B, -1)
        else:
            eye = torch.eye(k).unsqueeze(0); c = cnt * (1 - eye); mask = (c > 0).float(); logw = join_logw(size, c, sc * (1 - eye))
            logit = logw if policy == "weight" else torch.zeros_like(logw); valid = mask * tri; flat = logit.masked_fill(valid == 0, -1e30).reshape(B, -1)
        logp = torch.log_softmax(flat, 1)
        with torch.no_grad():
            p = logp.exp()
            if eps > 0: u = valid.reshape(B, -1); p = (1 - eps) * p + eps * u / u.sum(1, keepdim=True)
            a = torch.multinomial(p, 1).squeeze(1)
        lpf = lpf + logp.gather(1, a[:, None]).squeeze(1); lr = lr + logw.reshape(B, -1).gather(1, a[:, None]).squeeze(1)
        i = a // k; j = a % k                                                      # i < j
        M = M.clone(); M[r, :, i] = M[r, :, i] + M[r, :, j]
        if record:
            mk = (M[r, :, i].double() * bits).sum(1)
            for q in range(B): formed[q].append(int(mk[q].item()))
        keep = torch.arange(k - 1).unsqueeze(0).expand(B, -1); keep = keep + (keep >= j[:, None]).long()      # drop column j
        M = M.gather(2, keep.unsqueeze(1).expand(-1, n, -1))
        lpb = lpb - torch.log(((M.sum(1) > 1).float().sum(1)))                   # uniform over the parts with more than one chain
    return lpf, lpb, lr, formed
def evaluate(net, A, W, N=20000, policy="net", exact_logZ=None, reach=None, batch=500):
    a = []; freq = {}; wfreq = {}
    with torch.no_grad():
        for _ in range(N // batch):
            lpf, lpb, lr, formed = rollout(net, A, W, batch, policy=policy, record=True); la = (lr + lpb - lpf).double(); a.append(la)
            for b in range(batch):
                for m in formed[b][:-1]: freq[m] = freq.get(m, 0) + 1
            a_last = la
            for b in range(batch):
                for m in formed[b][:-1]: wfreq.setdefault(m, []).append(float(la[b]))
    a = torch.cat(a); n = len(a); logZ_is = float(torch.logsumexp(a, 0) - math.log(n)); w = torch.softmax(a, 0); ess = float(1 / (w ** 2).sum() / n)
    out = dict(samples=n, logZ_importance=logZ_is, ess=ess, mean_log_ratio=float(a.mean()))
    if exact_logZ is not None: out.update(exact_logZ=exact_logZ, logZ_error=logZ_is - exact_logZ, kl_trajectories=float(exact_logZ - a.mean()))
    if reach is not None:
        mx = float(a.max()); tot = float(torch.exp(a - mx).sum())
        keys = [m for m in reach if bin(m).count("1") >= 2]; ex = np.array([reach[m] for m in keys]); fr = np.array([freq.get(m, 0) / n for m in keys])
        wf = np.array([sum(math.exp(x - mx) for x in wfreq.get(m, [])) / tot for m in keys]); pair = np.array([bin(m).count("1") == 2 for m in keys])
        top = lambda v: set(np.argsort(-v)[:20])
        out.update(pair_corr=float(np.corrcoef(ex[pair], fr[pair])[0, 1]), pair_max_err=float(np.abs(ex[pair] - fr[pair]).max()), pair_corr_weighted=float(np.corrcoef(ex[pair], wf[pair])[0, 1]),
                   top20_overlap=len(top(ex) & top(fr)), support_total_variation=float(0.5 * np.abs(ex - fr).sum() / ex.sum()), unseen_mass=float(sum(v for m, v in freq.items() if m not in reach) / max(1, sum(freq.values()))))
        out["supports"] = {int(m): [float(reach[m]), freq.get(m, 0) / n] for m in keys if reach[m] > 0.004 or freq.get(m, 0) / n > 0.004}
    return out
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--problem", default="7ARC"); ap.add_argument("--minutes", type=float, default=30); ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--seed", type=int, default=22); ap.add_argument("--tag", default=""); ap.add_argument("--eps", type=float, default=0.05); ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--eval", type=int, default=20000); ap.add_argument("--logZ0", type=float, default=None); ap.add_argument("--equal", action="store_true", help="all interface scores zero: every tree has weight 1 (counting)")
    ap.add_argument("--join-weight", default="interfaces", choices=("interfaces", "time")); ap.add_argument("--start", default=None, help="checkpoint of another run to start the network from")
    a = ap.parse_args(); JOIN_WEIGHT = a.join_weight; torch.manual_seed(a.seed); np.random.seed(a.seed); torch.set_num_threads(1)
    names, A, W = load(a.problem); n = len(names)
    if a.equal: W = W * 0
    tag = f"{a.problem}_s{a.seed}{a.tag}"; os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    exact = reach = None
    if a.problem == "7ARC":
        exact = 30.9458; rf = next((p for p in (os.path.join(HERE, "ref_reach.json"), os.path.join(HERE, "..", "incomplete", "ref_reach.json")) if os.path.exists(p)), None)
        if rf: reach = {int(k): v for k, v in json.load(open(rf)).items()}
        if a.join_weight == "time": exact = 30.9491; reach = None      # exact log Z of pcjigsaw-analyse --join-weight time; the reference supports are those of the other weight
    net = Net(); ck = os.path.join(HERE, "results", tag + ".pt"); steps = 0; spent = 0.0; hist = []
    base = {p: evaluate(None, A, W, 5000, policy=p, exact_logZ=exact, reach=reach) for p in ("uniform", "weight")}
    for p, r in base.items(): print(tag, "baseline", p, {k: round(v, 3) for k, v in r.items() if k != "supports"}, flush=True)
    with torch.no_grad(): net.logZ.fill_(a.logZ0 if a.logZ0 is not None else base["weight"]["logZ_importance"])
    opt = torch.optim.Adam([dict(params=[p for k, p in net.named_parameters() if k != "logZ"], lr=a.lr), dict(params=[net.logZ], lr=0.05)])
    if a.start and not os.path.exists(ck): net.load_state_dict(torch.load(a.start)["net"]); print(tag, "network started from", os.path.basename(a.start), flush=True)
    with torch.no_grad():
        if a.start and not os.path.exists(ck): net.logZ.fill_(a.logZ0 if a.logZ0 is not None else base["weight"]["logZ_importance"])
    if os.path.exists(ck):
        s = torch.load(ck); net.load_state_dict(s["net"]); opt.load_state_dict(s["opt"]); steps = s["steps"]; spent = s["spent"]; hist = s["hist"]; print(tag, "resumed at step", steps, flush=True)
    t0 = time.time(); last = t0
    while spent + time.time() - t0 < a.minutes * 60:
        lpf, lpb, lr, _ = rollout(net, A, W, a.batch, eps=a.eps); loss = ((net.logZ + lpf - lr - lpb) ** 2).mean()
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 10.0); opt.step(); steps += 1
        if steps % 50 == 0: hist.append((steps, float(loss), float(net.logZ)))
        if time.time() - last > 300:
            last = time.time(); torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), steps=steps, spent=spent + time.time() - t0, hist=hist), ck)
            print(tag, "step", steps, "loss", round(float(loss), 3), "logZ", round(float(net.logZ), 3), flush=True)
    spent += time.time() - t0; torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), steps=steps, spent=spent, hist=hist), ck)
    res = evaluate(net, A, W, a.eval, exact_logZ=exact, reach=reach)
    out = dict(problem=a.problem, join_weight=a.join_weight, started_from=os.path.basename(a.start) if a.start else None, chains=n, interfaces=int(A.sum() / 2), seed=a.seed, steps=steps, batch=a.batch, train_minutes=spent / 60, learned_logZ=float(net.logZ), parameters=sum(p.numel() for p in net.parameters()),
               baselines=base, result=res, history=hist[-200:], names=names)
    json.dump(out, open(os.path.join(HERE, "results", tag + ".json"), "w"), indent=1)
    print(tag, "DONE steps", steps, "learned logZ", round(float(net.logZ), 3), {k: round(v, 3) for k, v in res.items() if k != "supports"}, flush=True)
