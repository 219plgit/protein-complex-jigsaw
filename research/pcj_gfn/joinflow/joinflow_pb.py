"""Backward and forward policies of the GFlowNet that proposes joins, compared on 7ARC where the exact answer exists.

Backward policy (which part's last join is undone):
  parts    uniform over the parts with more than one chain (the policy of joinflow.py)
  orders   in proportion to the number of joins inside the part, (size - 1): every order of the joins of a tree is then
           equally likely (the maximum-entropy backward policy)
  learned  a second head of the network, trained with the forward policy
Forward policy: --no-prior removes the join weight log w(A,B) added to the network's score.
Measures that do not depend on the backward policy: importance-sampled log Z against the exact value, and the supports of
the intermediates against the exact supports."""
import os, sys, json, math, time, argparse
import numpy as np, torch, torch.nn as nn
_argv = sys.argv; sys.argv = ["joinflow"]
import joinflow as J
sys.argv = _argv
HERE = J.HERE


class Net(J.Net):
    def __init__(self, d=48, layers=3, prior=True):
        super().__init__(d, layers); self.prior = prior
        self.pb = nn.Sequential(nn.Linear(d + d + 1, d), nn.SiLU(), nn.Linear(d, 1))

    def forward(self, size, cnt, sc, n):
        B, k = size.shape; eye = torch.eye(k).unsqueeze(0)
        internal = torch.diagonal(cnt, dim1=1, dim2=2) / 2; internal_s = torch.diagonal(sc, dim1=1, dim2=2) / 2
        c = cnt * (1 - eye); mask = (c > 0).float(); mean = sc * (1 - eye) / c.clamp(min=1); logw = mean * torch.log1p(c)
        b, i, j = mask.nonzero(as_tuple=True); ef = torch.stack([torch.log1p(c)[b, i, j], mean[b, i, j], logw[b, i, j]], -1)
        x = torch.stack([torch.log1p(size), size / n, torch.log1p(internal), internal_s / n], -1)
        h = self.inp(x); deg = mask.sum(2).clamp(min=1).unsqueeze(-1)
        for msg, upd in zip(self.msg, self.upd):
            m = torch.zeros_like(h).index_put((b, i), msg(torch.cat([h[b, j], ef], -1)), accumulate=True) / deg
            h = h + upd(torch.cat([h, m], -1))
        g = h.mean(1); frac = torch.full((B, 1), k / n)
        pb = self.pb(torch.cat([h, g.unsqueeze(1).expand(-1, k, -1), frac.unsqueeze(1).expand(-1, k, -1)], -1)).squeeze(-1)   # B x k
        u = i < j; b, i, j, ef = b[u], i[u], j[u], ef[u]; hi = h[b, i]; hj = h[b, j]
        l = self.edge(torch.cat([hi + hj, (hi - hj).abs(), ef, g[b], frac[b]], -1)).squeeze(-1)
        logit = torch.full((B, k, k), -1e30).index_put((b, i, j), 2 * l + (logw[b, i, j] if self.prior else 0.0))
        return logit, logw, mask, pb


def rollout(net, A, W, B, eps=0.0, pb_mode="parts", record=False):
    n = A.shape[0]; At = torch.tensor(A); AW = torch.tensor(A * W)
    M = torch.eye(n).unsqueeze(0).repeat(B, 1, 1); lpf = torch.zeros(B); lpb = torch.zeros(B); lr = torch.zeros(B)
    formed = [[] for _ in range(B)] if record else None; bits = torch.tensor([float(2 ** i) for i in range(n)], dtype=torch.float64); r = torch.arange(B); prev = None
    for step in range(n - 1):
        k = n - step; size = M.sum(1); cnt = M.transpose(1, 2) @ At @ M; sc = M.transpose(1, 2) @ AW @ M; tri = torch.triu(torch.ones(k, k), 1).unsqueeze(0)
        logit, logw, mask, pb = net(size, cnt, sc, n); valid = mask * tri; flat = logit.reshape(B, -1)
        if prev is not None:                                   # backward probability of the join that led to this state
            if pb_mode == "parts": lpb = lpb - torch.log((size > 1).float().sum(1))
            elif pb_mode == "orders": lpb = lpb + torch.log((size[r, prev] - 1) / (size - 1).sum(1))
            else: lpb = lpb + torch.log_softmax(pb.masked_fill(size <= 1, -1e30), 1)[r, prev]
        logp = torch.log_softmax(flat, 1)
        with torch.no_grad():
            p = logp.exp()
            if eps > 0: u = valid.reshape(B, -1); p = (1 - eps) * p + eps * u / u.sum(1, keepdim=True)
            a = torch.multinomial(p, 1).squeeze(1)
        lpf = lpf + logp.gather(1, a[:, None]).squeeze(1); lr = lr + logw.reshape(B, -1).gather(1, a[:, None]).squeeze(1)
        i = a // k; j = a % k; M = M.clone(); M[r, :, i] = M[r, :, i] + M[r, :, j]
        if record:
            mk = (M[r, :, i].double() * bits).sum(1)
            for q in range(B): formed[q].append(int(mk[q].item()))
        keep = torch.arange(k - 1).unsqueeze(0).expand(B, -1); keep = keep + (keep >= j[:, None]).long(); M = M.gather(2, keep.unsqueeze(1).expand(-1, n, -1)); prev = i
    return lpf, lpb, lr, formed                                # the last join (into the complete complex) has backward probability 1


def evaluate(net, A, W, N, pb_mode, exact, reach, batch=500):
    a = []; freq = {}
    with torch.no_grad():
        for _ in range(N // batch):
            lpf, lpb, lr, formed = rollout(net, A, W, batch, pb_mode=pb_mode, record=True); a.append((lr + lpb - lpf).double())
            for f in formed:
                for m in f[:-1]: freq[m] = freq.get(m, 0) + 1
    a = torch.cat(a); n = len(a); z = float(torch.logsumexp(a, 0) - math.log(n)); w = torch.softmax(a, 0)
    keys = [m for m in reach if bin(m).count("1") >= 2]; ex = np.array([reach[m] for m in keys]); fr = np.array([freq.get(m, 0) / n for m in keys]); top = lambda v: set(np.argsort(-v)[:20])
    return dict(samples=n, logZ_importance=z, logZ_error=z - exact, ess=float(1 / (w ** 2).sum() / n), kl_trajectories=float(exact - a.mean()),
                support_max_error=float(np.abs(ex - fr).max()), support_mean_abs_error=float(np.abs(ex - fr).mean()), support_correlation=float(np.corrcoef(ex, fr)[0, 1]), top20_overlap=len(top(ex) & top(fr)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--pb", default="parts", choices=["parts", "orders", "learned"]); ap.add_argument("--no-prior", action="store_true")
    ap.add_argument("--minutes", type=float, default=20); ap.add_argument("--seed", type=int, default=22); ap.add_argument("--batch", type=int, default=64); ap.add_argument("--eps", type=float, default=0.05); ap.add_argument("--eval", type=int, default=20000)
    a = ap.parse_args(); torch.manual_seed(a.seed); np.random.seed(a.seed); torch.set_num_threads(1)
    names, A, W = J.load("7ARC"); exact = 30.9458
    rf = next(p for p in (os.path.join(HERE, "ref_reach.json"), os.path.join(HERE, "..", "incomplete", "ref_reach.json")) if os.path.exists(p)); reach = {int(k): v for k, v in json.load(open(rf)).items()}
    tag = f"pb_{a.pb}{'_noprior' if a.no_prior else ''}_s{a.seed}"; net = Net(prior=not a.no_prior)
    with torch.no_grad(): net.logZ.fill_(30.0)
    opt = torch.optim.Adam([dict(params=[p for k, p in net.named_parameters() if k != "logZ"], lr=1e-3), dict(params=[net.logZ], lr=0.05)]); steps = 0; t0 = time.time(); curve = []; nxt = 300
    while time.time() - t0 < a.minutes * 60:
        lpf, lpb, lr, _ = rollout(net, A, W, a.batch, eps=a.eps, pb_mode=a.pb); loss = ((net.logZ + lpf - lr - lpb) ** 2).mean()
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 10.0); opt.step(); steps += 1
        if time.time() - t0 > nxt:
            nxt += 300; e = evaluate(net, A, W, 4000, a.pb, exact, reach); e.update(minutes=round((time.time() - t0) / 60, 1), steps=steps); curve.append(e)
            print(tag, {k: round(v, 3) for k, v in e.items()}, flush=True)
    spent = time.time() - t0; res = evaluate(net, A, W, a.eval, a.pb, exact, reach)
    os.makedirs(os.path.join(HERE, "results_pb"), exist_ok=True)
    json.dump(dict(tag=tag, backward=a.pb, forward_prior=not a.no_prior, seed=a.seed, steps=steps, train_minutes=spent / 60, learned_logZ=float(net.logZ), result=res, curve=curve), open(os.path.join(HERE, "results_pb", tag + ".json"), "w"), indent=1)
    torch.save(net.state_dict(), os.path.join(HERE, "results_pb", tag + ".pt")); print(tag, "DONE", steps, {k: round(v, 3) for k, v in res.items()}, flush=True)
