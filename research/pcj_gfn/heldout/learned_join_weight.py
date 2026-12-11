"""A join weight learned from complexes of known assembly order, with and without a Weisfeiler-Lehman description of the context.

The descriptors of an interface (size and five taken beyond size, as in importance_weighted_test.py) are combined into its score,
score = exp(sum_k theta_k z_k), which enters the join weight "time" of the package as any score does.  Three ways to set theta:
  fixed       the importances of importance_weighted_test.py (no training);
  learned     one theta per descriptor, the same for every interface (6 numbers);
  context     theta_k + a correction that depends on the surroundings of the interface, computed by a small network from a fixed
              Weisfeiler-Lehman description: each subunit starts from its number of interfaces and the summed descriptors of its
              interfaces, and twice takes up what its neighbours carry; an interface is described by the sum and the absolute
              difference of the descriptions of its two subunits.  The correction starts at zero, so training starts from "learned".
Training maximises the support of the reported subcomplexes of the training complexes (mean log support per complex).  The support
is exact: the recursion of the package is written here for automatic differentiation (checked against the package on every complex),
and the support of a subcomplex is the derivative of log Z with respect to a bonus on that subcomplex.
Tests: trained on the 21 complexes of Peterson et al. and read on the 4 of Marsh et al., and the reverse; and, with --loo, each of the
25 complexes read with weights learned from the other 24.  Read-outs on the complexes left out: mean log support and mean support of
the reported subcomplexes, and reported subcomplexes recovered by the most probable tree of PCJ with the join weight "time".

With --main only the main classes of descriptors are used (size, apolar fraction, least compact chain), which leaves three weights and
a smaller description of the context; the results go to learned_join_weight_main.json and .txt.

  python3 learned_join_weight.py [--loo] [--main] [--steps 150]   ->  learned_join_weight.json, learned_join_weight.txt"""
import os, sys, json, math, time, argparse
import torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import importance_weighted_test as W, composition_test as CT, benchmark_test as B
torch.set_default_dtype(torch.float64); torch.manual_seed(0)
MAIN = "--main" in sys.argv                    # only the main classes of descriptors: size, composition (apolar fraction), shape of the chains (least compact chain)
if MAIN: W.DESC = ("apolar fraction", "least compact chain")
KEYS = ("size",) + W.DESC; TAG = "_main" if MAIN else ""; IND = set(json.load(open(os.path.join(HERE, "independent_networks.json")))); P = list(W.cases)

class Complex:
    def __init__(self, p):
        c = W.cases[p]; self.p = p; self.c = c; ch = c["ch"]; n = self.n = len(ch); ix = {x: i for i, x in enumerate(ch)}; self.E = [(ix[x["a"]], ix[x["b"]]) for x in c["I"]]; ne = len(self.E)
        adj = [0] * n
        for a, b in self.E: adj[a] |= 1 << b; adj[b] |= 1 << a
        def conn(m):
            seen = m & -m; fr = seen
            while fr:
                v = fr & -fr; fr ^= v; nb = adj[v.bit_length() - 1] & m & ~seen; seen |= nb; fr |= nb
            return seen == m
        ok = [False] * (1 << n)
        for m in range(1, 1 << n): ok[m] = conn(m)
        order = sorted((m for m in range(1, 1 << n) if ok[m]), key=lambda m: (bin(m).count("1"), m)); self.pos = {m: i for i, m in enumerate(order)}; self.order = order
        emask = [(1 << a) | (1 << b) for a, b in self.E]; self.levels = []                   # per size k >= 2: target positions, A, B, crossing (split, edge)
        for k in range(2, n + 1):
            tgt, A_, B_, cs, ce = [], [], [], [], []; S_k = [m for m in order if bin(m).count("1") == k]; first = len([m for m in order if bin(m).count("1") < k])
            for m in S_k:
                low = m & -m; rest = m ^ low; sub = rest
                while True:
                    a = sub | low; b = m ^ a
                    if b and ok[a] and ok[b]:
                        cr = [e for e, (u, v) in enumerate(self.E) if ((a >> u) & 1 and (b >> v) & 1) or ((a >> v) & 1 and (b >> u) & 1)]
                        if cr:
                            i = len(tgt); tgt.append(self.pos[m] - first); A_.append(self.pos[a]); B_.append(self.pos[b]); cs += [i] * len(cr); ce += cr
                    if sub == 0: break
                    sub = (sub - 1) & rest
            self.levels.append(dict(k=k, n=len(S_k), tgt=torch.tensor(tgt), A=torch.tensor(A_), B=torch.tensor(B_), X=torch.sparse_coo_tensor(torch.tensor([cs, ce]), torch.ones(len(cs)), (len(tgt), ne)).coalesce()))
        self.sets = [self.pos[sum(1 << ix[x] for x in s)] for s in c["sets"]]; self.full = self.pos[(1 << n) - 1]
        deg = torch.zeros(n); self.inc = torch.zeros(n, ne); self.Aadj = torch.zeros(n, n)
        for e, (a, b) in enumerate(self.E): deg[a] += 1; deg[b] += 1; self.inc[a, e] = self.inc[b, e] = 1; self.Aadj[a, b] = self.Aadj[b, a] = 1
        self.deg = deg; self.ea = torch.tensor([a for a, _ in self.E]); self.eb = torch.tensor([b for _, b in self.E])
    def features(self, line):                    # z of the descriptors within the complex, as W.scored
        I = self.c["I"]; cols = []
        for k in KEYS:
            v = torch.tensor([math.log(x["s"]) if k == "size" else x[k] - (line[k][0] + line[k][1] * math.log(x["s"])) for x in I]); sd = v.std(unbiased=False); cols.append((v - v.mean()) / sd if sd > 1e-12 else v * 0)
        Z = torch.stack(cols, 1); h = torch.cat([self.deg[:, None] / 4.0, self.inc @ Z / 4.0], 1); d = self.deg.clamp(min=1.0)[:, None]; hs = [h]
        for _ in range(2): h = torch.cat([0.5 * (h + self.Aadj @ h / d), self.Aadj @ h / d], 1); hs.append(h)
        H = torch.cat(hs, 1); self.Z = Z; self.ctx = torch.cat([H[self.ea] + H[self.eb], (H[self.ea] - H[self.eb]).abs()], 1); return self
    def u(self, logscore):                       # the standardisation of the package: log(1 + score), z with sd at least 1, limited to +-1.5
        v = torch.log1p(torch.exp(logscore)); return ((v - v.mean()) / v.std(unbiased=False).clamp(min=1.0)).clamp(-1.5, 1.5)
    def logZ(self, u, bonus=None):
        n1 = self.n; lz = torch.zeros(n1); off = n1
        for L in self.levels:
            val = torch.sparse.mm(L["X"], u[:, None]).squeeze(1) / (L["k"] - 1) + lz[L["A"]] + lz[L["B"]]; mx = torch.full((L["n"],), -1e30).scatter_reduce(0, L["tgt"], val.detach(), "amax")
            new = torch.log(torch.zeros(L["n"]).scatter_add(0, L["tgt"], torch.exp(val - mx[L["tgt"]]))) + mx
            if bonus is not None: new = new + bonus[off:off + L["n"]]
            lz = torch.cat([lz, new]); off += L["n"]
        return lz
    def supports(self, u, graph=False):
        b = torch.zeros(len(self.order), requires_grad=True); lz = self.logZ(u, b); g = torch.autograd.grad(lz[self.full], b, create_graph=graph)[0]; return g[self.sets], lz[self.full]

class Weight(torch.nn.Module):
    def __init__(self, init, context, dim):
        super().__init__(); self.theta = torch.nn.Parameter(torch.tensor(init)); self.context = context
        if context:
            self.net = torch.nn.Sequential(torch.nn.Linear(dim, 8), torch.nn.Tanh(), torch.nn.Linear(8, len(init))); torch.nn.init.zeros_(self.net[2].weight); torch.nn.init.zeros_(self.net[2].bias)
    def forward(self, C):
        th = self.theta[None, :] + (self.net(C.ctx) if self.context else 0.0); return (th * C.Z).sum(1)

def read(model, C):
    with torch.enable_grad(): s, _ = C.supports(C.u(model(C)))
    s = s.detach().clamp(min=1e-300); logscore = model(C).detach(); c = C.c; E = [(x["a"], x["b"], float(math.exp(v))) for x, v in zip(c["I"], logscore)]; ts = CT.trees("PCJ with time", c["ch"], E)
    return float(torch.log(s).mean()), float(s.mean()), sum(c["score"](t) for t in ts) / len(ts)
def fit(train, kind, steps, line, imp):
    Cs = [CX[p].features(line) for p in train]; init = [imp[k] for k in KEYS]; model = Weight(init, kind == "context", Cs[0].ctx.shape[1])
    if kind == "fixed": return model
    opt = torch.optim.Adam([dict(params=[model.theta], weight_decay=0.0)] + ([dict(params=model.net.parameters(), weight_decay=1e-2)] if kind == "context" else []), lr=0.03)
    for _ in range(steps):
        opt.zero_grad(); loss = 0.0
        for C in Cs: s, _ = C.supports(C.u(model(C)), graph=True); loss = loss - torch.log(s.clamp(min=1e-12)).mean() / len(Cs)
        loss.backward(); opt.step()
    return model
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--loo", action="store_true"); ap.add_argument("--steps", type=int, default=150); ap.add_argument("--check", action="store_true"); ap.add_argument("--main", action="store_true"); a = ap.parse_args()
    L = []; out = lambda s: (L.append(s), print(s, flush=True))[0]; t0 = time.time(); CX = {p: Complex(p) for p in P}; out(f"25 complexes prepared in {time.time() - t0:.0f} s; largest: {max(len(C.order) for C in CX.values())} connected subcomplexes")
    line, imp = W.learn(P); worst = 0.0                                       # check of the recursion against the package, with buried surface as the score
    from pcjigsaw.analyse import Model, _Engine
    for p in P:
        C = CX[p].features(line); c = C.c; s = torch.tensor([x["s"] for x in c["I"]]); lz = float(C.logZ(C.u(torch.log(s)))[C.full])
        m = Model(c["ch"], [(x["a"], x["b"]) for x in c["I"]], scores={frozenset((x["a"], x["b"])): x["s"] for x in c["I"]}, join_weight="time"); md = _Engine(m).modular(); worst = max(worst, abs(lz - math.log(md["Z"][(1 << C.n) - 1])))
    out(f"log Z of the recursion written here against the package, 25 complexes: largest difference {worst:.2e}"); res = {"check": worst, "folds": {}}
    if a.check: sys.exit()
    folds = [("trained on the 21, read on the 4", [p for p in P if p not in IND], [p for p in P if p in IND]), ("trained on the 4, read on the 21", [p for p in P if p in IND], [p for p in P if p not in IND])]
    if a.loo: folds += [("left out: " + p, [q for q in P if q != p], [p]) for p in P]
    out(f"\n{'':34s} {'weights':>9s} {'mean log support':>17s} {'mean support':>13s} {'recovered':>10s}   (uniform trees and buried surface alone for reference)")
    tot = {k: [0.0, 0.0, 0.0, 0] for k in ("uniform", "surface", "fixed", "learned", "context")}
    for name, train, test in folds:
        line, imp = W.learn(train); row = {}
        for kind in ("uniform", "surface", "fixed", "learned", "context"):
            if kind in ("uniform", "surface"): model = Weight([0.0] * len(KEYS) if kind == "uniform" else [1.0] + [0.0] * (len(KEYS) - 1), False, 1); [CX[p].features(line) for p in test]
            else: model = fit(train, kind, a.steps, line, imp)
            for p in test: CX[p].features(line)
            if kind == "surface":                                               # buried surface itself as the score
                class Surf:
                    def __call__(self, C): return torch.log(torch.tensor([x["s"] for x in C.c["I"]]))
                model = Surf()
            r = [read(model, CX[p]) for p in test]; row[kind] = dict(mean_log_support=sum(x[0] for x in r) / len(r), mean_support=sum(x[1] for x in r) / len(r), recovered=sum(x[2] for x in r), theta=[float(v) for v in model.theta] if hasattr(model, "theta") else None)
            if name.startswith("left out"):
                for i in range(3): tot[kind][i] += (row[kind]["mean_log_support"], row[kind]["mean_support"], row[kind]["recovered"])[i]
                tot[kind][3] += 1
            else: out(f"{name:34s} {kind:>9s} {row[kind]['mean_log_support']:17.2f} {row[kind]['mean_support']:13.3f} {row[kind]['recovered']:10.1f}" + ("   theta " + " ".join(f"{v:+.2f}" for v in row[kind]["theta"]) if kind in ("fixed", "learned") else ""))
        res["folds"][name] = row; print(f"   [{name}: {time.time() - t0:.0f} s]", flush=True); json.dump(res, open(os.path.join(HERE, "learned_join_weight" + TAG + ".json"), "w"), indent=1)
    if a.loo:
        out(f"\neach of the 25 complexes read with weights from the other 24 (sums over the complexes; 66 reported subcomplexes)")
        for kind, v in tot.items(): out(f"{'':34s} {kind:>9s} {v[0] / v[3]:17.2f} {v[1] / v[3]:13.3f} {v[2]:10.1f}")
        res["left out, totals"] = {k: dict(mean_log_support=v[0] / v[3], mean_support=v[1] / v[3], recovered=v[2]) for k, v in tot.items()}
    # the weights learned from all 25 complexes, read on larger complexes that play no part (as importance_weighted_test.py)
    import large_test as LT
    line, imp = W.learn(P); model = fit(P, "learned", a.steps, line, imp); th = {k: float(v) for k, v in zip(KEYS, model.theta)}; res["learned from all 25"] = th
    out("\nweights learned from all 25 complexes: " + ", ".join(f"{k} {v:+.2f}" for k, v in th.items()) + "\n   (fixed importances: " + ", ".join(f"{k} {imp[k]:+.2f}" for k in KEYS) + ")"); res["large"] = {}
    for pdb, d in W.lar.items():
        ch, rep, tests, sub = LT.setup(pdb, d); size = [(e["a"], e["b"], e["buried_surface"]) for e in d["interfaces"]]
        for sname, (sc, srep, stests) in sub.items():
            Es = [e for e in size if e[0] in sc and e[1] in sc]; test = next(iter(stests)); I = W.interfaces(pdb, Es); row = {}
            for label, E in (("buried surface", Es), ("fixed", W.scored(I, line, imp)), ("learned", W.scored(I, line, th))):
                ts = CT.trees("PCJ with time", sc, E); row[label] = (sum(LT.recovered(t, srep) for t in ts) / len(ts), sum(LT.order3(t, stests[test]) for t in ts[:200]) / len(ts[:200]))
            res["large"][f"{pdb}, {sname}"] = row; out(f"{pdb} {sname}: PCJ with time, reported subcomplexes recovered of {len(srep)} (share of triples in the known order): " + "; ".join(f"{k} {v[0]:.1f} ({v[1]:.2f})" for k, v in row.items()))
    json.dump(res, open(os.path.join(HERE, "learned_join_weight" + TAG + ".json"), "w"), indent=1); open(os.path.join(HERE, "learned_join_weight" + TAG + ".txt"), "w").write("\n".join(L) + "\n")
