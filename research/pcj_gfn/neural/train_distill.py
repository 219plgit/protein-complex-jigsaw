"""Distillation from the exact calculation: the hierarchical policy and a capacity-matched flat graph network,
trained identically, then tested on the released synthetic benchmark and on every state of the 7ARC network."""
import argparse, json, random, time
import numpy as np, torch
from torch import nn
import torch.nn.functional as F
from common import *
ap = argparse.ArgumentParser(); ap.add_argument("--arch", required=True); ap.add_argument("--protocol", required=True); ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--steps", type=int, default=3000); ap.add_argument("--graphs", type=int, default=96); ap.add_argument("--smoke", action="store_true")
a = ap.parse_args(); random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
modular_graph, _ = released(); rng = random.Random(a.seed); t0 = time.time()
def make(count, lo, hi):
    out = []
    for _ in range(count):
        n = rng.randint(lo, hi); adj, w, _ = modular_graph(n, rng, modular=rng.random() < 0.8); out.append(Problem(adj, w))
    return out
model = Hierarchical() if a.arch == "hier" else Flat(); opt = torch.optim.Adam(model.parameters(), lr=1e-3)
def loss_states(P, masks):
    ls = []
    for m in masks:
        A, B, _, p = P.states[m]; logits = model(P, m, torch.from_numpy(A), torch.from_numpy(B))
        ls.append(-(torch.from_numpy(p) * F.log_softmax(logits, 0)).sum())
    return torch.stack(ls).mean()
if a.protocol == "released":            # as in the released prototype: 16 networks of 6-8 subunits, 12 epochs, 3 states per network and step
    train = make(16, 6, 8); nstep = 0
    for epoch in range(12):
        random.shuffle(train)
        for P in train:
            masks = random.sample(list(P.states), min(3, len(P.states)))
            opt.zero_grad(); loss_states(P, masks).backward(); nn.utils.clip_grad_norm_(model.parameters(), 2.0); opt.step(); nstep += 1
    desc = dict(train_networks=16, sizes=[6, 8], steps=nstep, states_per_step=3)
else:                                    # larger: networks of 6-14 subunits, more steps, states drawn evenly across subcomplex sizes
    G = make(4 if a.smoke else a.graphs, 6, 9 if a.smoke else 14); steps = 20 if a.smoke else a.steps
    by = [{} for _ in G]
    for g, P in enumerate(G):
        for m in P.choice: by[g].setdefault(bin(m).count("1"), []).append(m)
    for step in range(steps):
        g = random.randrange(len(G)); P = G[g]; masks = [random.choice(by[g][random.choice(list(by[g]))]) for _ in range(6)]
        opt.zero_grad(); loss_states(P, masks).backward(); nn.utils.clip_grad_norm_(model.parameters(), 2.0); opt.step()
    desc = dict(train_networks=len(G), sizes=[6, 14], steps=steps, states_per_step=6)
train_s = time.time() - t0; model.eval()
out = dict(arch=a.arch, protocol=a.protocol, seed=a.seed, parameters=nparams(model), train_seconds=round(train_s, 1), **desc)
out["benchmark_tv"] = eval_benchmark(model, benchmark_graphs())
P = arc_problem(); r = evaluate(model, P, P.reach, states=(P.choice[:200] if a.smoke else None)); out["arc"] = r; out["seconds"] = round(time.time() - t0, 1)
tag = f"distill_{a.arch}_{a.protocol}_{a.seed}" + ("_smoke" if a.smoke else "")
json.dump(out, open(f"results/{tag}.json", "w"), indent=1); torch.save(model.state_dict(), f"results/{tag}.pt")
print(tag, "bench", {k: round(v, 3) for k, v in out["benchmark_tv"].items()}, "| 7ARC mean TV", round(r["mean_tv"], 3), "full", round(r.get("tv_full_complex", -1), 3), "KL", round(r["kl_trees_nats"], 2), "single-chain", round(r.get("mass_on_single_chain_splits", -1), 3), "| s", out["seconds"], flush=True)
