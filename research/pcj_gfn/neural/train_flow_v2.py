"""The hierarchical policy trained as a generative flow network on 7ARC, from the reward alone (no exact teacher).
Objectives: trajectory balance (one learned log Z), or detailed balance on the subcomplex decomposition with a
learned state flow log F(S). The exact calculation is used only afterwards, to evaluate."""
import argparse, json, random, time, math
import numpy as np, torch
from torch import nn
from common_v2 import *
ap = argparse.ArgumentParser(); ap.add_argument("--objective", required=True); ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--arch", default="hier"); ap.add_argument("--steps", type=int, default=2000); ap.add_argument("--batch", type=int, default=8); ap.add_argument("--smoke", action="store_true")
a = ap.parse_args(); random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); t0 = time.time()
P = arc_problem(); steps = 10 if a.smoke else a.steps
model = (Hierarchical if a.arch == "hier" else Flat)(flow_head=(a.objective == "db")); logZ = nn.Parameter(torch.zeros(()))
opt = torch.optim.Adam([{"params": model.parameters(), "lr": 1e-3}, {"params": [logZ], "lr": 0.1}])
def rollout(eps):
    """One tree, top-down. Returns the visited decisions: (state, part A, part B, log P_F of the choice, log score of the join)."""
    todo = [P.full]; dec = []
    while todo:
        m = todo.pop()
        if m & (m - 1) == 0: continue
        A, B, pot, _ = P.states[m]; lp = torch.log_softmax(model(P, m, torch.from_numpy(A), torch.from_numpy(B)), 0)
        with torch.no_grad():
            pr = (1 - eps) * lp.exp() + eps / len(A)
            i = int(torch.multinomial(pr, 1))
        dec.append((m, int(A[i]), int(B[i]), lp[i], float(pot[i]))); todo += [int(A[i]), int(B[i])]
    return dec
hist = []; start = 0; import os
ck = f"results/flow_{a.arch}_{a.objective}_{a.seed}.ckpt"
if os.path.exists(ck) and not a.smoke:                # resume an interrupted run (the random stream restarts at the checkpoint)
    c = torch.load(ck); model.load_state_dict(c["model"]); opt.load_state_dict(c["opt"]); start = c["step"]; hist = c["hist"]; t0 -= c["elapsed"]
    with torch.no_grad(): logZ.copy_(c["logZ"])
    print("resumed at step", start, flush=True)
for step in range(start, steps):
    if step % 100 == 0 and step > start and not a.smoke: torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), logZ=logZ.detach().clone(), step=step, hist=hist, elapsed=time.time() - t0), ck)
    eps = max(0.0, 0.1 * (1 - step / (0.7 * steps))); opt.zero_grad(); losses = []
    for _ in range(a.batch):
        dec = rollout(eps)
        if a.objective == "tb":
            losses.append((logZ + torch.stack([d[3] for d in dec]).sum() - sum(d[4] for d in dec)) ** 2)
        else:
            fs = model.log_flow(P, [d[0] for d in dec]); fa = model.log_flow(P, [d[1] for d in dec]); fb = model.log_flow(P, [d[2] for d in dec])
            lp = torch.stack([d[3] for d in dec]); pot = torch.tensor([d[4] for d in dec])
            losses.append(((fs + lp - fa - fb - pot) ** 2).mean())
    loss = torch.stack(losses).mean(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 2.0); opt.step()
    if step % 100 == 0 or step == steps - 1:
        with torch.no_grad(): z = float(logZ) if a.objective == "tb" else float(model.log_flow(P, [P.full])[0])
        hist.append((step, float(loss), z)); print(a.objective, a.seed, "step", step, "loss", round(float(loss), 3), "logZ", round(z, 2), "s", round(time.time() - t0), flush=True)
train_s = time.time() - t0; model.eval()
with torch.no_grad(): z = float(logZ) if a.objective == "tb" else float(model.log_flow(P, [P.full])[0])
r = evaluate(model, P, P.reach, states=(P.choice[:200] if a.smoke else None))
# importance weights of sampled trees: needs no exact answer
with torch.no_grad():
    lw = []
    for _ in range(50 if a.smoke else 2000):
        dec = rollout(0.0); lw.append(sum(d[4] for d in dec) - float(torch.stack([d[3] for d in dec]).sum()))
lw = np.array(lw); mx = lw.max(); w = np.exp(lw - mx)
out = dict(arch=a.arch, objective=a.objective, seed=a.seed, steps=steps, batch=a.batch, parameters=nparams(model), train_seconds=round(train_s, 1), exact_logZ=P.logZ[P.full], learned_logZ=z, logZ_error=z - P.logZ[P.full],
           arc=r, importance=dict(samples=len(lw), ESS=float(w.sum() ** 2 / (w ** 2).sum()), logZ_estimate=float(mx + math.log(w.mean()))), history=hist, seconds=round(time.time() - t0, 1))
tag = f"flow_{a.arch}_{a.objective}_{a.seed}" + ("_smoke" if a.smoke else "")
json.dump(out, open(f"results/{tag}.json", "w"), indent=1); torch.save(model.state_dict(), f"results/{tag}.pt")
print(tag, "logZ err", round(out["logZ_error"], 2), "| mean TV", round(r["mean_tv"], 3), "full", round(r.get("tv_full_complex", -1), 3), "KL", round(r["kl_trees_nats"], 2), "single-chain", round(r.get("mass_on_single_chain_splits", -1), 3), "ESS", round(out["importance"]["ESS"], 1), "| s", out["seconds"], flush=True)
