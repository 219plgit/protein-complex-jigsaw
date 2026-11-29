"""Backward policies of the GFlowNet that proposes joins, on the complete complex I (7ARD, 51 chains).

  python joinflow_pb7ard.py --pb orders|learned|parts --seed S [--steps 10800] [--stage-minutes 110]
Same network, batch, learning rates, exploration and number of training steps as the run of joinflow.py reported for 7ARD
(uniform over parts; 10,801 steps in 213 minutes), so that only the backward policy differs. A run stops after
--stage-minutes and resumes from results_pb7ard/<tag>.pt when started again; the result is written when --steps is reached.
No exact answer exists here: the measures are the importance-sampled log Z and the effective sample size."""
import os, sys, json, math, time, argparse
import numpy as np, torch, torch.nn as nn
_argv = sys.argv; sys.argv = ["x"]
import joinflow as J, joinflow_pb as P
sys.argv = _argv

def evaluate(net, A, W, N, pb_mode, batch=250):
    a = []
    with torch.no_grad():
        for _ in range(N // batch):
            lpf, lpb, lr, _ = P.rollout(net, A, W, batch, pb_mode=pb_mode); a.append((lr + lpb - lpf).double())
    a = torch.cat(a); n = len(a); w = torch.softmax(a, 0)
    return dict(samples=n, logZ_importance=float(torch.logsumexp(a, 0) - math.log(n)), ess=float(1 / (w ** 2).sum() / n), mean_log_ratio=float(a.mean()))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--pb", default="orders", choices=["parts", "orders", "learned"]); ap.add_argument("--seed", type=int, default=22)
    ap.add_argument("--steps", type=int, default=10800); ap.add_argument("--stage-minutes", type=float, default=110); ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--eps", type=float, default=0.05); ap.add_argument("--eval", type=int, default=4000); ap.add_argument("--logZ0", type=float, default=None)
    a = ap.parse_args(); torch.set_num_threads(1)
    names, A, W = J.load("7ARD"); tag = f"7ARD_pb_{a.pb}_s{a.seed}"; out = os.path.join(J.HERE, "results_pb7ard"); os.makedirs(out, exist_ok=True); ck = os.path.join(out, tag + ".pt")
    net = P.Net(); steps = 0; spent = 0.0; hist = []
    opt = torch.optim.Adam([dict(params=[p for k, p in net.named_parameters() if k != "logZ"], lr=1e-3), dict(params=[net.logZ], lr=0.05)])
    if os.path.exists(ck):
        s = torch.load(ck); net.load_state_dict(s["net"]); opt.load_state_dict(s["opt"]); steps = s["steps"]; spent = s["spent"]; hist = s["hist"]
        torch.manual_seed(a.seed * 1000003 + steps); np.random.seed((a.seed * 1000003 + steps) % 2**31); print(tag, "resumed at step", steps, flush=True)
    else:
        torch.manual_seed(a.seed); np.random.seed(a.seed); net = P.Net()
        opt = torch.optim.Adam([dict(params=[p for k, p in net.named_parameters() if k != "logZ"], lr=1e-3), dict(params=[net.logZ], lr=0.05)])
        z0 = a.logZ0 if a.logZ0 is not None else J.evaluate(None, A, W, 5000, policy="weight")["logZ_importance"]      # as in joinflow.py
        with torch.no_grad(): net.logZ.fill_(z0)
        print(tag, "start, logZ0", round(z0, 3), flush=True)
    t0 = time.time(); last = t0
    while steps < a.steps and time.time() - t0 < a.stage_minutes * 60:
        lpf, lpb, lr, _ = P.rollout(net, A, W, a.batch, eps=a.eps, pb_mode=a.pb); loss = ((net.logZ + lpf - lr - lpb) ** 2).mean()
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 10.0); opt.step(); steps += 1
        if steps % 50 == 0: hist.append((steps, float(loss), float(net.logZ)))
        if time.time() - last > 300:
            last = time.time(); torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), steps=steps, spent=spent + time.time() - t0, hist=hist), ck)
            print(tag, "step", steps, "loss", round(float(loss), 3), "logZ", round(float(net.logZ), 3), flush=True)
    spent += time.time() - t0; torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), steps=steps, spent=spent, hist=hist), ck)
    if steps >= a.steps:
        res = evaluate(net, A, W, a.eval, a.pb)
        json.dump(dict(problem="7ARD", backward=a.pb, seed=a.seed, steps=steps, batch=a.batch, train_minutes=spent / 60, learned_logZ=float(net.logZ), result=res, history=hist[-200:]), open(os.path.join(out, tag + ".json"), "w"), indent=1)
        print(tag, "DONE steps", steps, "minutes", round(spent / 60, 1), {k: round(v, 3) for k, v in res.items()}, flush=True)
    else: print(tag, "STAGE END at step", steps, "minutes", round(spent / 60, 1), flush=True)
