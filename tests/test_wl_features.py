"""PCJ-GFN with fixed Weisfeiler-Lehman features in place of the learned graph encoder (research/pcj_gfn/neural/train_recursive.py --ablate wl)."""
import os, sys, json
import pytest
torch = pytest.importorskip("torch")
import numpy as np
from torch import nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); NEURAL = os.path.join(ROOT, "research", "pcj_gfn", "neural")


def _classes():
    sys.path.insert(0, NEURAL); import common_v2
    src = open(os.path.join(NEURAL, "train_recursive.py")).read(); ns = dict(vars(common_v2)); ns.update(nn=nn, torch=torch)
    exec(src[src.index("class Recursive(Encoder)"):src.index("Recursive.ablate = a.ablate")], ns)
    return common_v2, ns["Recursive"]


def test_wl_features_do_not_depend_on_the_order_of_the_subunits_and_the_other_models_are_unchanged():
    common_v2, Recursive = _classes(); rng = np.random.default_rng(3); n = 7
    adj = np.zeros((n, n), dtype=np.float32); W = np.zeros((n, n), dtype=np.float32)
    for i in range(1, n): j = int(rng.integers(i)); adj[i, j] = adj[j, i] = 1
    for i, j in ((0, 3), (2, 5), (1, 6), (4, 6)): adj[i, j] = adj[j, i] = 1
    for i in range(n):
        for j in range(i):
            if adj[i, j]: W[i, j] = W[j, i] = float(np.clip(rng.normal(), -1.5, 1.5))
    perm = rng.permutation(n); adj2 = adj[np.ix_(perm, perm)]; W2 = W[np.ix_(perm, perm)]       # new subunit i is old subunit perm[i]
    P = common_v2.Problem(adj, W); P2 = common_v2.Problem(adj2, W2)
    try:
        Recursive.ablate = "wl"; torch.manual_seed(0); model = Recursive(); model.eval()
        assert sum(p.numel() for p in model.flow_wl.parameters()) == 12289
        masks = sorted(m for m in P.states)
        def moved(m): return sum(1 << i for i in range(n) if m >> int(perm[i]) & 1)
        with torch.no_grad():
            f1 = model.log_flow(P, torch.tensor(masks)); f2 = model.log_flow(P2, torch.tensor([moved(m) for m in masks]))
        assert all(moved(m) in P2.states for m in masks) and torch.allclose(f1, f2, atol=1e-4)
        assert abs(P.logZ[P.full] - P2.logZ[P2.full]) < 1e-9
        single = torch.tensor([1, 2, 4]); assert float(model.log_flow(P, single).abs().max()) == 0.0            # log F of one subunit is exactly 0
    finally:
        Recursive.ablate = "none"
    plain = Recursive(); assert not hasattr(plain, "flow_wl") and sum(p.numel() for p in plain.parameters()) == 17665
    plain.load_state_dict(torch.load(os.path.join(NEURAL, "results_rerun", "recursive_flow_22.pt")))            # the released PCJ-GFN still loads


def test_stored_wl_runs():
    d = os.path.join(NEURAL, "results_wl"); wl = [json.load(open(os.path.join(d, f"recursive_flow_wl_{s}.json"))) for s in (22, 23, 24)]
    assert [round(r["arc"]["mean_tv"], 3) for r in wl] == [0.034, 0.034, 0.033] and all(r["steps"] == 1500 and r["ablate"] == "wl" for r in wl)
    Recursive = _classes()[1]
    try:
        Recursive.ablate = "wl"; m = Recursive(); m.load_state_dict(torch.load(os.path.join(d, "recursive_flow_wl_22.pt")))
    finally:
        Recursive.ablate = "none"
