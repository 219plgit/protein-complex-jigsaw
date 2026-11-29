"""Checks of research/pcj_gfn that need no training: data of the interface networks and the trained join-proposing GFlowNet on 7ARC."""
import json, os, sys
import pytest

HERE = os.path.dirname(os.path.abspath(__file__)); GFN = os.path.join(HERE, "..", "research", "pcj_gfn")


def test_interface_networks_of_complex_one():
    d = json.load(open(os.path.join(GFN, "modules", "c1_contacts.json")))
    assert len(d["7ARC"]["chains"]) == 16 and len(d["7ARC"]["interfaces"]) == 46
    assert len(d["7ARD"]["chains"]) == 51 and len(d["7ARD"]["interfaces"]) == 189


def test_join_proposing_gflownet_recovers_exact_logZ_on_7arc():
    torch = pytest.importorskip("torch")
    sys.path.insert(0, os.path.join(GFN, "joinflow")); argv = sys.argv; sys.argv = ["joinflow"]
    try:
        import joinflow as J
    finally:
        sys.argv = argv
    torch.manual_seed(0); names, A, W = J.load("7ARC"); net = J.Net()
    net.load_state_dict(torch.load(os.path.join(GFN, "joinflow", "results", "7ARC_s22.pt"))["net"])
    r = J.evaluate(net, A, W, 2000, exact_logZ=30.9458)
    assert abs(r["logZ_importance"] - 30.9458) < 0.05 and r["ess"] > 0.8
