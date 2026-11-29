"""Cross-check: the exact teacher shipped in the release (ExactMerger) on the 7ARC network, against exact_7arc.py."""
import sys, pickle, time
from hgt_numpy import load_released
R = sys.argv[1]; D = pickle.load(open("exact_7arc.pkl", "rb"))
_, ExactMerger = load_released(R + "/hgtflow/prototype.py")
sys.setrecursionlimit(100000)
t = time.time(); T = ExactMerger(D["adj"], D["W"]); full = (1 << 16) - 1
z = T.logZ(full)
print("released teacher logZ", z, "| this script", D["logZ"][full], "| difference", abs(z - D["logZ"][full]), "| splits at full complex", len(T.splits(full)), "| seconds", round(time.time() - t, 1), flush=True)
