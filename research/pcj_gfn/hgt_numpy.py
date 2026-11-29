"""NumPy port of the released PCJ-HGTFlow policy (research/hgtflow/prototype.py), so that the frozen
checkpoints can be evaluated without PyTorch. The exact teacher and the graph generator are taken
verbatim from the released file."""
import io, math, pickle, random, zipfile
from functools import lru_cache
from pathlib import Path
import numpy as np

def load_released(proto_path):
    src = Path(proto_path).read_text()
    part = src[src.index("def modular_graph"):src.index("class HierarchicalPolicy")]
    ns = dict(np=np, math=math, lru_cache=lru_cache, random=random)
    exec(part, ns)
    return ns["modular_graph"], ns["ExactMerger"]

def load_checkpoint(path):
    z = zipfile.ZipFile(path); root = [n for n in z.namelist() if n.endswith("data.pkl")][0][:-len("data.pkl")]
    class U(pickle.Unpickler):
        def find_class(self, mod, name):
            if name == "_rebuild_tensor_v2":
                return lambda storage, offset, size, stride, *a: np.lib.stride_tricks.as_strided(
                    storage[offset:], shape=tuple(size), strides=tuple(4 * s for s in stride)).copy() if len(size) else storage[offset].copy()
            if name == "FloatStorage": return "float32"
            if name == "LongStorage": return "int64"
            if name == "OrderedDict":
                import collections; return collections.OrderedDict
            return super().find_class(mod, name)
        def persistent_load(self, pid):
            _, dtype, key, _, _ = pid
            return np.frombuffer(z.read(root + "data/" + key), dtype=dtype)
    return U(io.BytesIO(z.read(root + "data.pkl"))).load()

def softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True); e = np.exp(x); return e / e.sum(axis=axis, keepdims=True)

class Policy:
    def __init__(self, sd, d=32, heads=4, layers=2):
        self.sd = {k: np.asarray(v, dtype=np.float64) for k, v in sd.items()}; self.d, self.heads, self.L = d, heads, layers
    def embed(self, adj, weights, mask):
        sd, d, H = self.sd, self.d, self.heads; n = adj.shape[0]
        deg = adj.sum(-1, keepdims=True) / max(1, n - 1)
        strength = (adj * weights).sum(-1, keepdims=True) / max(1, n - 1)
        active = np.array([[(mask >> i) & 1] for i in range(n)], dtype=np.float64)
        h = np.concatenate([deg, strength, active], axis=-1) @ sd["proj.weight"].T + sd["proj.bias"]
        bias = np.where((adj > 0) | np.eye(n, dtype=bool), 0.0, -5.0)
        hd = d // H
        for l in range(self.L):
            Wi, bi = sd[f"layers.{l}.in_proj_weight"], sd[f"layers.{l}.in_proj_bias"]
            q = (h @ Wi[:d].T + bi[:d]).reshape(n, H, hd).transpose(1, 0, 2) / math.sqrt(hd)
            k = (h @ Wi[d:2 * d].T + bi[d:2 * d]).reshape(n, H, hd).transpose(1, 0, 2)
            v = (h @ Wi[2 * d:].T + bi[2 * d:]).reshape(n, H, hd).transpose(1, 0, 2)
            att = softmax(q @ k.transpose(0, 2, 1) + bias[None], -1)
            out = (att @ v).transpose(1, 0, 2).reshape(n, d) @ sd[f"layers.{l}.out_proj.weight"].T + sd[f"layers.{l}.out_proj.bias"]
            x = h + out; mu = x.mean(-1, keepdims=True); var = x.var(-1, keepdims=True)
            h = (x - mu) / np.sqrt(var + 1e-5) * sd[f"norms.{l}.weight"] + sd[f"norms.{l}.bias"]
        return h
    def logits(self, adj, weights, mask, splits):
        sd = self.sd; n = adj.shape[0]; h = self.embed(adj, weights, mask)
        A = np.array([[(a >> i) & 1 for i in range(n)] for a, b in splits], dtype=np.float64)
        Bm = np.array([[(b >> i) & 1 for i in range(n)] for a, b in splits], dtype=np.float64)
        M = np.array([(mask >> i) & 1 for i in range(n)], dtype=np.float64)
        parent = (M @ h) / M.sum()
        z1 = (A @ h) / A.sum(1, keepdims=True); z2 = (Bm @ h) / Bm.sum(1, keepdims=True)
        nz = np.maximum(np.einsum("si,ij,sj->s", A, adj, Bm), 1.0)
        score = np.einsum("si,ij,sj->s", A, adj * weights, Bm) / nz
        s = np.stack([A.sum(1) / n, Bm.sum(1) / n, nz / n, score, np.abs(score)], 1)
        f = np.concatenate([np.repeat(parent[None], len(splits), 0), z1 + z2, np.abs(z1 - z2), z1 * z2, s], 1)
        x = np.maximum(f @ sd["scorer.0.weight"].T + sd["scorer.0.bias"], 0.0)
        return (x @ sd["scorer.2.weight"].T + sd["scorer.2.bias"])[:, 0]
    def probs(self, adj, weights, mask, splits): return softmax(self.logits(adj, weights, mask, splits))
