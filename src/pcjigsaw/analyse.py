"""Exact analysis of a user-supplied complex: ``pcjigsaw-analyse``.

The accepted model is a list of interfaces (pairs of subunits), optional binding
dependencies (``A>B``: A must be bound before B; ``A|C>B``: at least one of A, C) and optional competitions
(``A|B``: A and B cannot be in the same complex).  The module counts the allowed
pathways under the two assembly modes of the manuscript and reports the support
of named intermediates, the reason when an intermediate is excluded, and the
effect of removing a subunit or an interface.

* nucleated assembly: one subunit at a time is added to the subcomplex that
  contains the nucleus; the added subunit must share an interface with it, its
  dependencies must already be bound and none of its competitors may be present;
* modular assembly: subcomplexes are built independently and joined in pairs; a
  subcomplex is allowed when it is connected by interfaces, contains the
  dependencies of each of its subunits and no pair of competitors.

These are the definitions of ``pcjigsaw.flow.ExactSeedFlow`` and
``ExactMergerFlow``; the tests check that the two implementations agree.  This
one works on bit masks and reaches about 20 densely connected subunits.

Counts are exact for the accepted model.  They are not measured frequencies of
assembly pathways in the cell.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import dataclass, field
from math import factorial

__all__ = ["Model", "read_model", "analyse", "size_rule", "main"]


# ----------------------------------------------------------------------------- model
JOIN_WEIGHTS = ("interfaces", "time")
SIZE_RULES = ("pairwise", "subcomplex")


@dataclass
class Model:
    names: list                                   # subunits
    interfaces: list                              # [(a, b)] names
    dependencies: list = field(default_factory=list)   # [(before, after)]
    competitions: list = field(default_factory=list)   # [(a, b)]
    scores: dict = field(default_factory=dict)         # {frozenset((a, b)): raw score > 0}, e.g. atom pairs
    abundance: dict = field(default_factory=dict)      # {name: abundance > 0}
    any_dependencies: list = field(default_factory=list)   # [((a, c, ...), after)]: at least one of a, c, ... before `after`
    join_weight: str = "interfaces"                # "interfaces": mean crossing score x log(1 + number); "time": crossing scores / time of the join

    def __post_init__(self):
        if self.join_weight not in JOIN_WEIGHTS:
            raise ValueError(f"join weight must be one of {', '.join(JOIN_WEIGHTS)}: {self.join_weight!r}")
        seen = set()
        for a, b in self.interfaces:
            for x in (a, b):
                if x not in self.names:
                    raise ValueError(f"interface names an unknown subunit: {x!r}")
            if a == b:
                raise ValueError(f"an interface needs two different subunits: {a!r}")
            seen.add(frozenset((a, b)))
        self.interfaces = sorted(tuple(sorted(e)) for e in seen)
        # a dependency whose first part is a group of subunits means "at least one of them": kept apart
        sets = [d for d in self.dependencies if not isinstance(d[0], str)] + list(self.any_dependencies)
        self.dependencies = [tuple(d) for d in self.dependencies if isinstance(d[0], str)]; self.any_dependencies = []
        for group, after in sets:
            group = tuple(sorted(set(group)))
            for x in group + (after,):
                if x not in self.names:
                    raise ValueError(f"dependency names an unknown subunit: {x!r}")
            if not group or after in group:
                raise ValueError(f"a dependency on any of several subunits needs other subunits than {after!r}")
            if len(group) == 1: self.dependencies.append((group[0], after))
            elif (group, after) not in self.any_dependencies: self.any_dependencies.append((group, after))
        for kind, pairs in (("dependency", self.dependencies), ("competition", self.competitions)):
            for a, b in pairs:
                for x in (a, b):
                    if x not in self.names:
                        raise ValueError(f"{kind} names an unknown subunit: {x!r}")
        if len(set(self.names)) != len(self.names):
            raise ValueError("subunit names must be unique")

    def rules(self):
        """All binding dependencies, those on one subunit and those on any of several, in the form the constructor reads."""
        return list(self.dependencies) + list(self.any_dependencies)

    def without_interface(self, a, b):
        e = tuple(sorted((a, b)))
        return Model(list(self.names), [x for x in self.interfaces if x != e], self.rules(),
                     list(self.competitions), dict(self.scores), dict(self.abundance), join_weight=self.join_weight)

    def without_subunits(self, gone):
        """Removes subunits and, in turn, every subunit one of whose dependencies has been removed."""
        gone = set(gone); blocked = set(); changed = True
        while changed:
            changed = False
            for before, after in self.dependencies:
                if before in gone | blocked and after not in gone | blocked:
                    blocked.add(after); changed = True
            for group, after in self.any_dependencies:        # blocked when every one of the group is missing
                if all(x in gone | blocked for x in group) and after not in gone | blocked:
                    blocked.add(after); changed = True
        out = gone | blocked; keep = [n for n in self.names if n not in out]
        m = Model(keep, [e for e in self.interfaces if not set(e) & out],
                  [d for d in self.dependencies if not set(d) & out] + [(tuple(x for x in g if x not in out), b) for g, b in self.any_dependencies if b not in out],
                  [c for c in self.competitions if not set(c) & out],
                  {k: v for k, v in self.scores.items() if not set(k) & out},
                  {k: v for k, v in self.abundance.items() if k not in out}, join_weight=self.join_weight)
        return m, sorted(blocked)


def _pairs(items, sep, what):
    out = []
    for it in items or ():
        if sep not in it:
            raise ValueError(f"{what} must be written A{sep}B, got {it!r}")
        a, b = (x.strip() for x in it.split(sep, 1)); out.append((a, b))
    return out


def _dependencies(items):
    """``A>B``: A before B.  ``A|C>B``: at least one of A, C before B (for copies of one protein, or alternative partners)."""
    out = []
    for before, after in _pairs(items, ">", "a dependency"):
        group = [x.strip() for x in before.split("|") if x.strip()]
        if not group: raise ValueError(f"a dependency must be written A>B or A|C>B, got {before!r}>{after!r}")
        out.append((group[0], after) if len(group) == 1 else (tuple(group), after))
    return out


def _competitions(items):
    """``A|B``: A and B are never in the same complex.  ``A|B|C``: at most one of them (every pair competes)."""
    out = []
    for it in items or ():
        group = [x.strip() for x in it.split("|") if x.strip()]
        if len(group) < 2: raise ValueError(f"a competition must be written A|B (or A|B|C), got {it!r}")
        out += [(group[i], group[j]) for i in range(len(group)) for j in range(i + 1, len(group))]
    return out


def read_model(interactions, proteins=None, columns=("protein_a", "protein_b"), score_column=None,
               dependencies=(), competitions=(), abundance_column=None):
    """Reads an interactions table (CSV with two name columns; rows marked ``refused`` by pcjigsaw-extract are skipped)."""
    names = []; inter = []; scores = {}; abundance = {}
    if proteins:
        with open(proteins, newline="") as fh:
            for r in csv.DictReader(fh):
                n = (r.get("name") or "").strip()
                if n and n not in names:
                    names.append(n)
                    if abundance_column and r.get(abundance_column, "") not in ("", None):
                        abundance[n] = float(r[abundance_column])
    with open(interactions, newline="") as fh:
        rd = csv.DictReader(fh)
        for c in columns:
            if c not in (rd.fieldnames or ()):
                raise ValueError(f"column {c!r} not found in {interactions}; columns are {rd.fieldnames}")
        if score_column and score_column not in rd.fieldnames:
            raise ValueError(f"score column {score_column!r} not found in {interactions}")
        for r in rd:
            if str(r.get("refused", "")).strip().lower() == "true":
                continue
            a, b = r[columns[0]].strip(), r[columns[1]].strip()
            if not a or not b:
                continue
            for x in (a, b):
                if x not in names:
                    if proteins:
                        raise ValueError(f"{x!r} is in {interactions} but not in {proteins}")
                    names.append(x)
            inter.append((a, b))
            if score_column and r.get(score_column, "") not in ("", None):
                scores[frozenset((a, b))] = float(r[score_column])
    return Model(names, inter, list(dependencies), list(competitions), scores, abundance)


# ----------------------------------------------------------------------------- engine
class _Engine:
    def __init__(self, model: Model, scale: float = 1.0):
        self.m = model; self.n = n = len(model.names); self.idx = {x: i for i, x in enumerate(model.names)}
        self.full = (1 << n) - 1
        self.nb = [0] * n
        for a, b in model.interfaces:
            i, j = self.idx[a], self.idx[b]; self.nb[i] |= 1 << j; self.nb[j] |= 1 << i
        self.req = [0] * n
        for before, after in model.dependencies:
            self.req[self.idx[after]] |= 1 << self.idx[before]
        self.anyreq = [[] for _ in range(n)]         # for each subunit, groups of which at least one member must be present
        for group, after in model.any_dependencies:
            self.anyreq[self.idx[after]].append(sum(1 << self.idx[x] for x in group))
        self.comp = [0] * n
        for a, b in model.competitions:
            i, j = self.idx[a], self.idx[b]; self.comp[i] |= 1 << j; self.comp[j] |= 1 << i
        # standardised interface scores, as in the manuscript: log(1 + score), z-score, limited to +-1.5
        self.w = {}; self.scale = scale
        # factor of the summed crossing scores in the log weight of a join that forms subcomplex m across c interfaces.
        # "interfaces": log(1 + c) / c, the weighting of the manuscript.  "time": 1 / (subunits of m - 1); a subcomplex of k
        # subunits is complete after k - 1 joins, which is the time of the join, so early joins count more.
        self.join_weight = model.join_weight
        self.jf = (lambda m, c: 1.0 / (bin(m).count("1") - 1)) if model.join_weight == "time" else (lambda m, c: math.log1p(c) / c)
        if model.scores:
            vals = [math.log1p(model.scores[frozenset(e)]) for e in model.interfaces if frozenset(e) in model.scores]
            if len(vals) != len(model.interfaces):
                raise ValueError("a score is missing for some interfaces")
            mean = sum(vals) / len(vals); sd = max((sum((v - mean) ** 2 for v in vals) / len(vals)) ** 0.5, 1.0)
            for (a, b), v in zip(model.interfaces, vals):
                self.w[(self.idx[a], self.idx[b])] = max(-1.5, min(1.5, (v - mean) / sd))
        self.CNT = [[0] * n for _ in range(n)]; self.Wm = [[0.0] * n for _ in range(n)]
        for a, b in model.interfaces:
            i, j = self.idx[a], self.idx[b]; self.CNT[i][j] = self.CNT[j][i] = 1
        for (i, j), v in self.w.items(): self.Wm[i][j] = self.Wm[j][i] = v
        self.unit_names = list(model.names); self.weighted = bool(self.w)
        self._mod = None

    def coarse(self, units):
        """The same model with each group of subunits in ``units`` (bit masks, disjoint, covering all subunits) as one
        unit.  Interfaces between two units are counted and their scores summed, so that the join weight of the
        manuscript is unchanged; a unit depends on (competes with) another when one of its subunits does."""
        c = object.__new__(_Engine); k = len(units); c.m = self.m; c.n = k; c.full = (1 << k) - 1; c.scale = self.scale
        c.w = self.w; c.weighted = self.weighted; c._mod = None; c.idx = {}; c.join_weight = self.join_weight
        if self.join_weight == "time":         # the time of a join counts subunits, not units
            size = [bin(u).count("1") for u in units]; c.jf = lambda m, cc: 1.0 / (sum(size[i] for i in range(k) if m >> i & 1) - 1)
        else: c.jf = self.jf
        c.unit_names = [" + ".join(self.names(u)) for u in units]
        c.nb = [0] * k; c.req = [0] * k; c.comp = [0] * k; c.anyreq = [[] for _ in range(k)]; c.CNT = [[0] * k for _ in range(k)]; c.Wm = [[0.0] * k for _ in range(k)]
        of = {}
        for a, u in enumerate(units):
            x = u
            while x:
                q = x & -x; x -= q; of[q.bit_length() - 1] = a
        for i in range(self.n):
            for j in range(i + 1, self.n):
                a, b = of[i], of[j]
                if a == b: continue
                if self.CNT[i][j]:
                    c.CNT[a][b] += self.CNT[i][j]; c.CNT[b][a] += self.CNT[i][j]; c.Wm[a][b] += self.Wm[i][j]; c.Wm[b][a] += self.Wm[i][j]
                    c.nb[a] |= 1 << b; c.nb[b] |= 1 << a
        for i in range(self.n):
            x = self.req[i]
            while x:
                q = x & -x; x -= q; j = q.bit_length() - 1
                if of[i] != of[j]: c.req[of[i]] |= 1 << of[j]
            x = self.comp[i]
            while x:
                q = x & -x; x -= q; j = q.bit_length() - 1
                if of[i] != of[j]: c.comp[of[i]] |= 1 << of[j]
            for g in self.anyreq[i]:               # met inside the unit when one of the group belongs to it
                us = {of[j] for j in range(self.n) if g >> j & 1}
                if of[i] not in us:
                    gm = sum(1 << u for u in us)
                    if gm not in c.anyreq[of[i]]: c.anyreq[of[i]].append(gm)
        return c

    def mask(self, names):
        return sum(1 << self.idx[x] for x in names)

    def names(self, mask):
        return [self.m.names[i] for i in range(self.n) if mask >> i & 1]

    def connected(self, m):
        if not m: return False
        found = m & -m; todo = found
        while todo:
            q = todo & -todo; todo -= q
            nx = self.nb[q.bit_length() - 1] & m & ~found
            found |= nx; todo |= nx
        return found == m

    def components(self, m):
        out = []
        while m:
            found = m & -m; todo = found
            while todo:
                q = todo & -todo; todo -= q
                nx = self.nb[q.bit_length() - 1] & m & ~found
                found |= nx; todo |= nx
            out.append(found); m &= ~found
        return out

    def loops(self):
        return len(self.m.interfaces) - self.n + len(self.components(self.full))

    # ---- why a set of subunits is not an allowed subcomplex (None when it is)
    def invalid_reason(self, m):
        if m & (m - 1) == 0: return None
        x = m
        while x:
            q = x & -x; x -= q; i = q.bit_length() - 1
            if self.comp[i] & m:
                j = (self.comp[i] & m).bit_length() - 1
                return f"{self.m.names[i]} and {self.m.names[j]} compete and cannot be in the same complex"
        x = m
        while x:
            q = x & -x; x -= q; i = q.bit_length() - 1
            miss = self.req[i] & ~m
            if miss:
                return (f"{self.m.names[i]} is present without {' and '.join(self.names(miss))}, "
                        f"which must be bound before it")
            for g in self.anyreq[i]:
                if not g & m:
                    return f"{self.m.names[i]} is present without any of {', '.join(self.names(g))}, one of which must be bound before it"
        if not self.connected(m):
            parts = [" + ".join(self.names(c)) for c in self.components(m)]
            return "no interface connects " + " to ".join(f"[{p}]" for p in parts)
        return None

    # ---- nucleated assembly ----------------------------------------------------------
    def nucleated(self, nucleus):
        s0 = 1 << self.idx[nucleus]; n = self.n; full = self.full; nb, req, comp, anyreq = self.nb, self.req, self.comp, self.anyreq
        # states reachable from the nucleus, by size
        layers = [{s0}]; nxt = {}
        while layers[-1]:
            new = set()
            for s in layers[-1]:
                moves = []
                free = full & ~s
                while free:
                    q = free & -free; free -= q; u = q.bit_length() - 1
                    if nb[u] & s and not req[u] & ~s and not comp[u] & s and all(g & s for g in anyreq[u]):
                        moves.append(s | q)
                nxt[s] = moves; new.update(moves)
            layers.append(new)
        states = [s for layer in layers for s in layer]
        down = {}                                           # completions of the complex from a state
        for s in reversed(states):
            down[s] = 1 if s == full else sum(down[t] for t in nxt[s])
        up = {s0: 1}                                        # ways of reaching a state from the nucleus
        for s in states:
            for t in nxt[s]:
                up[t] = up.get(t, 0) + up[s]
        return dict(s0=s0, states=states, nxt=nxt, down=down, up=up, total=down[s0])

    def nucleated_weighted(self, nuc, ab):
        """Sequential availability: the next subunit is drawn among those that can be added (and lead to the complete
        complex) in proportion to its abundance.  Returns state probabilities and the effective number of orders."""
        down, nxt = nuc["down"], nuc["nxt"]; prob = {nuc["s0"]: 1.0}; H = {}
        if not nuc["total"]: return {}, float("nan")
        for s in nuc["states"]:
            if s not in prob or not down[s]: continue
            good = [t for t in nxt[s] if down[t]]
            tot = sum(ab[(t ^ s).bit_length() - 1] for t in good)
            for t in good:
                prob[t] = prob.get(t, 0.0) + prob[s] * ab[(t ^ s).bit_length() - 1] / tot
        for s in reversed(nuc["states"]):
            if not down[s]: continue
            good = [t for t in nxt[s] if down[t]]; h = 0.0
            if good:
                tot = sum(ab[(t ^ s).bit_length() - 1] for t in good)
                for t in good:
                    p = ab[(t ^ s).bit_length() - 1] / tot; h += p * (-math.log(p) + H[t])
            H[s] = h
        return prob, math.exp(H[nuc["s0"]])

    # ---- modular assembly ------------------------------------------------------------
    def modular(self):
        if self._mod is not None: return self._mod
        n = self.n; N = 1 << n; nb, req, comp, anyreq = self.nb, self.req, self.comp, self.anyreq; sets = any(anyreq)
        if n > 22:
            raise ValueError(f"{n} subunits: the exact modular calculation in this command is limited to 22")
        valid = bytearray(N); EC = [0] * N; EW = [0.0] * N; weighted = self.weighted; W = self.Wm; C = self.CNT
        multi = any(v > 1 for row in C for v in row)
        for m in range(1, N):
            low = m & -m; i = low.bit_length() - 1; rest = m ^ low
            x = nb[i] & rest
            if not multi: EC[m] = EC[rest] + bin(x).count("1")
            if weighted or multi:
                w = 0.0; cc = 0
                while x:
                    q = x & -x; x -= q; j = q.bit_length() - 1; w += W[i][j]; cc += C[i][j]
                EW[m] = EW[rest] + w
                if multi: EC[m] = EC[rest] + cc
            if rest == 0: valid[m] = 1; continue
            found = low; todo = low; ok = True
            while todo:
                q = todo & -todo; todo -= q
                nx = nb[q.bit_length() - 1] & m & ~found
                found |= nx; todo |= nx
            if found != m: continue
            x = m
            while x:
                q = x & -x; x -= q; u = q.bit_length() - 1
                if req[u] & ~m or comp[u] & m: ok = False; break
                if sets and not all(g & m for g in anyreq[u]): ok = False; break
            valid[m] = ok
        order = sorted((m for m in range(1, N) if valid[m]), key=lambda m: bin(m).count("1"))
        F = {}; Z = {}; Hn = {}; scale = self.scale
        for m in order:
            if m & (m - 1) == 0:
                F[m] = 1; Z[m] = 1.0; Hn[m] = 0.0; continue
            anchor = m & -m; rest = m ^ anchor; sub = rest; tot = 0; terms = []
            while True:
                a = sub | anchor; b = m ^ a
                if b and valid[a] and valid[b]:
                    c = EC[m] - EC[a] - EC[b]
                    if c:
                        fa, fb = F[a], F[b]
                        if fa and fb:
                            tot += fa * fb
                            if weighted:
                                terms.append((math.exp(scale * (EW[m] - EW[a] - EW[b]) * self.jf(m, c)) * Z[a] * Z[b], a, b))
                if sub == 0: break
                sub = (sub - 1) & rest
            F[m] = tot
            if weighted:
                z = sum(t[0] for t in terms); Z[m] = z; h = 0.0
                for t, a, b in terms:
                    p = t / z
                    if p > 0: h += p * (-math.log(p) + Hn[a] + Hn[b])
                Hn[m] = h
        self._mod = dict(valid=valid, EC=EC, EW=EW, F=F, Z=Z, H=Hn, order=order, weighted=weighted)
        return self._mod

    def count_avoiding(self, banned):
        """Number of assembly trees of the complete complex, and their total weight, in which none of the subcomplexes in
        ``banned`` (bit masks) appears."""
        md = self.modular(); valid, EC, EW = md["valid"], md["EC"], md["EW"]; weighted = md["weighted"]; scale = self.scale
        F = {}; Z = {}
        for m in md["order"]:
            if m & (m - 1) == 0: F[m] = 1; Z[m] = 1.0; continue
            if m in banned: F[m] = 0; Z[m] = 0.0; continue
            anchor = m & -m; rest = m ^ anchor; sub = rest; tot = 0; zt = 0.0
            while True:
                a = sub | anchor; b = m ^ a
                if b and valid[a] and valid[b] and F[a] and F[b]:
                    c = EC[m] - EC[a] - EC[b]
                    if c:
                        tot += F[a] * F[b]
                        if weighted: zt += math.exp(scale * (EW[m] - EW[a] - EW[b]) * self.jf(m, c)) * Z[a] * Z[b]
                if sub == 0: break
                sub = (sub - 1) & rest
            F[m] = tot; Z[m] = zt
        return F.get(self.full, 0), Z.get(self.full, 0.0)

    def modular_support(self, ev):
        """Number (and, with scores, weighted share) of the trees of the complete complex that contain subcomplex ev."""
        md = self.modular(); valid, EC, EW, F, Z = md["valid"], md["EC"], md["EW"], md["F"], md["Z"]
        full = self.full; weighted = md["weighted"]; scale = self.scale
        if not valid[ev] or not F.get(ev) or not F.get(full): return 0, 0.0
        G = {ev: F[ev]}; GZ = {ev: Z[ev] if weighted else 0.0}
        for m in md["order"]:
            if m == ev or m & ev != ev or bin(m).count("1") <= bin(ev).count("1"): continue
            anchor = m & -m; rest = m ^ anchor; sub = rest; tot = 0; zt = 0.0
            while True:
                a = sub | anchor; b = m ^ a
                if b and valid[a] and valid[b]:
                    if a & ev == ev: inner, outer = a, b
                    elif b & ev == ev: inner, outer = b, a
                    else: inner = None
                    if inner is not None and inner in G and G[inner] and F[outer]:
                        c = EC[m] - EC[a] - EC[b]
                        if c:
                            tot += G[inner] * F[outer]
                            if weighted:
                                zt += math.exp(scale * (EW[m] - EW[a] - EW[b]) * self.jf(m, c)) * GZ[inner] * Z[outer]
                if sub == 0: break
                sub = (sub - 1) & rest
            if tot: G[m] = tot; GZ[m] = zt
        return G.get(full, 0), (GZ.get(full, 0.0) / Z[full] if weighted and Z[full] else float("nan"))

    def all_supports(self):
        """Exact support of every subcomplex that is on at least one assembly tree of the complete complex, in one pass from
        the complete complex downwards: {mask: (share of trees, share with scores or None)}."""
        md = self.modular(); valid, EC, EW, F, Z = md["valid"], md["EC"], md["EW"], md["F"], md["Z"]
        full = self.full; weighted = md["weighted"]; scale = self.scale
        if not F.get(full): return {}
        Oc = {full: 1}; Ow = {full: 1.0}
        for m in reversed(md["order"]):
            if m & (m - 1) == 0 or m not in Oc: continue
            oc = Oc[m]; ow = Ow.get(m, 0.0); anchor = m & -m; rest = m ^ anchor; sub = rest
            while True:
                a = sub | anchor; b = m ^ a
                if b and valid[a] and valid[b] and F[a] and F[b]:
                    c = EC[m] - EC[a] - EC[b]
                    if c:
                        Oc[a] = Oc.get(a, 0) + oc * F[b]; Oc[b] = Oc.get(b, 0) + oc * F[a]
                        if weighted:
                            wj = math.exp(scale * (EW[m] - EW[a] - EW[b]) * self.jf(m, c))
                            Ow[a] = Ow.get(a, 0.0) + ow * wj * Z[b]; Ow[b] = Ow.get(b, 0.0) + ow * wj * Z[a]
                if sub == 0: break
                sub = (sub - 1) & rest
        tot = F[full]; zt = Z[full] if weighted else 0.0
        return {m: (oc * F[m] / tot, (Ow[m] * Z[m] / zt if weighted else None)) for m, oc in Oc.items() if m & (m - 1) and m != full}

    def bottlenecks(self, top=5):
        """The support of every allowed subcomplex in one pass, the best-supported subcomplex of each size, and the last join."""
        md = self.modular(); valid, EC, EW, F, Z = md["valid"], md["EC"], md["EW"], md["F"], md["Z"]
        full = self.full; weighted = md["weighted"]; scale = self.scale
        if not F.get(full): return None
        Oc = {full: 1}; Ow = {full: 1.0}; last = []           # trees (and weight) of everything outside a subcomplex
        for m in reversed(md["order"]):
            if m & (m - 1) == 0 or m not in Oc: continue
            oc = Oc[m]; ow = Ow.get(m, 0.0); anchor = m & -m; rest = m ^ anchor; sub = rest
            while True:
                a = sub | anchor; b = m ^ a
                if b and valid[a] and valid[b] and F[a] and F[b]:
                    c = EC[m] - EC[a] - EC[b]
                    if c:
                        Oc[a] = Oc.get(a, 0) + oc * F[b]; Oc[b] = Oc.get(b, 0) + oc * F[a]; wj = 0.0
                        if weighted:
                            wj = math.exp(scale * (EW[m] - EW[a] - EW[b]) * self.jf(m, c))
                            Ow[a] = Ow.get(a, 0.0) + ow * wj * Z[b]; Ow[b] = Ow.get(b, 0.0) + ow * wj * Z[a]
                        if m == full: last.append((a, b, F[a] * F[b], wj * Z[a] * Z[b] if weighted else 0.0))
                if sub == 0: break
                sub = (sub - 1) & rest
        tot = F[full]; zt = Z[full] if weighted else 0.0; best = {}
        for m, oc in Oc.items():
            k = bin(m).count("1")
            if k < 2 or m == full: continue
            sc = oc * F[m] / tot; sw = Ow[m] * Z[m] / zt if weighted else None; key = sw if weighted else sc
            if k not in best or key > best[k][0]: best[k] = (key, m, sc, sw)
        prof = []
        for k in sorted(best):
            _, m, sc, sw = best[k]; r = dict(size=k, subunits=self.names(m), support=sc)
            if weighted: r["support_with_scores"] = sw
            prof.append(r)
        key = (lambda r: r[3]) if weighted else (lambda r: r[2]); norm = zt if weighted else tot
        last.sort(key=key, reverse=True); p = [key(r) / norm for r in last]
        single = sum(q for q, r in zip(p, last) if r[0] & (r[0] - 1) == 0 or r[1] & (r[1] - 1) == 0)
        lj = dict(possible_last_joins=len(last), adds_one_subunit=single, effective_number=math.exp(-sum(q * math.log(q) for q in p if q > 0)), most_likely=[])
        for q, (a, b, cnt, _) in list(zip(p, last))[:top]:
            r = dict(part_1=self.names(a), part_2=self.names(b), share_of_trees=cnt / tot)
            if weighted: r["probability_with_scores"] = q
            lj["most_likely"].append(r)
        return dict(best_supported_by_size=prof, last_join=lj)


# ----------------------------------------------------------------------------- analysis
def _why_nucleated(eng, nuc, nucleus, ev):
    names = eng.m.names
    if not ev >> eng.idx[nucleus] & 1:
        return f"it does not contain the nucleus {nucleus}; in nucleated assembly every intermediate contains the nucleus"
    r = eng.invalid_reason(ev)
    if r: return r
    if ev not in nuc["up"]:
        # the largest reachable part of it, and what blocks the next subunit
        best = max((s for s in nuc["up"] if s & ~ev == 0), key=lambda s: bin(s).count("1"))
        rest = eng.names(ev & ~best); why = []
        for u in rest:
            i = eng.idx[u]
            if not eng.nb[i] & best: why.append(f"{u} has no interface with it")
            elif eng.req[i] & ~best: why.append(f"{u} needs {' and '.join(eng.names(eng.req[i] & ~best))} first")
            elif not all(g & best for g in eng.anyreq[i]): why.append(f"{u} needs one of {', '.join(eng.names(next(g for g in eng.anyreq[i] if not g & best)))} first")
            elif eng.comp[i] & best: why.append(f"{u} competes with {' and '.join(eng.names(eng.comp[i] & best))}")
        return f"it cannot be reached one subunit at a time: after [{' + '.join(eng.names(best))}], " + "; ".join(why)
    if not nuc["down"][ev]:
        return "it can form, but the complete complex cannot be completed from it"
    return None


def _why_modular(eng, ev):
    r = eng.invalid_reason(ev)
    if r: return r
    md = eng.modular()
    if not md["F"].get(ev): return "its subunits cannot be joined in any order that respects the accepted model"
    if not md["F"].get(eng.full): return "the complete complex itself has no assembly tree"
    return "it can form, but no assembly tree of the complete complex contains it"


def _complex_problem(eng):
    r = eng.invalid_reason(eng.full)
    return r


def analyse(model: Model, nucleus=None, intermediates=(), remove_each_interface=False, unavailable=(), scale=1.0, modules=(), bottlenecks=False):
    """Returns a dictionary with the counts, supports and explanations; see ``pcjigsaw-analyse --help``."""
    if unavailable:
        for u in unavailable:
            if u not in model.names: raise ValueError(f"unknown subunit: {u!r}")
        reduced, blocked = model.without_subunits(unavailable)
        wt = analyse(model, nucleus if nucleus not in unavailable else None, scale=scale)
        out = dict(perturbation=dict(unavailable=sorted(unavailable), blocked_by_dependencies=blocked,
                                     complete_complex_can_form=False, before=wt["summary"]))
        if nucleus in set(unavailable) | set(blocked):
            out["perturbation"]["note"] = f"the nucleus {nucleus} is not available"; nucleus = None
        if len(reduced.names) >= 1:
            eng = _Engine(reduced, scale); comps = sorted(eng.components(eng.full), key=lambda c: -bin(c).count("1"))
            out["perturbation"]["remaining_subunits"] = list(reduced.names)
            out["perturbation"]["connected_groups_of_the_rest"] = [eng.names(c) for c in comps]
            if nucleus:
                nuc = eng.nucleated(nucleus); best = max(nuc["up"], key=lambda s: bin(s).count("1"))
                out["perturbation"]["largest_complex_from_nucleus"] = eng.names(best)
                out["perturbation"]["not_incorporated"] = sorted(set(model.names) - set(eng.names(best)) - set(unavailable))
                out["perturbation"]["orders_building_the_rest"] = nuc["total"]
            if eng.n <= 22:
                out["perturbation"]["trees_building_the_rest"] = eng.modular()["F"].get(eng.full, 0)
        return out

    if nucleus is not None and nucleus not in model.names: raise ValueError(f"unknown nucleus: {nucleus!r}")
    eng = _Engine(model, scale); n = eng.n; loops = eng.loops()
    out = dict(summary=dict(subunits=n, interfaces=len(model.interfaces), independent_loops=loops,
                            binding_dependencies=len(model.dependencies) + len(model.any_dependencies), competitions=len(model.competitions)))
    problem = _complex_problem(eng)
    if problem: out["summary"]["complete_complex"] = "cannot form: " + problem
    nuc = None
    if nucleus is not None:
        nuc = eng.nucleated(nucleus)
        out["nucleated"] = dict(nucleus=nucleus, allowed_binding_orders=nuc["total"], conceivable_binding_orders=factorial(n - 1))
        if model.abundance:
            if set(model.abundance) != set(model.names): raise ValueError("an abundance is needed for every subunit")
            ab = [model.abundance[x] for x in model.names]
            if min(ab) <= 0: raise ValueError("abundances must be positive")
            prob, neff = eng.nucleated_weighted(nuc, ab); nuc["prob"] = prob
            out["nucleated"]["effective_number_of_orders_with_abundance"] = neff
    if modules:
        out["modules"] = _with_modules(eng, modules, intermediates); n_units = out["modules"]["units"]
        if n > 22:                       # only the two-level calculation is possible
            out["modular"] = dict(note=f"{n} subunits: the unrestricted modular calculation is beyond the limit of this command (22); "
                                       f"see 'modules' for the calculation with the accepted modules as units")
            return out
        out["modules"]["share_of_all_trees"] = None
    md = eng.modular() if n <= 22 else None
    if md:
        trees = md["F"].get(eng.full, 0)
        out["modular"] = dict(assembly_trees=trees, allowed_subcomplexes=sum(1 for m in md["order"] if md["F"][m]))
        if md["weighted"] and trees:
            out["modular"]["log_Z_with_scores"] = math.log(md["Z"][eng.full])
            out["modular"]["effective_number_of_trees_with_scores"] = math.exp(md["H"][eng.full])
        if md["weighted"] and eng.join_weight == "time":
            out["modular"]["join_weight"] = "time: the scores of the interfaces crossing a join are divided by the time of the join"
        if loops == 0 and trees > 1:
            out["modular"]["note"] = ("the interface network has no loop: interface scores cannot make one assembly tree "
                                      "more likely than another (Supplementary Proposition S5)") if eng.join_weight != "time" else (
                                      "the interface network has no loop: the trees are separated by the time of the joins, not by the interface scores alone")
    else:
        out["modular"] = dict(note=f"{n} subunits: beyond the limit of the exact modular calculation in this command (22)")
    if modules and md:
        tot = md["F"].get(eng.full, 0); mo = out["modules"]
        mo["share_of_all_trees"] = (mo["trees_with_every_module_built_as_a_block"] / tot) if tot else float("nan")
        if md["weighted"] and tot and mo.get("log_Z_with_scores") is not None:
            mo["probability_with_scores"] = math.exp(mo["log_Z_with_scores"] - math.log(md["Z"][eng.full]))
    if modules:
        if not md: raise ValueError("modules need the exact modular calculation (at most 22 subunits or units)")
    res = []
    for names in intermediates:
        for x in names:
            if x not in model.names: raise ValueError(f"unknown subunit in intermediate: {x!r}")
        ev = eng.mask(names); r = dict(subunits=list(names))
        if nuc is not None:
            k = nuc["up"].get(ev, 0) * nuc["down"].get(ev, 0) if ev >> eng.idx[nucleus] & 1 else 0
            r["nucleated"] = dict(orders_through_it=k, of=nuc["total"], support=(k / nuc["total"] if nuc["total"] else float("nan")))
            if "prob" in nuc: r["nucleated"]["support_with_abundance"] = nuc["prob"].get(ev, 0.0)
            if k == 0: r["nucleated"]["excluded_because"] = _why_nucleated(eng, nuc, nucleus, ev) or "the complete complex has no allowed binding order"
        if md:
            g, gw = eng.modular_support(ev); tot = md["F"].get(eng.full, 0)
            r["modular"] = dict(trees_containing_it=g, of=tot, support=(g / tot if tot else float("nan")))
            if md["weighted"] and tot: r["modular"]["support_with_scores"] = gw
            if g == 0: r["modular"]["excluded_because"] = _why_modular(eng, ev)
        res.append(r)
    if res: out["intermediates"] = res
    if remove_each_interface:
        rows = []
        for a, b in model.interfaces:
            e2 = _Engine(model.without_interface(a, b), scale); row = dict(interface=[a, b])
            if nucleus is not None: row["allowed_binding_orders"] = e2.nucleated(nucleus)["total"]
            if n <= 22: row["assembly_trees"] = e2.modular()["F"].get(e2.full, 0)
            row["complete_complex_still_forms"] = bool(row.get("assembly_trees", row.get("allowed_binding_orders", 0)))
            rows.append(row)
        out["each_interface_removed"] = rows
    if bottlenecks:
        out["bottlenecks"] = _bottlenecks(model, eng, md, scale); out["bottlenecks"]["all_subunits"] = list(model.names)
    return out


def size_rule(model: Model, rule="subcomplex", tolerance=0.02, scale=1.0, max_trees=1000):
    """The assembly order that the size of the interfaces predicts (Levy et al. 2008; Marsh et al. 2013; Peterson et al. 2018).

    ``pairwise``: the interfaces are taken in descending order of size, and each joins the subcomplexes of its two subunits.
    ``subcomplex``: at each step the two subcomplexes with the largest total interface between them are joined.
    The size of an interface is its score (``--score-column``: buried surface from ``pcjigsaw-contacts --buried-surface``, or
    atom pairs).  Sizes within ``tolerance`` of the largest are taken as equal (identical copies of an interface differ by
    numerical noise), and every order of equal sizes is followed, so the rule can give several trees.  The rule gives one
    order; the exact analysis gives the share of all assembly trees that contain each of its subcomplexes."""
    if rule not in SIZE_RULES: raise ValueError(f"size rule must be one of {', '.join(SIZE_RULES)}: {rule!r}")
    if not 0 <= tolerance < 1: raise ValueError("the tolerance of the size rule is a fraction between 0 and 1")
    missing = [f"{a} + {b}" for a, b in model.interfaces if frozenset((a, b)) not in model.scores]
    if missing or not model.interfaces:
        raise ValueError("the size rule needs the size of every interface (--score-column)" + (": missing for " + ", ".join(missing[:5]) if missing else ""))
    eng = _Engine(model, scale)
    if not eng.connected(eng.full): raise ValueError("the size rule needs a connected interface network")
    idx = {x: i for i, x in enumerate(model.names)}; E = [(idx[a], idx[b], float(model.scores[frozenset((a, b))])) for a, b in model.interfaces]
    trees = []; seen = set()

    def canon(t): return t if isinstance(t, int) else frozenset((canon(t[0]), canon(t[1])))

    def keep(tree, joins):
        k = canon(tree)
        if k not in seen: seen.add(k); trees.append(joins)

    def go(nodes, part, joins, live):            # nodes: {id: (mask, tree)}; part: subunit -> id
        if len(trees) >= max_trees: return
        if len(nodes) == 1: keep(next(iter(nodes.values()))[1], joins); return
        if rule == "pairwise":
            live = [e for e in live if part[e[0]] != part[e[1]]]; top = max(s for _, _, s in live)
            cand = {}
            for i, j, s in live:
                if s >= top * (1 - tolerance): cand.setdefault(frozenset((part[i], part[j])), s)
        else:
            tot = {}
            for i, j, s in live:
                if part[i] != part[j]: k = frozenset((part[i], part[j])); tot[k] = tot.get(k, 0.0) + s
            top = max(tot.values()); cand = {k: v for k, v in tot.items() if v >= top * (1 - tolerance)}
        for k, size in sorted(cand.items(), key=lambda kv: sorted(kv[0])):
            x, y = sorted(k); (ma, ta), (mb, tb) = nodes[x], nodes[y]; nn = {q: v for q, v in nodes.items() if q not in (x, y)}; nid = min(x, y)
            nn[nid] = (ma | mb, (ta, tb)); pp = [nid if q in (x, y) else q for q in part]
            go(nn, pp, joins + [(ma, mb, size)], live)

    go({i: (1 << i, i) for i in range(eng.n)}, list(range(eng.n)), [], E)
    capped = len(trees) >= max_trees; count = {}
    for joins in trees:
        for ma, mb, _ in joins[:-1]: count[ma | mb] = count.get(ma | mb, 0) + 1
    out = dict(rule=rule, tolerance=tolerance, trees=len(trees), unique=len(trees) == 1,
               joins=[dict(step=q + 1, part_1=eng.names(ma), part_2=eng.names(mb), size=size) for q, (ma, mb, size) in enumerate(trees[0])])
    if capped: out["note_trees"] = f"more than {max_trees} trees of equal sizes; the first {max_trees} are used"
    exact = eng.n <= 22; md = eng.modular() if exact else None; ok = bool(exact and md["F"].get(eng.full))
    rows = []
    for m, c in sorted(count.items(), key=lambda kv: (bin(kv[0]).count("1"), -kv[1], kv[0])):
        r = dict(subunits=eng.names(m), share_of_rule_trees=c / len(trees))
        if ok:
            cnt, w = eng.modular_support(m); r["support"] = cnt / md["F"][eng.full]
            if md["weighted"]: r["support_with_scores"] = w
        rows.append(r)
    out["subcomplexes"] = rows
    if ok: out["assembly_trees"] = md["F"][eng.full]
    elif exact: out["note"] = "the complete complex has no assembly tree under the rules of the model; the size rule uses the interfaces only"
    else: out["note"] = f"{eng.n} subunits: the exact supports are limited to 22"
    if model.dependencies or model.competitions or model.any_dependencies:
        out["note_rules"] = "the size rule uses the interfaces only; dependencies and competitions are not applied to it"
    return out


def assembly_score(model: Model, observed, scale=1.0):
    """Score of an interface network against subcomplexes observed in experiments; no reference structure is needed.

    Each observed subcomplex receives the share of the subcomplexes of the same size (among those on at least one assembly
    tree of the model) whose exact support is not higher than its own, and 0 when the model does not allow it.  The assembly
    score is the mean over the observed subcomplexes: 1 when every observed subcomplex is the best supported of its size, 0
    when none can form.  With interface scores the supports are the weighted ones.  Modular assembly, at most 22 subunits."""
    observed = [list(o) for o in observed]
    if not observed: raise ValueError("the assembly score needs at least one observed subcomplex (--observed A+B)")
    eng = _Engine(model, scale); n = eng.n
    if n > 22: raise ValueError(f"{n} subunits: the assembly score uses the exact modular calculation, limited to 22")
    for o in observed:
        if len(set(o)) < 2: raise ValueError("an observed subcomplex needs at least two different subunits: " + " + ".join(o))
        if len(set(o)) >= len(model.names) and set(o) >= set(model.names): raise ValueError("an observed subcomplex must be smaller than the complete complex")
    md = eng.modular(); trees = md["F"].get(eng.full, 0); weighted = md["weighted"] and bool(trees)
    sup = eng.all_supports() if trees else {}; col = 1 if weighted else 0; by = {}
    for m, v in sup.items(): by.setdefault(bin(m).count("1"), []).append(v[col])
    rows = []
    for o in observed:
        r = dict(subunits=o); missing = [x for x in o if x not in model.names]
        if missing:
            r.update(support=0.0, percentile=0.0, excluded_because="not in this model: " + ", ".join(missing)); rows.append(r); continue
        ev = eng.mask(set(o)); v = sup.get(ev)
        if v is None or v[0] == 0:
            why = ("the complete complex cannot form: " + (_complex_problem(eng) or "it has no assembly tree")) if not trees else _why_modular(eng, ev)
            r.update(support=0.0, percentile=0.0, excluded_because=why); rows.append(r); continue
        same = by[len(set(o))]; x = v[col]
        r.update(support=v[0], percentile=sum(1 for y in same if y <= x * (1 + 1e-12)) / len(same), subcomplexes_of_this_size=len(same))
        if weighted: r["support_with_scores"] = v[1]
        rows.append(r)
    return dict(score=sum(r["percentile"] for r in rows) / len(rows), allowed=sum(1 for r in rows if r["support"] > 0), of=len(rows),
                interfaces=len(model.interfaces), assembly_trees=trees, observed=rows)


def rank_candidates(models, observed, scale=1.0):
    """Assembly score of several candidate interface networks of one complex ({name: Model}), best first."""
    rows = []
    for name, model in models.items():
        s = assembly_score(model, observed, scale)
        rows.append(dict(candidate=name, score=s["score"], allowed=s["allowed"], of=s["of"], interfaces=s["interfaces"], assembly_trees=s["assembly_trees"],
                         not_allowed=[" + ".join(r["subunits"]) for r in s["observed"] if r["support"] == 0]))
    rows.sort(key=lambda r: (-r["score"], -r["allowed"], r["candidate"]))
    for i, r in enumerate(rows): r["rank"] = 1 + sum(1 for q in rows if q["score"] > r["score"] + 1e-12)
    return rows


# ----------------------------------------------------------------------------- Weisfeiler-Lehman description and distance
def _wl_description(model, rounds=3):
    """A list of numbers for every subunit, computed from the accepted model alone (names are not used).

    A subunit starts from five numbers: how many interfaces it has, their summed score (each score divided by the mean score of
    the model; 1 without scores), how many subunits must bind before it, how many must bind after it, and how many it competes
    with.  In each round it takes the average of its own numbers and those of its neighbours, weighted by the interface scores
    (the continuous form of Weisfeiler-Lehman refinement).  The description is the starting numbers followed by those of every
    round, so two subunits have the same description when the refinement cannot tell their surroundings apart."""
    names = model.names; ix = {x: i for i, x in enumerate(names)}; n = len(names)
    vals = [model.scores[frozenset(e)] for e in model.interfaces if frozenset(e) in model.scores]
    mean = sum(vals) / len(vals) if vals else 1.0
    w = [dict() for _ in range(n)]
    for a, b in model.interfaces:
        s = model.scores.get(frozenset((a, b)), mean) / mean if vals else 1.0
        w[ix[a]][ix[b]] = s; w[ix[b]][ix[a]] = s
    h = [[float(len(w[i])), sum(w[i].values()), 0.0, 0.0, 0.0] for i in range(n)]
    for a, b in model.dependencies: h[ix[a]][3] += 1; h[ix[b]][2] += 1
    for g, b in model.any_dependencies:
        h[ix[b]][2] += 1
        for a in g: h[ix[a]][3] += 1 / len(g)
    for a, b in model.competitions: h[ix[a]][4] += 1; h[ix[b]][4] += 1
    desc = [list(v) for v in h]
    for _ in range(rounds):
        nxt = []
        for i in range(n):
            tot = sum(w[i].values())
            if not tot: nxt.append(list(h[i])); continue
            nxt.append([0.5 * (h[i][k] + sum(s * h[j][k] for j, s in w[i].items()) / tot) for k in range(5)])
        h = nxt
        for i in range(n): desc[i] += h[i]
    return {names[i]: desc[i] for i in range(n)}


def _dist(u, v): return math.sqrt(sum((x - y) ** 2 for x, y in zip(u, v)))


def _assignment(cost):
    """Minimum-cost one-to-one assignment of the rows of a square matrix to its columns (Hungarian method)."""
    n = len(cost); INF = float("inf"); u = [0.0] * (n + 1); v = [0.0] * (n + 1); p = [0] * (n + 1); way = [0] * (n + 1)
    for i in range(1, n + 1):
        p[0] = i; j0 = 0; minv = [INF] * (n + 1); used = [False] * (n + 1)
        while True:
            used[j0] = True; i0 = p[j0]; delta = INF; j1 = 0
            for j in range(1, n + 1):
                if used[j]: continue
                cur = cost[i0 - 1][j - 1] - u[i0] - v[j]
                if cur < minv[j]: minv[j] = cur; way[j] = j0
                if minv[j] < delta: delta = minv[j]; j1 = j
            for j in range(n + 1):
                if used[j]: u[p[j]] += delta; v[j] -= delta
                else: minv[j] -= delta
            j0 = j1
            if p[j0] == 0: break
        while True:
            j1 = way[j0]; p[j0] = p[j1]; j0 = j1
            if j0 == 0: break
    out = [0] * n
    for j in range(1, n + 1): out[p[j] - 1] = j - 1
    return out


def suggest_same(model: Model, tolerance=0.05, rounds=3, kinds=None):
    """Groups of subunits in equivalent positions of the interface network: their Weisfeiler-Lehman descriptions differ by at
    most ``tolerance`` (relative to their size).  For every group, the largest difference between two of its members, and the
    smallest difference to a subunit outside it.

    The interface pattern cannot tell whether two subunits are the same protein.  With ``kinds`` ({subunit: name of its
    protein}, e.g. the ``description`` column that pcjigsaw-extract writes), only subunits of one protein are grouped, and the
    groups can be passed to ``--same``; copies of one protein that sit in different surroundings are listed separately.
    Without it, the groups are positions that look alike, to be confirmed from the sequences."""
    d = _wl_description(model, rounds); names = model.names; n = len(names)

    def rel(a, b):
        s = 0.5 * (_dist(d[a], [0.0] * len(d[a])) + _dist(d[b], [0.0] * len(d[b])))
        return _dist(d[a], d[b]) / s if s else 0.0
    parent = {x: x for x in names}

    def find(x):
        while parent[x] != x: parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for i in range(n):
        for j in range(i + 1, n):
            a, b = names[i], names[j]
            if kinds is not None and (kinds.get(a) is None or kinds.get(a) != kinds.get(b)): continue
            if rel(a, b) <= tolerance: parent[find(a)] = find(b)
    groups = {}
    for x in names: groups.setdefault(find(x), []).append(x)
    out = []
    for g in groups.values():
        if len(g) < 2: continue
        inside = max(rel(a, b) for i, a in enumerate(g) for b in g[i + 1:]); others = [x for x in names if x not in g]
        r = dict(subunits=g, largest_difference_within=inside, smallest_difference_to_another_subunit=(min(rel(a, x) for a in g for x in others) if others else None))
        if kinds is not None: r["protein"] = kinds[g[0]]
        out.append(r)
    out.sort(key=lambda r: (-len(r["subunits"]), r["subunits"]))
    res = dict(tolerance=tolerance, proteins_known=kinds is not None, groups=out, same_argument=["+".join(r["subunits"]) for r in out])
    if kinds is not None:
        apart = []; by = {}
        for x in names:
            if kinds.get(x) is not None: by.setdefault(kinds[x], []).append(x)
        for k, xs in by.items():
            cl = {}
            for x in xs: cl.setdefault(find(x), []).append(x)
            if len(cl) > 1: apart.append(dict(protein=k, groups=sorted(cl.values()), smallest_difference_between_groups=min(rel(a, b) for p in cl for q in cl if p < q for a in cl[p] for b in cl[q])))
        res["copies_in_different_surroundings"] = apart
        res["note"] = "Copies of one protein whose interface patterns agree within the tolerance; pass them to --same."
    else:
        res["note"] = ("These subunits sit in positions that look alike; the interface pattern cannot tell whether they are the same protein. "
                       "Give --proteins with a 'description' column (pcjigsaw-extract --proteins-out) to group copies of one protein only.")
    return res


def _transport(a, b, cost):
    """Optimal transport between two discrete distributions a and b (lists that sum to the same total) for a cost matrix:
    returns (smallest total cost, plan as {(i, j): mass}).  Exact (successive shortest paths), for the small problems here."""
    n, m = len(a), len(b); ra = list(a); rb = list(b); flow = {}; pa = [0.0] * n; pb = [0.0] * m; eps = 1e-13; total = 0.0
    while True:
        src = [i for i in range(n) if ra[i] > eps]
        if not src: break
        INF = float("inf"); da = [INF] * n; db = [INF] * m; prev_a = [None] * n; prev_b = [None] * m; done_a = [False] * n; done_b = [False] * m
        for i in src: da[i] = 0.0
        target = None
        while True:                          # Dijkstra on the residual network with reduced costs
            best = INF; node = None
            for i in range(n):
                if not done_a[i] and da[i] < best: best = da[i]; node = ("a", i)
            for k in range(m):
                if not done_b[k] and db[k] < best: best = db[k]; node = ("b", k)
            if node is None: break
            if node[0] == "a":
                i = node[1]; done_a[i] = True
                for k in range(m):
                    if done_b[k]: continue
                    d = da[i] + cost[i][k] + pa[i] - pb[k]
                    if d < db[k] - 1e-15: db[k] = d; prev_b[k] = i
            else:
                k = node[1]; done_b[k] = True
                if rb[k] > eps: target = k; break
                for i in range(n):
                    if done_a[i] or flow.get((i, k), 0.0) <= eps: continue
                    d = db[k] - cost[i][k] - pa[i] + pb[k]
                    if d < da[i] - 1e-15: da[i] = d; prev_a[i] = k
        if target is None: break
        dt = db[target]
        for i in range(n): pa[i] += min(da[i], dt)   # also for the nodes not reached: their reduced costs must stay non-negative
        for k in range(m): pb[k] += min(db[k], dt)
        path = []; k = target                # walk back to a source
        while True:
            i = prev_b[k]; path.append((i, k, 1))
            if prev_a[i] is None: break
            k2 = prev_a[i]; path.append((i, k2, -1)); k = k2
        amount = min(ra[path[-1][0]], rb[target], *[flow[(i, k)] for i, k, s in path if s < 0] or [float("inf")])
        for i, k, s in path:
            flow[(i, k)] = flow.get((i, k), 0.0) + s * amount; total += s * amount * cost[i][k]
        ra[path[-1][0]] -= amount; rb[target] -= amount
    return total, {e: v for e, v in flow.items() if v > eps}


def _markov_chain(model, lazy=0.6):
    """The complex as a labelled Markov chain (Chen et al. 2022): from a subunit the walk stays with probability ``lazy`` and
    otherwise moves to a neighbour, in proportion to the interface scores (equally without scores); a subunit without
    interfaces stays.  Returns (labels, kernels, stationary distribution).  The label of a subunit: number of interfaces,
    their summed score (score divided by the mean score of the model), number of subunits that must bind before it and
    after it, number it competes with, and the number of subunits of the complex."""
    names = model.names; ix = {x: i for i, x in enumerate(names)}; n = len(names)
    vals = [model.scores[frozenset(e)] for e in model.interfaces if frozenset(e) in model.scores]; mean = sum(vals) / len(vals) if vals else 1.0
    w = [dict() for _ in range(n)]
    for a, b in model.interfaces:
        s = model.scores.get(frozenset((a, b)), mean) / mean if vals else 1.0
        w[ix[a]][ix[b]] = s; w[ix[b]][ix[a]] = s
    lab = [[float(len(w[i])), sum(w[i].values()), 0.0, 0.0, 0.0, float(n)] for i in range(n)]
    for a, b in model.dependencies: lab[ix[a]][3] += 1; lab[ix[b]][2] += 1
    for g, b in model.any_dependencies:
        lab[ix[b]][2] += 1
        for a in g: lab[ix[a]][3] += 1 / len(g)
    for a, b in model.competitions: lab[ix[a]][4] += 1; lab[ix[b]][4] += 1
    kern = []
    for i in range(n):
        tot = sum(w[i].values())
        kern.append({i: 1.0} if not tot else {i: lazy, **{j: (1 - lazy) * s / tot for j, s in w[i].items()}})
    deg = [sum(w[i].values()) or 1.0 for i in range(n)]; z = sum(deg)
    return lab, kern, [d / z for d in deg]


def wl_distance(model: Model, other: Model, depth=None, lazy=0.6):
    """The Weisfeiler-Lehman distance of Chen, Lim, Memoli, Wan and Wang (ICML 2022) between two complexes, each taken as a
    labelled Markov chain (`_markov_chain`).  The cost between a subunit x of one complex and y of the other starts as the
    distance between their labels; at each level it becomes the smallest cost of transporting the walk from x onto the walk
    from y, at the costs of the level before.  The distance of a level is the smallest cost of transporting one stationary
    distribution onto the other.  It does not decrease with the level; the levels are run until it grows by less than one
    part in a million or until ``depth`` (default: the two numbers of subunits together, the depth that suffices to decide
    whether the distance is 0, and at most 40).  Returns the distance, the levels used, the cost matrix and the transport
    plan of the last level."""
    l1, k1, m1 = _markov_chain(model, lazy); l2, k2, m2 = _markov_chain(other, lazy); n1, n2 = len(l1), len(l2)
    full = n1 + n2; depth = min(full, 40) if depth is None else depth
    C = [[_dist(u, v) for v in l2] for u in l1]; d, plan = _transport(m1, m2, C); level = 0; per_level = [d]
    s1 = [sorted(k.items()) for k in k1]; s2 = [sorted(k.items()) for k in k2]
    while level < depth:
        new = [[0.0] * n2 for _ in range(n1)]
        for x in range(n1):
            ax = [p for _, p in s1[x]]; rows = [C[i] for i, _ in s1[x]]
            for y in range(n2):
                new[x][y] = _transport(ax, [p for _, p in s2[y]], [[r[j] for j, _ in s2[y]] for r in rows])[0]
        C = new; d2, plan = _transport(m1, m2, C); level += 1; per_level.append(d2)
        if d2 - d <= 1e-6 * max(1.0, d2) and level >= 2 and (d2 > 1e-9 or max(max(row) for row in C) <= 1e-12): d = max(d, d2); break   # a zero is followed to the full depth
        d = max(d, d2)
    return dict(distance=d, levels=level, enough_levels_to_decide_zero=level >= full or per_level[-1] > 1e-9 or max(max(row) for row in C) <= 1e-12, per_level=per_level, cost=C, plan=plan, stationary=(m1, m2), labels=(l1, l2))


def compare_complexes(model: Model, other: Model, depth=None, scale=1.0):
    """Compares two complexes.

    Always: the Weisfeiler-Lehman distance between them (`wl_distance`), also as a relative distance between 0 and 1 (divided
    by its largest possible value), and for every subunit the subunit of the other complex with the most alike surroundings.
    The two complexes need not have the same subunits (two species, two paralogous complexes), and names are not used.

    When the two tables name the same subunits (two models of one complex, for example two sources of evidence), in addition
    a comparison by name: the interfaces present in only one of them, the subunits whose surroundings change most, how much
    of the best matching puts a subunit on itself, and, up to 22 subunits, the intermediates whose exact support changes most."""
    w = wl_distance(model, other, depth); a = list(model.names); b = list(other.names); C = w["cost"]; m1, m2 = w["stationary"]; l1, l2 = w["labels"]
    zero = [0.0] * 6; largest = sum(p * _dist(u, zero) for p, u in zip(m1, l1)) + sum(p * _dist(u, zero) for p, u in zip(m2, l2))
    matched = []
    for i, x in enumerate(a):
        row = {j: v for (p, j), v in w["plan"].items() if p == i}
        j = max(row, key=row.get) if row else min(range(len(b)), key=lambda q: C[i][q])
        matched.append(dict(subunit=x, partner=b[j], difference=C[i][j], share=(row[j] / m1[i] if row else 0.0)))
    matched.sort(key=lambda r: (r["difference"], r["subunit"]))
    out = dict(subunits=[len(a), len(b)], interfaces=[len(model.interfaces), len(other.interfaces)], distance=w["distance"], relative_distance=(w["distance"] / largest if largest else 0.0),
               levels=w["levels"], enough_levels_to_decide_zero=w["enough_levels_to_decide_zero"], matched=matched)
    common = [x for x in a if x in set(b)]
    if common:
        jb = {x: j for j, x in enumerate(b)}; ia = {x: i for i, x in enumerate(a)}
        e1 = {frozenset(e) for e in model.interfaces}; e2 = {frozenset(e) for e in other.interfaces}
        byname = dict(shared_subunits=len(common), only_in_this=[x for x in a if x not in jb], only_in_the_other=[x for x in b if x not in ia],
                      interfaces_in_both=len(e1 & e2), interfaces_only_in_this=sorted(" - ".join(sorted(e)) for e in e1 - e2), interfaces_only_in_the_other=sorted(" - ".join(sorted(e)) for e in e2 - e1),
                      matched_to_themselves=sum(1 for r in matched if r["subunit"] == r["partner"]),
                      share_of_the_matching_on_the_same_name=sum(v for (i, j), v in w["plan"].items() if a[i] == b[j]),
                      change_of_surroundings=sorted((dict(subunit=x, difference=C[ia[x]][jb[x]]) for x in common), key=lambda r: (-r["difference"], r["subunit"])))
        if set(a) == set(b) and len(a) <= 22:
            g1 = _Engine(model, scale); g2 = _Engine(other, scale); s1 = g1.all_supports(); s2 = g2.all_supports()
            def table(g, s): return {frozenset(g.names(m)): (v[1] if v[1] is not None else v[0]) for m, v in s.items()}
            t1, t2 = table(g1, s1), table(g2, s2); keys = set(t1) | set(t2)
            rows = sorted((dict(subunits=sorted(k), support_here=t1.get(k, 0.0), support_in_the_other=t2.get(k, 0.0)) for k in keys),
                          key=lambda r: (-abs(r["support_here"] - r["support_in_the_other"]), len(r["subunits"]), r["subunits"]))
            byname["intermediates"] = dict(possible_in_both=len(set(t1) & set(t2)), possible_only_here=len(set(t1) - set(t2)), possible_only_in_the_other=len(set(t2) - set(t1)),
                                           largest_changes_of_support=rows[:6])
        out["by_name"] = byname
    return out


# ----------------------------------------------------------------------------- symmetry
def _interface_classes(model, types, classes=None, tolerance=0.15):
    """A label for every interface.  Two interfaces can be exchanged by a symmetry only if they have the same label: the label
    given by the user, or the pair of subunit types together with, when scores are present, a group of similar scores (sorted
    scores are split wherever two neighbours differ by more than ``tolerance`` of the larger)."""
    out = {}
    if classes:
        for a, b in model.interfaces:
            e = frozenset((a, b))
            if e not in classes: raise ValueError(f"no interface class for {a} - {b}")
            out[e] = (tuple(sorted((types[a], types[b]))), str(classes[e]))
        return out
    groups = {}
    for a, b in model.interfaces: groups.setdefault(tuple(sorted((types[a], types[b]))), []).append(frozenset((a, b)))
    for key, es in groups.items():
        if not model.scores or any(e not in model.scores for e in es):
            for e in es: out[e] = (key, 0)
            continue
        es.sort(key=lambda e: (model.scores[e], sorted(e))); k = 0; prev = None
        for e in es:
            s = model.scores[e]
            if prev is not None and s - prev > tolerance * s: k += 1
            out[e] = (key, k); prev = s
    return out


def _symmetries(model, types, ecl):
    """Colour refinement (Weisfeiler-Lehman) proposes which subunits can be equivalent; a search keeps the permutations that
    preserve subunit types, interface classes, binding dependencies and competitions.  Returns (permutations, orbits of subunits)."""
    names = model.names; n = len(names); ix = {x: i for i, x in enumerate(names)}
    E = {frozenset((ix[a], ix[b])): ecl[frozenset((a, b))] for a, b in model.interfaces}
    dep = {(ix[a], ix[b]) for a, b in model.dependencies}; com = {frozenset((ix[a], ix[b])) for a, b in model.competitions}
    anyd = {(frozenset(ix[a] for a in g), ix[b]) for g, b in model.any_dependencies}
    ids = {s: k for k, s in enumerate(sorted({types[x] for x in names}, key=str))}; col = [ids[types[x]] for x in names]
    while True:
        sig = [(col[i], tuple(sorted((str(E[frozenset((i, j))]), col[j]) for j in range(n) if frozenset((i, j)) in E)),
                tuple(sorted(col[j] for j in range(n) if (i, j) in dep)), tuple(sorted(col[j] for j in range(n) if (j, i) in dep)),
                tuple(sorted(col[j] for j in range(n) if frozenset((i, j)) in com)),
                tuple(sorted(tuple(sorted(col[j] for j in g)) for g, b in anyd if b == i)), tuple(sorted((col[b], len(g)) for g, b in anyd if i in g))) for i in range(n)]
        ids = {s: k for k, s in enumerate(sorted(set(sig)))}; new = [ids[s] for s in sig]
        if len(set(new)) == len(set(col)): break
        col = new
    out = []

    def ext(perm, used):
        i = len(perm)
        if i == n:
            if not anyd or {(frozenset(perm[j] for j in g), perm[b]) for g, b in anyd} == anyd: out.append(tuple(perm))
            return
        for t in range(n):
            if t in used or col[t] != col[i]: continue
            ok = True
            for j in range(i):
                tj = perm[j]
                if E.get(frozenset((i, j))) != E.get(frozenset((t, tj))) or ((i, j) in dep) != ((t, tj) in dep) or ((j, i) in dep) != ((tj, t) in dep) \
                        or (frozenset((i, j)) in com) != (frozenset((t, tj)) in com): ok = False; break
            if ok:
                ext(perm + [t], used | {t})
                if len(out) > 5000: return
    ext([], frozenset())
    if len(out) > 5000: raise ValueError("more than 5,000 symmetries: declare interface classes to restrict them")
    seen = set(); orbits = []
    for i in range(n):
        if i in seen: continue
        o = sorted({g[i] for g in out}); seen |= set(o); orbits.append([names[j] for j in o])
    return out, orbits


def symmetry(model: Model, same=(), interface_classes=None, tolerance=0.15, subcomplexes=(), scale=1.0):
    """Assembly pathways of a complex with repeated subunits, counted up to symmetry (modular assembly, at most 22 subunits).

    ``same``: groups of identical subunits, e.g. [["A", "C"], ["B", "D"]].  Returns the symmetries of the model, the number of
    assembly trees up to symmetry (trees that a symmetry maps onto each other are one), and for every pair of subunits in
    contact and every subcomplex asked for, its class of equivalent copies with the support of one copy and of any copy (the
    share of trees that contain at least one copy; the value to compare with an experiment that cannot tell the copies apart)."""
    names = model.names; types = {x: ("u", x) for x in names}
    for k, g in enumerate(same):
        g = list(g)
        if len(set(g)) < 2: raise ValueError("a group of identical subunits needs at least two: " + "+".join(g))
        for x in g:
            if x not in names: raise ValueError(f"unknown subunit in --same: {x!r}")
            if types[x][0] == "g": raise ValueError(f"{x!r} is in two groups of identical subunits")
            types[x] = ("g", k)
    eng = _Engine(model, scale); n = eng.n
    if n > 22: raise ValueError(f"{n} subunits: the symmetry analysis uses the exact modular calculation, limited to 22")
    ecl = _interface_classes(model, types, interface_classes, tolerance); auts, orbits = _symmetries(model, types, ecl)
    md = eng.modular(); valid, EC, F = md["valid"], md["EC"], md["F"]; full = eng.full; trees = F.get(full, 0); weighted = md["weighted"] and bool(trees)

    def img(g, m):
        r = 0; i = 0
        while m:
            if m & 1: r |= 1 << g[i]
            m >>= 1; i += 1
        return r
    memo = {}

    def fixed(g, m):                       # trees of the subcomplex m (g maps m onto itself) that g leaves unchanged
        key = (g, m)
        if key in memo: return memo[key]
        if m & (m - 1) == 0: memo[key] = 1; return 1
        g2 = None; tot = 0; anchor = m & -m; rest = m ^ anchor; sub = rest
        while True:
            a = sub | anchor; b = m ^ a
            if b and valid[a] and valid[b] and F[a] and F[b] and EC[m] - EC[a] - EC[b]:
                ia = img(g, a)
                if ia == a: tot += fixed(g, a) * fixed(g, b)
                elif ia == b:
                    if g2 is None: g2 = tuple(g[g[i]] for i in range(n))
                    tot += fixed(g2, a)
            if sub == 0: break
            sub = (sub - 1) & rest
        memo[key] = tot; return tot
    import sys as _sys
    old = _sys.getrecursionlimit(); _sys.setrecursionlimit(max(old, 10000))
    try: classes_of_trees = sum(fixed(g, full) for g in auts) // len(auts) if trees else 0
    finally: _sys.setrecursionlimit(old)
    out = dict(identical_subunits=[sorted(g) for g in same], equivalent_subunits=[o for o in orbits if len(o) > 1], symmetries=len(auts),
               assembly_trees=trees, trees_up_to_symmetry=classes_of_trees, reduction=(trees / classes_of_trees if classes_of_trees else None),
               interface_classes=len(set(ecl.values())))
    spread = {}
    for (x, y) in model.interfaces:
        e = frozenset((x, y))
        if e in model.scores: spread.setdefault(ecl[e], []).append((model.scores[e], f"{x} - {y}"))
    worst = max(((max(v)[0] - min(v)[0]) / max(v)[0], min(v), max(v)) for v in spread.values() if len(v) > 1) if any(len(v) > 1 for v in spread.values()) else None
    if worst:                                # how far the copies are from exact symmetry: scores of interfaces that are treated as the same
        out["departure_from_symmetry"] = dict(largest_relative_difference_of_scores=worst[0], interfaces=[worst[1][1], worst[2][1]], scores=[worst[1][0], worst[2][0]])
        wd = _wl_description(model)
        out["departure_from_symmetry"]["largest_difference_of_descriptions"] = max(
            (_dist(wd[p], wd[q]) / (0.5 * (_dist(wd[p], [0.0] * len(wd[p])) + _dist(wd[q], [0.0] * len(wd[q]))) or 1.0) for o in orbits for i, p in enumerate(o) for q in o[i + 1:]), default=0.0)
    if len(auts) <= 12:
        out["symmetry_list"] = [", ".join(f"{names[i]}\u2192{names[g[i]]}" for i in range(n) if g[i] != i) or "identity" for g in auts]
    zt = md["Z"].get(full, 0.0) if weighted else 0.0

    def row(sub, kind):
        ev = eng.mask(set(sub)); orb = sorted({img(g, ev) for g in auts}); r = dict(subunits=list(sub), kind=kind, copies=[[names[i] for i in range(n) if o >> i & 1] for o in orb])
        if not trees: r.update(support_one_copy=0.0, support_any_copy=0.0); return r
        c1, z1 = eng.count_avoiding({ev}); ca, za = eng.count_avoiding(set(orb))
        r.update(support_one_copy=1 - c1 / trees, support_any_copy=1 - ca / trees)
        if weighted: r.update(support_one_copy_with_scores=1 - z1 / zt, support_any_copy_with_scores=1 - za / zt)
        return r
    rows = []; seen = set()
    for sub in subcomplexes:
        sub = list(sub)
        for x in sub:
            if x not in names: raise ValueError(f"unknown subunit: {x!r}")
        if frozenset(sub) in seen: continue
        r = row(sub, "asked"); rows.append(r); seen |= {frozenset(c) for c in r["copies"]}
    for a, b in model.interfaces:
        if frozenset((a, b)) in seen: continue
        r = row([a, b], "pair in contact"); rows.append(r); seen |= {frozenset(c) for c in r["copies"]}
    out["classes"] = rows
    return out


class _FastSupport:
    """The exact modular recursion with the joins listed once, so that it can be repeated quickly for other interface scores.
    ``supports(w)`` gives, for standardised interface scores ``w`` (one per interface, in the order of the model), the
    weighted support of each subcomplex in ``masks``.  A subcomplex is on a tree exactly when no subcomplex of the tree
    overlaps it partly, so its trees are obtained by leaving out the partly overlapping subcomplexes."""

    def __init__(self, eng, masks, max_joins=30_000_000):
        import numpy as np
        self.np = np; md = eng.modular(); valid, EC = md["valid"], md["EC"]; order = md["order"]; self.scale = eng.scale
        pos = {m: k for k, m in enumerate(order)}; ns = len(order); edges = [(eng.idx[a], eng.idx[b]) for a, b in eng.m.interfaces]
        P = np.zeros((ns, len(edges)))
        for e, (a, b) in enumerate(edges):
            bits = (1 << a) | (1 << b)
            for k, m in enumerate(order):
                if m & bits == bits: P[k, e] = 1.0
        allow = np.ones((ns, 1 + len(masks)))
        for q, h in enumerate(masks):
            for k, m in enumerate(order):
                x = m & h
                if x and x != h and x != m: allow[k, 1 + q] = 0.0
        self.P, self.allow, self.full = P, allow, pos[eng.full]; self.levels = []; total = 0
        size = [bin(m).count("1") for m in order]; start = 0
        while start < ns:
            end = start
            while end < ns and size[end] == size[start]: end += 1
            if size[start] > 1:
                im = []; ia = []; ib = []; cc = []; first = []
                for k in range(start, end):
                    m = order[k]; first.append(len(im)); anchor = m & -m; rest = m ^ anchor; sub = rest
                    while True:
                        a = sub | anchor; b = m ^ a
                        if b and valid[a] and valid[b]:
                            c = EC[m] - EC[a] - EC[b]
                            if c: im.append(k); ia.append(pos[a]); ib.append(pos[b]); cc.append(c)
                        if sub == 0: break
                        sub = (sub - 1) & rest
                total += len(im)
                if total > max_joins: raise ValueError("too many possible joins for the sensitivity analysis of this complex")
                c = np.array(cc, float); has = np.array([first[r] < (first[r + 1] if r + 1 < len(first) else len(im)) for r in range(len(first))])
                self.levels.append((start, end, np.array(im, np.int64), np.array(ia, np.int64), np.array(ib, np.int64), np.array([eng.jf(order[k], x) for k, x in zip(im, cc)], float) if len(cc) else c,
                                    np.array(first, np.int64), has))
            start = end
        self.ns = ns; self.single = [k for k in range(ns) if size[k] == 1]; self.joins = total

    def supports(self, w):
        np = self.np; ew = self.P @ np.asarray(w, float); Z = np.zeros((self.ns, self.allow.shape[1])); Z[self.single] = 1.0
        for start, end, im, ia, ib, coef, first, has in self.levels:
            if not len(im): continue
            term = np.exp(self.scale * (ew[im] - ew[ia] - ew[ib]) * coef)[:, None] * Z[ia] * Z[ib]
            tot = np.zeros((end - start, Z.shape[1])); tot[has] = np.add.reduceat(term, first[has], axis=0)
            Z[start:end] = tot * self.allow[start:end]
        z = Z[self.full]
        return [float(v / z[0]) if z[0] > 0 else 0.0 for v in z[1:]]


def sensitivity(model: Model, computational, intermediates, steps=6, scale=1.0, seed=0, search=None):
    """How far conclusions hold when the interface scores are uncertain, separately for two sources of evidence.

    Every experimental interface may have any score within a fraction gamma of its declared score, every computational-only
    interface any score within a fraction rho.  For each (rho, gamma) on a grid from 0 to 1 the lowest and the highest support
    of each intermediate are searched; with two or more intermediates the same is done for the difference between the supports
    of the first two.  With at most ten interfaces every corner of the range is tried (``search="corners"``); with more, the
    search starts from the corner chosen one score at a time and from corners drawn at random (``search="guided"``).  Both are
    followed by a refinement inside the range, one score at a time."""
    import itertools, random
    if not model.scores: raise ValueError("the sensitivity analysis needs interface scores (--score-column)")
    if len(model.names) > 16: raise ValueError("the sensitivity analysis is for complexes of at most 16 subunits")
    if not intermediates: raise ValueError("the sensitivity analysis needs at least one --intermediate")
    edges = list(model.interfaces); ne = len(edges)
    comp = {tuple(sorted(e)) for e in computational}
    for e in comp:
        if len(e) != 2:
            raise ValueError("a computational interface must be given as A+B: %r" % ("+".join(e),))
        if e not in edges: raise ValueError(f"computational interface not in the model: {e[0]}+{e[1]}")
    is_comp = [e in comp for e in edges]; eng = _Engine(model, scale); base = [model.scores[frozenset(e)] for e in edges]
    for names in intermediates:
        for x in names:
            if x not in model.names: raise ValueError(f"unknown subunit in intermediate: {x!r}")
    if not eng.modular()["F"].get(eng.full): raise ValueError("the complete complex cannot form in this model, so there is no support to vary")
    masks = [eng.mask(x) for x in intermediates]; nt = len(masks); fast = _FastSupport(eng, masks); cache = {}; calls = [0]

    def supports(x):
        key = tuple(round(v, 9) for v in x)
        if key not in cache:
            vals = [math.log1p(s * v) for s, v in zip(base, x)]; mean = sum(vals) / ne      # standardised as in the engine
            sd = max((sum((v - mean) ** 2 for v in vals) / ne) ** 0.5, 1.0)
            cache[key] = fast.supports([max(-1.5, min(1.5, (v - mean) / sd)) for v in vals]); calls[0] += 1
        return cache[key]

    declared = supports([1.0] * ne)
    funcs = [(lambda v, k=k: v[k]) for k in range(nt)] + ([lambda v: v[0] - v[1]] if nt > 1 else [])
    grid = [round(i / (steps - 1), 6) for i in range(steps)]; rng = random.Random(seed)
    search = search or ("corners" if ne <= 10 else "guided")
    picks = list(itertools.product((0, 1), repeat=ne)) if search == "corners" else [tuple(rng.randint(0, 1) for _ in edges) for _ in range(32)]
    lower = [[[0.0] * steps for _ in range(steps)] for _ in funcs]; upper = [[[0.0] * steps for _ in range(steps)] for _ in funcs]
    at_corners = True; found = {}
    for gi, gam in enumerate(grid):
        for ri, rho in enumerate(grid):
            if rho == 0 and gam == 0:
                for k, fn in enumerate(funcs):
                    lower[k][gi][ri] = upper[k][gi][ri] = fn(declared)
                    found[(k, 1, 0, 0)] = (fn(declared), [1.0] * ne); found[(k, -1, 0, 0)] = (-fn(declared), [1.0] * ne)
                continue
            same = (gi, ri - 1) if ri and not any(is_comp) else (gi - 1, ri) if gi and all(is_comp) else None
            if same:                            # one source only: the other uncertainty changes nothing
                for k in range(len(funcs)):
                    lower[k][gi][ri] = lower[k][same[0]][same[1]]; upper[k][gi][ri] = upper[k][same[0]][same[1]]
                    for sign in (1, -1): found[(k, sign, gi, ri)] = found[(k, sign) + same]
                continue
            cache.clear()
            lo = [1 - (rho if c else gam) for c in is_comp]; hi = [1 + (rho if c else gam) for c in is_comp]
            free = [i for i in range(ne) if hi[i] > lo[i]]
            vals = [(supports([h if b else l for b, l, h in zip(p, lo, hi)]), p) for p in picks]
            if search != "corners":             # each score alone at its lowest and highest value, the others as declared
                ends = {}
                for i in free:
                    y = [1.0] * ne; y[i] = lo[i]; a = supports(y); y[i] = hi[i]; ends[i] = (a, supports(y))
            for k, fn in enumerate(funcs):
                for sign, store in ((1, lower), (-1, upper)):
                    best, p = min(((sign * fn(v), p) for v, p in vals), key=lambda r: r[0])
                    x = [h if b else l for b, l, h in zip(p, lo, hi)]
                    if search != "corners":
                        y = [1.0] * ne
                        for i in free: y[i] = lo[i] if sign * fn(ends[i][0]) <= sign * fn(ends[i][1]) else hi[i]
                        val = sign * fn(supports(y))
                        if val < best: best, x = val, y
                        for _ in range(3):                          # corners next to it, one score at a time
                            moved = False
                            for i in free:
                                y = list(x); y[i] = hi[i] if x[i] == lo[i] else lo[i]; val = sign * fn(supports(y))
                                if val < best - 1e-12: best, x, moved = val, y, True
                            if not moved: break
                    corner = best
                    for prev in ((gi - 1, ri), (gi, ri - 1)):       # the extreme of a narrower range lies in this range too
                        if (k, sign) + prev in found:
                            val, y = found[(k, sign) + prev]
                            if val < best - 1e-12: best, x = val, list(y)
                    starts = [(best, x)]
                    if search == "corners":                         # also refine from the next two corners
                        for val, p2 in sorted(((sign * fn(v), p2) for v, p2 in vals), key=lambda r: r[0])[1:3]:
                            starts.append((val, [h if b else l for b, l, h in zip(p2, lo, hi)]))
                    for val0, x0 in starts:
                        for _ in range(3 if search == "corners" else 2):   # refinement inside the range, one score at a time
                            for i in free:
                                for q in (range(9) if search == "corners" else range(1, 8)):
                                    y = list(x0); y[i] = lo[i] + q / 8 * (hi[i] - lo[i]); val = sign * fn(supports(y))
                                    if val < val0 - 1e-12: val0, x0 = val, y
                        if val0 < best - 1e-12: best, x = val0, x0
                    if best < corner - 1e-6: at_corners = False
                    found[(k, sign, gi, ri)] = (best, x); store[k][gi][ri] = sign * best
    how = ("every corner of the range, then a refinement inside it from the three best corners" if search == "corners" else
           "the corner chosen one score at a time and 32 corners drawn at random, then a refinement inside the range")
    out = dict(grid=grid, subunits_limit=16, experimental_interfaces=[list(e) for e, c in zip(edges, is_comp) if not c],
               computational_interfaces=[list(e) for e, c in zip(edges, is_comp) if c], search=how, extremes_at_corners=at_corners,
               possible_joins=fast.joins, exact_calculations=calls[0], intermediates=[])
    for k, names in enumerate(intermediates):
        out["intermediates"].append(dict(subunits=list(names), support_with_scores=declared[k], lower=lower[k], upper=upper[k]))
    if nt > 1:
        hold = declared[0] >= declared[1]
        lo_d = lower[nt] if hold else [[-v for v in row] for row in upper[nt]]      # the declared order, whichever it is
        first, second = (intermediates[0], intermediates[1]) if hold else (intermediates[1], intermediates[0])
        frontier = []
        for ri, rho in enumerate(grid):
            ok = [grid[gi] for gi in range(steps) if all(lo_d[g2][ri] > 0 for g2 in range(gi + 1))]
            frontier.append(dict(rho=rho, largest_gamma=max(ok) if ok else None))
        out["comparison"] = dict(better=list(first), than=list(second), difference_at_declared_scores=abs(declared[0] - declared[1]),
                                 lower_bound_of_difference=lo_d, holds_up_to=frontier)
    return out


def descriptor_shapley(model: Model, descriptors, observed, scale=1.0, limit=10):
    """What each descriptor of an interface contributes to the support of the subcomplexes seen in experiments.

    A descriptor is a column of the interface table: the number of interface residues, the atom pairs, the
    buried area, anything measured of an interface. Taking the descriptors as players, the value of a set of
    them is the mean log support of the named subcomplexes when the score of an interface is the product of
    those descriptors, with the unweighted model as the empty set. The Shapley value of a descriptor is then
    what it adds, averaged over every set it can join, and the values add up to what the whole set adds.

    This is the per-complex form of the question: not which descriptors go with assembly order across many
    complexes, but which of them account for what is observed in *this* one. A descriptor can come out
    negative, meaning the support of the observed subcomplexes is higher without it.

    ``descriptors`` maps a name to {frozenset((a, b)): value}. Values are standardised across the interfaces
    of this complex, as log1p then z-score clipped to 1.5, so that one descriptor cannot dominate by its
    units. Every subset is evaluated, so ``limit`` refuses more than ten descriptors.
    """
    import math as _m
    names = sorted(descriptors)
    d = len(names)
    if d == 0: return {"note": "name a column with --descriptor-column"}
    if d > limit:
        return {"note": "%d descriptors: every subset would be %d models; the limit is %d" % (d, 1 << d, 1 << limit)}
    seen = [sorted(x) for x in observed]
    if not seen: return {"note": "name the subcomplexes seen in experiments with --observed"}

    z = {}
    for nm in names:                                   # standardised within this complex
        vals = {k: _m.log1p(max(v, 0.0)) for k, v in descriptors[nm].items()}
        mu = sum(vals.values()) / len(vals)
        sd = max((sum((v - mu) ** 2 for v in vals.values()) / len(vals)) ** 0.5, 1e-9)
        z[nm] = {k: max(-1.5, min(1.5, (v - mu) / sd)) for k, v in vals.items()}

    def value(bits):
        chosen = [names[i] for i in range(d) if bits >> i & 1]
        sc = {}
        for e in model.interfaces:
            k = frozenset(e)
            sc[k] = _m.exp(sum(z[nm].get(k, 0.0) for nm in chosen)) if chosen else 1.0
        sub = Model(names=list(model.names), interfaces=list(model.interfaces),
                    dependencies=list(model.dependencies), competitions=list(model.competitions),
                    scores=sc, any_dependencies=list(model.any_dependencies), join_weight=model.join_weight)
        eng = _Engine(sub, scale); md = eng.modular()
        tot = md["F"].get(eng.full, 0)
        if not tot: return float("nan")
        out = []
        for ev in seen:
            g, gw = eng.modular_support(eng.mask(ev))
            p = gw if md["weighted"] else (g / tot)     # the weighted share is already a fraction
            out.append(_m.log(max(p, 1e-12)))
        return sum(out) / len(out)

    v = {bits: value(bits) for bits in range(1 << d)}
    from math import factorial
    phi = [0.0] * d
    for bits in range(1 << d):
        for i in range(d):
            if bits >> i & 1: continue
            k = bin(bits).count("1")
            w = factorial(k) * factorial(d - k - 1) / factorial(d)
            phi[i] += w * (v[bits | (1 << i)] - v[bits])
    gain = v[(1 << d) - 1] - v[0]
    return {"subcomplexes": [list(x) for x in seen], "models_evaluated": 1 << d,
            "unweighted_mean_log_support": round(v[0], 4),
            "all_descriptors_mean_log_support": round(v[(1 << d) - 1], 4),
            "gain_of_all_descriptors": round(gain, 4),
            "descriptors": sorted(({"descriptor": names[i], "shapley": round(phi[i], 4)} for i in range(d)),
                                  key=lambda r: -r["shapley"]),
            "adds_up": abs(sum(phi) - gain) < 1e-9}


def evidence_shapley(model: Model, intermediates, scale=1.0, limit=14):
    """How much of the support of a subcomplex each interface is responsible for.

    ``--remove-each-interface`` asks what happens when one interface is taken away. This asks the same
    question of every subset of the interfaces at once, and divides the support of a named subcomplex
    between them as a Shapley value (Shapley, 1953): for interface *i*, the gain it brings when it
    joins a set of interfaces, averaged over every order in which the set could have been assembled.

    The value of a set *S* of interfaces is the support of the subcomplex in the model that has only those
    interfaces, and **it is zero whenever the complete complex cannot form from them**. That convention is
    what makes the division well defined, and it is a choice: it charges an interface both for the
    pathways it opens and for merely holding the complex together, which is usually what a reader wants of
    evidence, but it means an interface that only connects the network scores above one that only reorders
    the pathways. The empty set has value zero, so the values add up exactly to the support under the whole
    model, and that identity is reported as a check.

    Every subset is evaluated, so the cost is 2^(interfaces); ``limit`` refuses a model with more.
    """
    names = [tuple(sorted(e)) for e in model.interfaces]
    m = len(names)
    if m > limit:
        return {"note": "%d interfaces: every subset would be %d models; the limit is %d"
                        % (m, 1 << m, 1 << limit)}
    wanted = [sorted(x) for x in intermediates]
    if not wanted:
        return {"note": "name a subcomplex with --intermediate"}
    from math import factorial
    value = {}
    for bits in range(1 << m):
        keep = [names[i] for i in range(m) if bits >> i & 1]
        sub = Model(names=list(model.names), interfaces=[tuple(e) for e in keep],
                    dependencies=list(model.dependencies), competitions=list(model.competitions),
                    scores={k: v for k, v in model.scores.items() if tuple(sorted(k)) in set(keep)},
                    any_dependencies=list(model.any_dependencies), join_weight=model.join_weight)
        eng = _Engine(sub, scale)
        md = eng.modular() if eng.n <= 22 else None
        total = md["F"].get(eng.full, 0) if md else 0
        row = {}
        for ev in wanted:
            if not total:
                row[tuple(ev)] = 0.0                       # the complete complex cannot form from these
            else:
                g, gw = eng.modular_support(eng.mask(ev))
                row[tuple(ev)] = (gw / md["Fw"][eng.full]) if md["weighted"] else (g / total)
        value[bits] = row
    out = {"convention": "a set of interfaces from which the complete complex cannot form has value zero",
           "interfaces": m, "models_evaluated": 1 << m, "subcomplexes": []}
    for ev in wanted:
        key = tuple(ev)
        phi = [0.0] * m
        for bits in range(1 << m):
            for i in range(m):
                if bits >> i & 1:
                    continue
                w = factorial(bin(bits).count("1")) * factorial(m - bin(bits).count("1") - 1) / factorial(m)
                phi[i] += w * (value[bits | (1 << i)][key] - value[bits][key])
        full = value[(1 << m) - 1][key]
        out["subcomplexes"].append({
            "subunits": list(ev), "support": round(full, 6),
            "interfaces": sorted(({"interface": list(names[i]), "shapley": round(phi[i], 6)}
                                  for i in range(m)), key=lambda r: -r["shapley"]),
            "sum_of_values": round(sum(phi), 6),
            "adds_up": abs(sum(phi) - full) < 1e-9})
    return out


def reliability(model: Model):
    """How far an approximate answer can be trusted around each subunit of a complex.

    The exact calculation reaches about twenty densely connected subunits.  Above that a complex is studied
    with a sampler, and the useful question becomes where in the complex its answer is sound.  This reports,
    for every subunit, three properties of the interface network that were measured against the error of a
    sampler distilled on generated networks (``research/pcj_gfn/neural/subunit_reliability.py``):

    * ``interfaces``: how many interfaces the subunit has.  More interfaces went with a smaller error, in
      89 of 90 networks of twelve to sixteen subunits (Spearman -0.44 to -0.52 across the subunits of one
      network).
    * ``distance_from_cut``: how far it sits from the weakest cut of the network, by the eigenvector of the
      second eigenvalue of the Laplacian.  Farther went with a larger error, in 87 of 90 networks (+0.48 to
      +0.58).
    * ``connectivity_without``: the algebraic connectivity of the network with the subunit removed.  A
      subunit whose removal leaves the network as well connected is peripheral, and peripheral subunits
      carried the larger error, in 89 of 90 networks (+0.39 to +0.56).

    The three agree: the approximate answer is least sound around peripheral subunits.  ``rank`` is 1 for
    the least reliable, by the mean of the three rankings.  ``algebraic_connectivity`` is the same quantity
    for the whole network, which predicted the error of a sampler better than the Weisfeiler-Lehman distance
    to its training pool and as well as quantities that need the exact calculation.

    This is a property of the interface network, not of the exact result, and it says nothing about whether
    the accepted model itself is right.
    """
    import numpy as np
    names = list(model.names); n = len(names)
    if n < 3:
        return {"note": "at least three subunits are needed"}
    index = {x: i for i, x in enumerate(names)}
    adj = np.zeros((n, n))
    for x, y in model.interfaces:
        adj[index[x], index[y]] = adj[index[y], index[x]] = 1.0
    lap = np.diag(adj.sum(1)) - adj
    ev, evec = np.linalg.eigh(lap)
    fiedler = np.abs(evec[:, 1])
    without = []
    for i in range(n):
        keep = [j for j in range(n) if j != i]
        a = adj[np.ix_(keep, keep)]
        without.append(float(np.sort(np.linalg.eigvalsh(np.diag(a.sum(1)) - a))[1]))
    order = lambda v: np.argsort(np.argsort(v)).astype(float)   # 0 for the smallest
    score = order(-adj.sum(1)) + order(fiedler) + order(np.array(without))
    rows = [{"subunit": names[i], "interfaces": int(adj[i].sum()),
             "distance_from_cut": round(float(fiedler[i]), 4),
             "connectivity_without": round(without[i], 4), "score": float(score[i])}
            for i in range(n)]
    for r, i in zip(sorted(rows, key=lambda r: -r["score"]), range(1, n + 1)):
        r["rank"] = i                                            # 1 = least reliable
    rows.sort(key=lambda r: r["rank"])
    return {"algebraic_connectivity": round(float(np.sort(ev)[1]), 4), "subunits": rows,
            "least_reliable": [r["subunit"] for r in rows[:3]],
            "most_reliable": [r["subunit"] for r in rows[-3:]][::-1]}


def _bottlenecks(model, eng, md, scale):
    """1 what every pathway needs; 2 the best-supported subcomplex of each size; 3 the last join."""
    n = eng.n; b = {}
    def groups(e, skip=None):
        full = e.full if skip is None else e.full & ~(1 << skip)
        return len(e.components(full)) if full else 1
    plain = not model.dependencies and not model.any_dependencies and not model.competitions
    if plain or n > 14:
        b["indispensable_interfaces"] = [[x, y] for x, y in model.interfaces if groups(_Engine(model.without_interface(x, y), scale)) > 1]
        if not plain: b["note"] = "interfaces were tested for connecting the network only; binding dependencies and competitions were not considered"
    else:
        b["indispensable_interfaces"] = [[x, y] for x, y in model.interfaces if not _Engine(model.without_interface(x, y), scale).modular()["F"].get(eng.full, 0)]
    b["connecting_subunits"] = [x for i, x in enumerate(model.names) if n > 2 and groups(eng, i) > 1]
    if md:
        r = eng.bottlenecks()
        if r:
            b.update(r); prof = r["best_supported_by_size"]; key = "support_with_scores" if md["weighted"] else "support"
            b["obligatory_intermediates"] = [dict(p) for p in prof if p[key] > 0.999]
            if prof: b["most_shared_intermediate"] = dict(max(prof, key=lambda p: p[key]))
    else:
        b["note_exact"] = f"{n} subunits: supports and the last join need the exact calculation (at most 22 subunits)"
    return b


def _with_modules(eng, modules, intermediates=()):
    """Accepted modules as units: trees of the complete complex in which every module is built as a block.
    Their number is the product of the trees inside each module and of the trees of the network of units."""
    masks = []; used = 0
    for names in modules:
        for x in names:
            if x not in eng.idx: raise ValueError(f"unknown subunit in module: {x!r}")
        m = eng.mask(names)
        if len(names) < 2: raise ValueError("a module needs at least two subunits")
        if m & used: raise ValueError("modules must not share a subunit: " + ", ".join(eng.names(m & used)))
        used |= m; masks.append(m)
    inside = []; trees = 1; logz = 0.0; weighted = eng.weighted
    for m in masks:
        names = eng.names(m); why = eng.invalid_reason(m)
        sub = Model(names, [e for e in eng.m.interfaces if set(e) <= set(names)], [d for d in eng.m.dependencies if set(d) <= set(names)] + [(tuple(x for x in g if x in names), b) for g, b in eng.m.any_dependencies if b in names and set(g) & set(names)],
                    [c for c in eng.m.competitions if set(c) <= set(names)], join_weight=eng.m.join_weight)
        e2 = _Engine(sub, eng.scale)
        if weighted:                       # same standardised scores as in the complete model
            e2.weighted = True
            for a, b in sub.interfaces:
                i, j = eng.idx[a], eng.idx[b]; e2.Wm[e2.idx[a]][e2.idx[b]] = e2.Wm[e2.idx[b]][e2.idx[a]] = eng.Wm[i][j]
        if e2.n > 22: raise ValueError(f"module of {e2.n} subunits: beyond the limit of the exact calculation (22)")
        md = e2.modular(); f = 0 if why else md["F"].get(e2.full, 0)
        row = dict(subunits=names, trees_inside=f)
        if why: row["cannot_form_because"] = why
        if weighted and f: row["log_Z_inside"] = math.log(md["Z"][e2.full]); logz += row["log_Z_inside"]
        inside.append(row); trees *= f
    units = masks + [1 << i for i in range(eng.n) if not used >> i & 1]
    if len(units) > 22: raise ValueError(f"{len(units)} units after grouping: beyond the limit of the exact calculation (22)")
    c = eng.coarse(units); cm = c.modular(); ft = cm["F"].get(c.full, 0)
    out = dict(modules=inside, units=len(units), unit_names=c.unit_names, interfaces_between_units=sum(1 for i in range(c.n) for j in range(i) if c.CNT[i][j]),
               independent_loops_of_the_unit_network=sum(1 for i in range(c.n) for j in range(i) if c.CNT[i][j]) - c.n + len(c.components(c.full)),
               trees_of_the_unit_network=ft, trees_with_every_module_built_as_a_block=trees * ft, log_Z_with_scores=None)
    if weighted and trees * ft:
        out["log_Z_with_scores"] = logz + math.log(cm["Z"][c.full]); out["effective_number_of_unit_trees_with_scores"] = math.exp(cm["H"][c.full])
    if ft:
        # which two groups of units are joined last
        last = []; full = c.full; anchor = full & -full; rest = full ^ anchor; sub = rest
        while True:
            a = sub | anchor; b = full ^ a
            if b and cm["valid"][a] and cm["valid"][b]:
                cc = cm["EC"][full] - cm["EC"][a] - cm["EC"][b]
                if cc and cm["F"][a] and cm["F"][b]:
                    row = dict(part_1=[c.unit_names[i] for i in range(c.n) if a >> i & 1], part_2=[c.unit_names[i] for i in range(c.n) if b >> i & 1],
                               share_of_trees=cm["F"][a] * cm["F"][b] / ft)
                    if weighted:
                        row["probability_with_scores"] = math.exp(c.scale * (cm["EW"][full] - cm["EW"][a] - cm["EW"][b]) * c.jf(full, cc)) * cm["Z"][a] * cm["Z"][b] / cm["Z"][full]
                    last.append(row)
            if sub == 0: break
            sub = (sub - 1) & rest
        key = "probability_with_scores" if weighted else "share_of_trees"
        out["last_join"] = sorted(last, key=lambda r: -r[key])[:8]
    return out


# ----------------------------------------------------------------------------- report
def _fmt(x):
    return f"{x:,}" if isinstance(x, int) else (f"{x:.4g}" if isinstance(x, float) else str(x))


def report(out, source=""):
    L = ["Protein Complex Jigsaw: exact analysis" + (f" of {source}" if source else "")]
    if "perturbation" in out:
        p = out["perturbation"]; b = p["before"]
        L.append(f"Not available: {', '.join(p['unavailable'])}")
        L.append("The complete complex cannot form.")
        if p["blocked_by_dependencies"]:
            L.append("Cannot be incorporated because a dependency is missing: " + ", ".join(p["blocked_by_dependencies"]))
        if "note" in p: L.append("Note: " + p["note"])
        if "largest_complex_from_nucleus" in p:
            L.append(f"Largest complex that can still be built from the nucleus ({len(p['largest_complex_from_nucleus'])} of "
                     f"{b['subunits']} subunits): " + ", ".join(p["largest_complex_from_nucleus"]))
            if p["not_incorporated"]: L.append("Not incorporated: " + ", ".join(p["not_incorporated"]))
        elif "connected_groups_of_the_rest" in p:
            L.append("Groups of the remaining subunits connected by interfaces: " +
                     "; ".join("[" + ", ".join(g) + "]" for g in p["connected_groups_of_the_rest"]))
        return "\n".join(L)
    s = out["summary"]
    L.append(f"Accepted model: {s['subunits']} subunits, {s['interfaces']} interfaces, {s['independent_loops']} independent "
             f"loops, {s['binding_dependencies']} binding dependencies, {s['competitions']} competitions")
    if "complete_complex" in s: L.append("The complete complex " + s["complete_complex"])
    if "nucleated" in out:
        nu = out["nucleated"]
        L.append(f"Nucleated assembly from {nu['nucleus']}: {_fmt(nu['allowed_binding_orders'])} of "
                 f"{_fmt(nu['conceivable_binding_orders'])} conceivable binding orders are allowed")
        if "effective_number_of_orders_with_abundance" in nu:
            L.append(f"  with abundances: effective number of orders {_fmt(nu['effective_number_of_orders_with_abundance'])}")
    mo = out["modular"]
    if "assembly_trees" in mo:
        L.append(f"Modular assembly: {_fmt(mo['assembly_trees'])} assembly trees; {_fmt(mo['allowed_subcomplexes'])} allowed subcomplexes")
        if "log_Z_with_scores" in mo:
            L.append(f"  with interface scores: log Z = {mo['log_Z_with_scores']:.4f}, effective number of trees "
                     f"{_fmt(mo['effective_number_of_trees_with_scores'])}")
    if "note" in mo: L.append("  Note: " + mo["note"])
    if "modules" in out:
        mo = out["modules"]
        L.append(f"Accepted modules as units ({len(mo['modules'])} modules, {mo['units']} units, {mo['interfaces_between_units']} interfaces between units, "
                 f"{mo['independent_loops_of_the_unit_network']} independent loops):")
        for r in mo["modules"]:
            L.append(f"  [{' + '.join(r['subunits'])}]: {_fmt(r['trees_inside'])} trees inside" + (f"  (cannot form: {r['cannot_form_because']})" if "cannot_form_because" in r else ""))
        L.append(f"  trees of the network of units: {_fmt(mo['trees_of_the_unit_network'])}")
        line = f"  trees in which every module is built as a block: {_fmt(mo['trees_with_every_module_built_as_a_block'])}"
        if mo.get("share_of_all_trees") is not None: line += f" ({mo['share_of_all_trees']:.3g} of all trees"; line += (f"; probability with scores {mo['probability_with_scores']:.3g})" if "probability_with_scores" in mo else ")")
        L.append(line)
        if mo.get("log_Z_with_scores") is not None: L.append(f"  with interface scores: log Z = {mo['log_Z_with_scores']:.4f}")
        if mo.get("last_join"):
            L.append("  last join, given the modules (most likely first):")
            for r in mo["last_join"][:5]:
                small, big = sorted((r["part_1"], r["part_2"]), key=len)
                p = r.get("probability_with_scores", r["share_of_trees"])
                L.append(f"    {p:.3f}  [{'; '.join(small)}] joins the rest" + (f"  (share of trees {r['share_of_trees']:.3f})" if "probability_with_scores" in r else ""))
    for r in out.get("intermediates", ()):
        L.append("Intermediate " + " + ".join(r["subunits"]))
        for mode in ("nucleated", "modular"):
            if mode not in r: continue
            d = r[mode]; k = d.get("orders_through_it", d.get("trees_containing_it"))
            line = f"  {mode}: on {_fmt(k)} of {_fmt(d['of'])} (support {d['support']:.3f})"
            for key, lab in (("support_with_abundance", "with abundances"), ("support_with_scores", "with scores")):
                if key in d: line += f"; {lab} {d[key]:.3f}"
            L.append(line)
            if "excluded_because" in d: L.append(f"    excluded because {d['excluded_because']}")
    if "each_interface_removed" in out:
        L.append("Each interface removed in turn:")
        for row in out["each_interface_removed"]:
            bits = []
            if "allowed_binding_orders" in row: bits.append(f"{_fmt(row['allowed_binding_orders'])} binding orders")
            if "assembly_trees" in row: bits.append(f"{_fmt(row['assembly_trees'])} trees")
            L.append(f"  {row['interface'][0]} - {row['interface'][1]}: " + ", ".join(bits) +
                     ("" if row["complete_complex_still_forms"] else "  (the complete complex no longer forms)"))
    if "sensitivity" in out:
        v = out["sensitivity"]; g = v["grid"]; last = len(g) - 1
        L.append("Sensitivity to the interface scores. Experimental interfaces may be off by a fraction gamma, computational-only ones by rho:")
        L.append("  computational-only: " + ("; ".join(f"{x} - {y}" for x, y in v["computational_interfaces"]) or "none"))
        for r in v["intermediates"]:
            nm = "[" + " + ".join(r["subunits"]) + "]"
            L.append(f"  support of {nm}: {r['support_with_scores']:.3f} at the declared scores; {r['lower'][0][last]:.3f} to {r['upper'][0][last]:.3f} "
                     f"when computational-only scores are off by up to {g[last]:.0%}; {r['lower'][last][0]:.3f} to {r['upper'][last][0]:.3f} when experimental scores are")
        if "comparison" in v:
            c = v["comparison"]; a_, b_ = "[" + " + ".join(c["better"]) + "]", "[" + " + ".join(c["than"]) + "]"
            L.append(f"  {a_} is better supported than {b_} (by {c['difference_at_declared_scores']:.3f}). This holds for every score in the range up to:")
            L.append("    " + "  ".join(f"rho {h['rho']:.1f}: gamma " + ("-" if h["largest_gamma"] is None else f"{h['largest_gamma']:.1f}") for h in c["holds_up_to"]))
        L.append(f"  Bounds were searched at {v['search']}.")
    if "symmetry" in out:
        v = out["symmetry"]
        L.append(f"Symmetry: {v['symmetries']} symmetr{'ies' if v['symmetries'] != 1 else 'y'} of the model (the identity included)"
                 + (", equivalent subunits: " + "; ".join(" = ".join(o) for o in v["equivalent_subunits"]) if v["equivalent_subunits"] else ""))
        for s_ in v.get("symmetry_list", [])[1:]: L.append(f"    {s_}")
        if v["assembly_trees"]:
            L.append(f"  assembly trees: {_fmt(v['assembly_trees'])}; up to symmetry: {_fmt(v['trees_up_to_symmetry'])}  (reduction {v['reduction']:.2f}-fold)")
        L.append("  classes of equivalent subcomplexes (any copy = share of trees with at least one copy, the value an experiment sees):")
        for r in v["classes"]:
            nm = "[" + " + ".join(r["subunits"]) + "]"; k = len(r["copies"])
            cp = "" if k == 1 else "  (" + ", ".join("+".join(c) for c in r["copies"]) + ")"
            ws = f"; with scores {r['support_one_copy_with_scores']:.3f} and {r['support_any_copy_with_scores']:.3f}" if "support_any_copy_with_scores" in r else ""
            L.append(f"    {nm}: {k} cop{'ies' if k != 1 else 'y'}{cp}: one copy {r['support_one_copy']:.3f}, any copy {r['support_any_copy']:.3f}{ws}")
        if "departure_from_symmetry" in v:
            dv = v["departure_from_symmetry"]
            L.append(f"  the copies are not exactly alike: scores of interfaces treated as the same differ by up to {dv['largest_relative_difference_of_scores']:.1%} "
                     f"({dv['interfaces'][0]}: {_fmt(dv['scores'][0])}; {dv['interfaces'][1]}: {_fmt(dv['scores'][1])}); descriptions of equivalent subunits by up to {dv['largest_difference_of_descriptions']:.1%}")
        L.append("  These are the symmetries of the declared model; declare interface classes if they exceed those of the structure.")
    if "suggested_same" in out:
        v = out["suggested_same"]; known = v["proteins_known"]
        L.append((f"Copies of one protein with the same interface pattern" if known else "Subunits in positions that look alike") + f" (descriptions within {v['tolerance']:.0%}):")
        if not v["groups"]: L.append("  none at this tolerance")
        for r in v["groups"]:
            nx = r["smallest_difference_to_another_subunit"]
            L.append(f"  {' + '.join(r['subunits'])}" + (f"  ({r['protein']})" if known else "") + f": differ by at most {r['largest_difference_within']:.1%}"
                     + (f"; nearest other subunit at {nx:.1%}" if nx is not None else ""))
        for r in v.get("copies_in_different_surroundings", []):
            L.append(f"  copies of {r['protein']} in different surroundings: " + " / ".join("+".join(g) for g in r["groups"]) + f"  (they differ by at least {r['smallest_difference_between_groups']:.1%})")
        if known and v["groups"]: L.append("  to analyse them as copies:  " + " ".join(f'--same "{g}"' for g in v["same_argument"]))
        L.append("  " + v["note"])
    if "comparison" in out:
        v = out["comparison"]
        L.append(f"Comparison with {v['other']}  ({v['subunits'][0]} and {v['subunits'][1]} subunits, {v['interfaces'][0]} and {v['interfaces'][1]} interfaces):")
        L.append(f"  Weisfeiler-Lehman distance: {v['distance']:.3f}; relative: {v['relative_distance']:.3f}  (0 = the refinement cannot tell the two interface patterns apart; {v['levels']} levels)")
        show = v["matched"] if len(v["matched"]) <= 12 else v["matched"][:6] + v["matched"][-6:]
        L.append("  for each subunit, the subunit of the other complex with the most alike surroundings" + (" (six most and six least alike)" if len(v["matched"]) > 12 else "") + ":")
        for r in show: L.append(f"    {r['subunit']}  ~  {r['partner']}   difference {r['difference']:.3f}")
        if "by_name" in v:
            n = v["by_name"]
            L.append(f"  The two tables share {n['shared_subunits']} subunit names; compared by name:")
            L.append(f"    interfaces in both: {n['interfaces_in_both']}; only here: " + ("; ".join(n["interfaces_only_in_this"]) or "none") + "; only in the other: " + ("; ".join(n["interfaces_only_in_the_other"]) or "none"))
            if n["only_in_this"] or n["only_in_the_other"]:
                L.append("    subunits only here: " + (", ".join(n["only_in_this"]) or "none") + "; only in the other: " + (", ".join(n["only_in_the_other"]) or "none"))
            L.append("    surroundings change most for: " + "; ".join(f"{r['subunit']} ({r['difference']:.2f})" for r in n["change_of_surroundings"][:5]))
            L.append(f"    {n['matched_to_themselves']} of {n['shared_subunits']} subunits have their most alike partner in themselves ({n['share_of_the_matching_on_the_same_name']:.0%} of the matching)")
            if "intermediates" in n:
                q = n["intermediates"]
                L.append(f"    intermediates possible in both: {q['possible_in_both']}; only here: {q['possible_only_here']}; only in the other: {q['possible_only_in_the_other']}. Largest changes of exact support:")
                for r in q["largest_changes_of_support"]:
                    L.append(f"      [{' + '.join(r['subunits'])}]: {r['support_here']:.3f} here, {r['support_in_the_other']:.3f} in the other")
        L.append("  The distance is that of Chen et al. (2022). A distance of 0 means that the refinement cannot tell the two apart, which does not prove them the same.")
    if "size_rule" in out:
        v = out["size_rule"]; g = lambda names: " + ".join(names)
        L.append(f"Size rule ({v['rule']}; sizes within {v['tolerance']:g} of the largest taken as equal): "
                 + ("one assembly order" if v["unique"] else f"{v['trees']} assembly orders of equal sizes; the first is shown"))
        for j in v["joins"]: L.append(f"  step {j['step']}: ({g(j['part_1'])}) joins ({g(j['part_2'])}), size {j['size']:.6g}")
        if v["subcomplexes"]:
            L.append("  subcomplexes of the rule, and the share of all assembly trees that contain each:")
            for r in v["subcomplexes"]:
                x = r.get("support_with_scores", r.get("support"))
                L.append("    " + g(r["subunits"]) + (f"  {x:.3f}" if x is not None else "") + ("" if v["unique"] else f"  (in {r['share_of_rule_trees']:.2f} of the rule's orders)"))
        for k in ("note_trees", "note", "note_rules"):
            if k in v: L.append("  Note: " + v[k])
    if "assembly_score" in out:
        v = out["assembly_score"]
        L.append(f"Assembly score against {v['of']} observed subcomplex{'es' if v['of'] != 1 else ''}: {v['score']:.3f}  ({v['allowed']} of {v['of']} allowed by the model)")
        for r in v["observed"]:
            nm = "[" + " + ".join(r["subunits"]) + "]"
            if r["support"] == 0: L.append(f"  {nm}: not allowed, because {r['excluded_because']}")
            else:
                sv = r.get("support_with_scores", r["support"])
                L.append(f"  {nm}: support {sv:.3f}, at least as high as {r['percentile']:.0%} of the {r['subcomplexes_of_this_size']} subcomplexes of {len(r['subunits'])} subunits")
        L.append("  1 = every observed subcomplex is the best supported of its size; 0 = none can form. No reference structure is used.")
        L.append("  The score responds to interfaces that are misplaced or missing; interface scores complement it for surplus interfaces.")
    if "candidates" in out:
        L.append("Candidate models ranked by assembly score:")
        for r in out["candidates"]:
            L.append(f"  {r['rank']:>2}  {r['score']:.3f}  {r['allowed']}/{r['of']} allowed  {r['candidate']}  ({r['interfaces']} interfaces, {_fmt(r['assembly_trees'])} trees)"
                     + ("  not allowed: " + "; ".join(f"[{x}]" for x in r["not_allowed"]) if r["not_allowed"] else ""))
    if "bottlenecks" in out:
        b = out["bottlenecks"]; s = out["summary"]["subunits"]
        every = out["bottlenecks"].get("all_subunits")
        def grp(names):
            rest = [x for x in (every or []) if x not in set(names)]
            return "[all but " + " + ".join(rest) + "]" if every and 0 < len(rest) < len(names) else "[" + " + ".join(names) + "]"
        L.append("Bottlenecks of the accepted model:")
        L.append("  1 needed by every pathway. Interfaces: " + ("; ".join(f"{x} - {y}" for x, y in b["indispensable_interfaces"]) or "none (every interface can be replaced by others)"))
        L.append("    subunits that hold the network together: " + (", ".join(b["connecting_subunits"]) or "none"))
        if "note" in b: L.append("    Note: " + b["note"])
        if "best_supported_by_size" in b:
            key = "support_with_scores" if "support_with_scores" in (b["best_supported_by_size"] or [{}])[0] else "support"
            L.append("  2 intermediates. Obligatory (on every pathway): " + ("; ".join(grp(p["subunits"]) for p in b["obligatory_intermediates"]) or "none"))
            if "most_shared_intermediate" in b:
                p = b["most_shared_intermediate"]
                L.append(f"    most shared intermediate: {grp(p['subunits'])}, {p['size']} of {s} subunits, is on {p[key]:.3f} of the pathways")
            L.append("    best-supported subcomplex of each size: " + "  ".join(f"{p['size']}:{p[key]:.3f}" for p in b["best_supported_by_size"]))
            lj = b["last_join"]
            L.append(f"  3 last join: {lj['possible_last_joins']} possible, effective number {lj['effective_number']:.3g}; "
                     f"a single subunit is added last on {lj['adds_one_subunit']:.3f} of the pathways. Most likely:")
            for r in lj["most_likely"]:
                small = min((r["part_1"], r["part_2"]), key=len)
                L.append(f"    {r.get('probability_with_scores', r['share_of_trees']):.3f}  {grp(small)} joins the rest")
        if "note_exact" in b: L.append("  Note: " + b["note_exact"])
        L.append("  These are bottlenecks of the interface network; the rate-limiting step in the cell also depends on rates and supply.")
    if "descriptor_shapley" in out:
        e = out["descriptor_shapley"]
        if "note" in e:
            L.append("What each descriptor contributes: " + e["note"])
        else:
            L.append("What each descriptor of an interface contributes to the support of the subcomplexes seen in")
            L.append("  experiments, over all %d subsets of the %d columns (mean log support %.4f unweighted, %.4f with"
                     % (e["models_evaluated"], len(e["descriptors"]), e["unweighted_mean_log_support"],
                        e["all_descriptors_mean_log_support"]))
            L.append("  all of them, a gain of %+.4f):" % e["gain_of_all_descriptors"])
            for x in e["descriptors"]:
                L.append("  %+.4f  %s" % (x["shapley"], x["descriptor"]))
            L.append("  The values add up to the gain%s. A negative value means the observed subcomplexes are better"
                     % ("" if e["adds_up"] else " (they do not: this is a fault)"))
            L.append("  supported without that descriptor. The values describe this complex, not descriptors in general.")
    if "evidence_shapley" in out:
        e = out["evidence_shapley"]
        if "note" in e:
            L.append("Support divided between the interfaces: " + e["note"])
        else:
            for r in e["subcomplexes"]:
                L.append("Support of [" + " + ".join(r["subunits"]) + f"] = {r['support']:.4f}, divided between the "
                         f"{e['interfaces']} interfaces over all {e['models_evaluated']} subsets of them:")
                for x in r["interfaces"]:
                    L.append("  %+.4f  %s - %s" % (x["shapley"], x["interface"][0], x["interface"][1]))
                L.append("  The values add up to the support%s. A subset of interfaces from which the complete complex"
                         % ("" if r["adds_up"] else " (they do not: this is a fault)"))
                L.append("  cannot form counts as zero, so an interface is credited both for the pathways it opens and")
                L.append("  for holding the complex together; a negative value means it opens pathways that avoid the")
                L.append("  subcomplex.")
    if "reliability" in out:
        r = out["reliability"]
        if "note" in r:
            L.append("Reliability of an approximate answer: " + r["note"])
        else:
            L.append(f"Reliability of an approximate answer around each subunit (algebraic connectivity {r['algebraic_connectivity']:.3f}):")
            L.append("  rank  subunit               interfaces  from the cut  connectivity without it")
            for x in r["subunits"]:
                L.append("  %4d  %-20s %10d %13.4f %24.4f"
                         % (x["rank"], x["subunit"], x["interfaces"], x["distance_from_cut"], x["connectivity_without"]))
            L.append("  Rank 1 is where an approximate answer is least sound: peripheral subunits, with few interfaces, far from")
            L.append("  the weakest cut of the network, whose removal leaves it as well connected. This reads the interface network")
            L.append("  only; it does not say whether the accepted model is right.")
    L.append("Counts are exact for the accepted model; they are not measured frequencies in the cell.")
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="pcjigsaw-analyse", description=(
        "Exact analysis of your own complex: allowed binding orders (nucleated assembly) and assembly trees (modular "
        "assembly), the support of intermediates, why an intermediate is excluded, and the effect of removing a subunit "
        "or an interface."))
    ap.add_argument("interactions", help="CSV with one interface per row (output of pcjigsaw-extract, or any table with two name columns)")
    ap.add_argument("--proteins", help="optional CSV with a 'name' column, to fix the list of subunits")
    ap.add_argument("--columns", nargs=2, default=("protein_a", "protein_b"), metavar=("A", "B"), help="name columns (default: protein_a protein_b)")
    ap.add_argument("--nucleus", help="subunit from which nucleated assembly starts")
    ap.add_argument("--dependency", action="append", default=[], metavar="A>B", help="binding dependency: A must be bound before B (repeat). "
                    "'A|C>B': at least one of A, C must be bound before B, for copies of one protein or alternative partners")
    ap.add_argument("--competition", action="append", default=[], metavar="A|B", help="A and B cannot be in the same complex (repeat). 'A|B|C': at most one of them")
    ap.add_argument("--intermediate", action="append", default=[], metavar="A+B+C", help="subcomplex whose support is wanted (repeat)")
    ap.add_argument("--unavailable", action="append", default=[], metavar="A", help="subunit removed (repeat): what can still form")
    ap.add_argument("--module", action="append", default=[], metavar="A+B+C", help="accepted module, built as a block and then treated as one unit (repeat); "
                    "with modules, complexes of more than 22 subunits can be analysed when at most 22 units remain")
    ap.add_argument("--remove-each-interface", action="store_true", help="recompute with each interface removed in turn")
    ap.add_argument("--sensitivity", action="store_true", help="how far the supports of the --intermediate subcomplexes (and the order of the "
                    "first two) hold when interface scores are uncertain, separately for experimental and computational-only interfaces")
    ap.add_argument("--computational", action="append", default=[], metavar="A+B", help="interface supported by computation only (repeat)")
    ap.add_argument("--evidence-column", help="column of the interactions table; interfaces whose value starts with 'comp' or 'pred' are computational-only")
    ap.add_argument("--sensitivity-steps", type=int, default=6, help="grid points from 0 to 1 for rho and gamma (default 6)")
    ap.add_argument("--descriptor-column", action="append", default=[], metavar="COL", help="additional output: "
                    "with --observed, what this column of the interface table contributes to the support of the "
                    "subcomplexes seen in experiments, as a Shapley value over every subset of the named columns "
                    "(repeat for each descriptor)")
    ap.add_argument("--evidence-shapley", action="store_true", help="additional output: with --intermediate, "
                    "divide the support of the named subcomplex between the interfaces, by evaluating every subset of "
                    "them (Shapley values). A set from which the complete complex cannot form counts as zero support")
    ap.add_argument("--shapley-limit", type=int, default=14, metavar="N", help="with --evidence-shapley: refuse a "
                    "model with more than N interfaces, since every subset is evaluated (default 14)")
    ap.add_argument("--reliability", action="store_true", help="additional output: for each subunit, how far an approximate answer "
                    "can be trusted around it, from the interface network alone (no exact calculation, no sampler). Useful above the "
                    "size the exact calculation reaches")
    ap.add_argument("--bottlenecks", action="store_true", help="report (1) interfaces and subunits that every pathway needs, (2) the best-supported "
                    "subcomplex of each size and any obligatory intermediate, (3) the last join")
    ap.add_argument("--same", action="append", default=[], metavar="A+C", help="identical subunits (repeat for each kind): gives the symmetries of the "
                    "model, the number of assembly trees up to symmetry, and the support of classes of equivalent subcomplexes")
    ap.add_argument("--interface-class-column", metavar="COL", help="with --same: column of the interactions table that names the kind of each "
                    "interface; only interfaces of the same kind are exchanged by a symmetry (default: same subunit types and similar scores)")
    ap.add_argument("--symmetry-tolerance", type=float, default=0.15, metavar="T", help="with --same and --score-column: interfaces between the same "
                    "types of subunit are of one kind when their scores differ by at most this fraction (default 0.15)")
    ap.add_argument("--suggest-same", action="store_true", help="propose the groups for --same: subunits with the same interface pattern "
                    "(Weisfeiler-Lehman refinement), with how far each group is from exact equivalence; with --proteins, copies of one protein only")
    ap.add_argument("--same-tolerance", type=float, default=0.05, metavar="T", help="with --suggest-same: largest relative difference between the "
                    "descriptions of two subunits of one group (default 0.05)")
    ap.add_argument("--kind-column", default="description", metavar="COL", help="with --suggest-same: column of --proteins that names the protein of "
                    "each subunit, so that only copies of one protein are grouped (default: description, as written by pcjigsaw-extract)")
    ap.add_argument("--compare", metavar="CSV", help="interface table to compare with: the Weisfeiler-Lehman distance between the two interface "
                    "patterns (the complexes may have other subunits: another species, a paralogous complex), and, when the two tables name "
                    "the same subunits (two models of one complex), the comparison subunit by subunit and of the exact supports")
    ap.add_argument("--compare-depth", type=int, default=None, metavar="K", help="with --compare: levels of the Weisfeiler-Lehman distance "
                    "(default: until it stops growing, at most the two numbers of subunits together and at most 40)")
    ap.add_argument("--observed", action="append", default=[], metavar="A+B+C", help="subcomplex observed in experiments (repeat): gives the assembly score "
                    "of the model, a score for a predicted complex that needs no reference structure")
    ap.add_argument("--candidate", action="append", default=[], metavar="CSV", help="another interface table of the same complex (repeat): the candidates "
                    "are ranked by assembly score against the --observed subcomplexes")
    ap.add_argument("--score-column", help="column with a positive interface score (e.g. atom_pairs, n_interface_res) for the join weighting of the manuscript")
    ap.add_argument("--score-scale", type=float, default=1.0, help="multiplier of the standardised scores (default 1)")
    ap.add_argument("--join-weight", choices=JOIN_WEIGHTS, default="interfaces", help="how the scores of the interfaces crossing a join give its weight: "
                    "interfaces (default) = their mean times log(1 + their number); time = their sum divided by the time of the join, "
                    "the number of joins after which the new subcomplex is complete, so that early joins count more")
    ap.add_argument("--size-rule", choices=SIZE_RULES, help="also give the assembly order that the size of the interfaces predicts: 'pairwise' takes "
                    "the interfaces in descending order of size; 'subcomplex' joins at each step the two subcomplexes with the largest total "
                    "interface between them.  Needs --score-column (buried_surface from pcjigsaw-contacts --buried-surface, or atom_pairs)")
    ap.add_argument("--size-tolerance", type=float, default=0.02, metavar="T", help="with --size-rule: sizes within this fraction of the largest are taken "
                    "as equal (default 0.02)")
    ap.add_argument("--abundance-column", help="column of --proteins with a positive abundance, for nucleated assembly")
    ap.add_argument("--json", action="store_true", help="print the result as JSON")
    a = ap.parse_args(argv)
    try:
        model = read_model(a.interactions, a.proteins, tuple(a.columns), a.score_column,
                           _dependencies(a.dependency), _competitions(a.competition), a.abundance_column)
        model.join_weight = a.join_weight
        inter = [[x.strip() for x in s.split("+")] for s in a.intermediate]
        mods = [[x.strip() for x in s.split("+")] for s in a.module]
        out = analyse(model, a.nucleus, inter, a.remove_each_interface, a.unavailable, a.score_scale, mods, a.bottlenecks)
        if a.reliability: out["reliability"] = reliability(model)
        if a.descriptor_column:
            cols = {}
            with open(a.interactions, newline="") as fh:
                for row in csv.DictReader(fh):
                    if (row.get("status") or "").strip().lower() == "refused": continue
                    key = frozenset((row[a.columns[0]].strip(), row[a.columns[1]].strip()))
                    for c in a.descriptor_column:
                        if c not in row: raise ValueError("unknown column: %r" % c)
                        try: cols.setdefault(c, {})[key] = float(row[c])
                        except (TypeError, ValueError): pass
            missing = [c for c in a.descriptor_column if len(cols.get(c, {})) < len(model.interfaces)]
            if missing: raise ValueError("column(s) without a number on every interface: %s" % ", ".join(missing))
            out["descriptor_shapley"] = descriptor_shapley(model, cols, [x.split("+") for x in a.observed],
                                                           a.score_scale)
        if a.evidence_shapley:
            out["evidence_shapley"] = evidence_shapley(model, inter, a.score_scale, a.shapley_limit)
        if a.sensitivity:
            comp = [tuple(x.strip() for x in s.split("+")) for s in a.computational]
            if a.evidence_column:
                with open(a.interactions, newline="") as fh:
                    for r in csv.DictReader(fh):
                        if str(r.get(a.evidence_column, "")).strip().lower().startswith(("comp", "pred")):
                            comp.append((r[a.columns[0]].strip(), r[a.columns[1]].strip()))
            out["sensitivity"] = sensitivity(model, comp, inter, a.sensitivity_steps, a.score_scale)
        if a.interface_class_column and not a.same: raise ValueError("--interface-class-column needs --same")
        if a.same:
            cls = None
            if a.interface_class_column:
                cls = {}
                with open(a.interactions, newline="") as fh:
                    rd = csv.DictReader(fh)
                    if a.interface_class_column not in (rd.fieldnames or ()): raise ValueError(f"column {a.interface_class_column!r} not found in {a.interactions}")
                    for r in rd:
                        x, y = r[a.columns[0]].strip(), r[a.columns[1]].strip()
                        if x and y: cls[frozenset((x, y))] = r[a.interface_class_column].strip()
            subs = [[x.strip() for x in s.split("+")] for s in list(a.intermediate) + list(a.observed)]
            out["symmetry"] = symmetry(model, [[x.strip() for x in s.split("+")] for s in a.same], cls, a.symmetry_tolerance, subs, a.score_scale)
        if a.suggest_same:
            kinds = None
            if a.proteins:
                with open(a.proteins, newline="") as fh:
                    rd = csv.DictReader(fh)
                    if a.kind_column in (rd.fieldnames or ()): kinds = {(r.get("name") or "").strip(): (r.get(a.kind_column) or "").strip() or None for r in rd}
                    elif a.kind_column != "description": raise ValueError(f"column {a.kind_column!r} not found in {a.proteins}")
            out["suggested_same"] = suggest_same(model, a.same_tolerance, kinds=kinds)
        if a.compare:
            other = read_model(a.compare, None, tuple(a.columns), a.score_column); other.join_weight = a.join_weight
            out["comparison"] = dict(other=a.compare, **compare_complexes(model, other, a.compare_depth, a.score_scale))
        if a.size_rule: out["size_rule"] = size_rule(model, a.size_rule, a.size_tolerance, a.score_scale)
        if a.candidate and not a.observed: raise ValueError("--candidate needs at least one --observed subcomplex")
        if a.observed:
            obs = [[x.strip() for x in s.split("+")] for s in a.observed]
            out["assembly_score"] = assembly_score(model, obs, a.score_scale)
            if a.candidate:
                models = {a.interactions: model}
                for f in a.candidate:
                    if f in models: raise ValueError(f"the candidate {f} is given twice")
                    models[f] = read_model(f, a.proteins, tuple(a.columns), a.score_column, _dependencies(a.dependency),
                                           _competitions(a.competition), a.abundance_column); models[f].join_weight = a.join_weight
                out["candidates"] = rank_candidates(models, obs, a.score_scale)
    except (ValueError, OSError) as e:
        print(f"pcjigsaw-analyse: {e}", file=sys.stderr); return 2
    print(json.dumps(out, indent=2) if a.json else report(out, a.interactions))
    return 0


if __name__ == "__main__":
    sys.exit(main())
