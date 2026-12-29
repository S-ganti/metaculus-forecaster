"""Forecast maps: many linked yes/no forecasts, one coherent joint distribution.

Nodes carry a forecast. Arrows carry an odds ratio: how much the parent coming true
multiplies the ODDS of the child (>1 the "+" arrows, <1 the "-" arrows).

    logit P(child | parents) = intercept + sum( ln(odds_ratio) for each parent that is YES )

The intercept is SOLVED so that the child's overall probability equals the forecast written
on it. So the map never overrides your forecasts at rest; it says what must change when one
of them does. A node with no forecast can instead give p_if_none (its chance when every
parent is NO), and then the map computes it.

Exact inference by enumerating the joint, so up to MAX_NODES nodes. No cycles: a feedback
loop needs time, and belongs in cascade.py.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np

from .core import expit, logit

MAX_NODES = 18
STRENGTH = {"weak": 1.5, "moderate": 3.0, "strong": 8.0, "decisive": 25.0}


@dataclass
class Node:
    id: str
    title: str = ""
    p: float | None = None            # forecast; leave None and give p_if_none to derive it
    p_if_none: float | None = None
    sd: float = 0.5                   # your uncertainty about p, in log-odds
    question: str = ""
    note: str = ""
    source: str = ""
    observed: bool | None = None      # set once it resolves


@dataclass
class Edge:
    src: str
    dst: str
    odds_ratio: float
    sd: float = 0.4                   # uncertainty about ln(odds_ratio)
    why: str = ""
    p_if_yes: float | None = None     # optional elicited pair; used for the coherence audit
    p_if_no: float | None = None


@dataclass
class ForecastMap:
    nodes: list[Node]
    edges: list[Edge]
    target: str
    title: str = ""
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        ids = [n.id for n in self.nodes]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate node id")
        if len(ids) > MAX_NODES:
            raise ValueError(f"{len(ids)} nodes; exact inference stops at {MAX_NODES}. Split the map.")
        for e in self.edges:
            if e.src not in ids or e.dst not in ids:
                raise ValueError(f"edge {e.src}->{e.dst} names an unknown node")
            if e.odds_ratio <= 0:
                raise ValueError("odds_ratio must be > 0 (use <1 for a negative link)")
        if self.target not in ids:
            raise ValueError("unknown target")
        # topological order
        order, left = [], {i: {e.src for e in self.edges if e.dst == i} for i in ids}
        while left:
            ready = [i for i in left if not left[i] - set(order)]
            if not ready:
                raise ValueError(f"cycle among {sorted(left)}: put feedback loops in cascade.py")
            order += ready
            for i in ready:
                del left[i]
        by = {n.id: n for n in self.nodes}
        self.nodes = [by[i] for i in order]
        self.ix = {i: k for k, i in enumerate(order)}
        for n in self.nodes:
            if (n.p is None) == (n.p_if_none is None):
                raise ValueError(f"{n.id}: give exactly one of p or p_if_none")
        n = len(order)
        self.states = ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1).astype(bool)

    # ---- the joint ----
    def cpts(self, p=None, beta=None):
        """[(intercept, parent columns, ln odds ratios)] in node order."""
        p = [n.p for n in self.nodes] if p is None else p
        beta = [np.log(e.odds_ratio) for e in self.edges] if beta is None else beta
        joint, out = np.ones(1), []          # joint over the nodes processed so far
        for k, nd in enumerate(self.nodes):
            pe = [(self.ix[e.src], b) for e, b in zip(self.edges, beta) if e.dst == nd.id]
            pull = np.zeros(2 ** k)
            for j, b in pe:
                pull += b * self.states[:2 ** k, j]
            if nd.p is None:
                a = float(logit(nd.p_if_none))
            else:
                lo, hi = -40., 40.
                for _ in range(60):
                    a = (lo + hi) / 2
                    lo, hi = (a, hi) if joint @ expit(a + pull) < p[k] else (lo, a)
            q = expit(a + pull)
            joint = np.concatenate([joint * (1 - q), joint * q])
            out.append((a, pe))
        return out, joint

    def joint(self, see=None, do=None, cpts=None):
        """see: learned facts (information flows both ways). do: forced (arrows into it are cut)."""
        see = {**{n.id: n.observed for n in self.nodes if n.observed is not None}, **(see or {})}
        do = do or {}
        cp = cpts or self.cpts()[0]
        J = np.ones(1)
        for k, nd in enumerate(self.nodes):
            a, pe = cp[k]
            if nd.id in do:
                q = np.full(2 ** k, float(do[nd.id]))
            else:
                q = expit(a + sum((b * self.states[:2 ** k, j] for j, b in pe), np.zeros(2 ** k)))
            J = np.concatenate([J * (1 - q), J * q])
        for i, v in see.items():
            if i not in do:
                J = J * (self.states[:, self.ix[i]] == v)
        if J.sum() < 1e-12:
            raise ValueError("those facts contradict each other under this map")
        return J / J.sum()

    def marginals(self, see=None, do=None, cpts=None):
        J = self.joint(see, do, cpts)
        return {n.id: float(J @ self.states[:, k]) for k, n in enumerate(self.nodes)}

    # ---- questions you ask a map ----
    def target_range(self, n=400, seed=0):
        """5-95% range of the target when forecasts and link strengths are resampled.
        A target with its own forecast is re-derived from its drivers' uncertainty."""
        rng, out = np.random.default_rng(seed), []
        base = [c[0] for c in self.cpts()[0]]
        for _ in range(n):
            cp = []
            for k, nd in enumerate(self.nodes):
                pe = [(self.ix[e.src], np.log(e.odds_ratio) + e.sd * rng.standard_normal())
                      for e in self.edges if e.dst == nd.id]
                cp.append((base[k] + nd.sd * rng.standard_normal(), pe))
            out.append(self.marginals(cpts=cp)[self.target])
        return tuple(np.quantile(out, [.05, .95]))

    def rank_drivers(self):
        """For each other node: target if YES / if NO, and value of information in bits.

        VoI is how much uncertainty about the target disappears, on average, once you learn
        this node. It is high only if the node both matters AND is itself uncertain."""
        H = lambda p: 0. if p <= 0 or p >= 1 else -(p * np.log2(p) + (1 - p) * np.log2(1 - p))
        cp, now = self.cpts()[0], self.marginals()
        t, rows = now[self.target], []
        for nd in self.nodes:
            if nd.id == self.target or nd.observed is not None or not 1e-9 < now[nd.id] < 1 - 1e-9:
                continue
            y, n = (self.marginals({nd.id: v}, cpts=cp)[self.target] for v in (True, False))
            fy, fn = (self.marginals(do={nd.id: v}, cpts=cp)[self.target] for v in (True, False))
            p = now[nd.id]
            rows.append(dict(id=nd.id, p=p, if_yes=y, if_no=n, force_yes=fy, force_no=fn,
                             bits=H(t) - p * H(y) - (1 - p) * H(n)))
        return sorted(rows, key=lambda r: -r["bits"])

    def tail_scenarios(self, max_p=0.10):
        """Unlikely single events ranked by how far they would move the target: the
        'low chance, big consequence' list that a probability-weighted ranking hides."""
        t, out = self.marginals()[self.target], []
        for r in self.rank_drivers():
            for v, pv, tv in ((True, r["p"], r["if_yes"]), (False, 1 - r["p"], r["if_no"])):
                if pv <= max_p:
                    out.append(dict(id=r["id"], value=v, chance=pv, target=tv, move=tv - t))
        return sorted(out, key=lambda r: -abs(r["move"]))

    def audit(self):
        """Contradictions between forecasts and elicited conditionals.

        Law of total probability: P(B) must equal P(B|A)P(A) + P(B|not A)P(not A)."""
        m, out = self.marginals(), []
        for e in self.edges:
            if e.p_if_yes is None or e.p_if_no is None:
                continue
            implied = e.p_if_yes * m[e.src] + e.p_if_no * (1 - m[e.src])
            gap = implied - m[e.dst]
            or_ = np.exp(logit(e.p_if_yes) - logit(e.p_if_no))
            if abs(gap) > .02 or abs(np.log(or_ / e.odds_ratio)) > .7:
                out.append(f"{e.src} -> {e.dst}: conditionals imply {implied:.0%}, map says {m[e.dst]:.0%}; "
                           f"their odds ratio is {or_:.1f}, the arrow says {e.odds_ratio:.1f}")
        return out

    @classmethod
    def load(cls, path):
        d = json.loads(open(path, encoding="utf-8").read())
        edges = [Edge(**{**e, "odds_ratio": _or(e["odds_ratio"])}) for e in d["edges"]]
        return cls([Node(**{k: v for k, v in n.items() if k not in ("x", "y")}) for n in d["nodes"]], edges,
                   d["target"], d.get("title", ""), {**d.get("meta", {}), "pos": {n["id"]: (n.get("x"), n.get("y")) for n in d["nodes"]}})


def _or(v):
    """Accept 3.0, "strong" or "-strong"."""
    if isinstance(v, str):
        return 1 / STRENGTH[v[1:]] if v.startswith("-") else STRENGTH[v]
    return float(v)
