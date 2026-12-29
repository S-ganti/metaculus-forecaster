"""Cascades: how one failure raises the chance of the next, with delays and feedback loops.

This replaces the Scarcity Equilibrium ODE. It keeps the ideas (coupled domains, thresholds,
lags, reinforcing and balancing loops) but every number is something you can COUNT:

    chance per period of node i = 1 - exp( -rate_i * product( hazard_ratio_ji ^ on_j(t - lag) ) )

rate_i        k events over some exposure (engine.core.Rate)
hazard_ratio  how many times more often i happens while j is "on". >1 spreads, <1 dampens.
duration      mean periods a node stays on; None = it stays on
on_now        True if it is already on at the start (`on_for` = periods it has been on)

Every run draws its own rates and hazard ratios from their uncertainty, so the reported range
is parameter uncertainty and does NOT shrink when you add runs.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .core import Rate


@dataclass
class Stress:
    id: str
    rate: Rate
    duration: float | None = None
    on_now: bool = False
    on_for: int = 0


@dataclass
class Link:
    src: str
    dst: str
    hr: float                 # hazard ratio
    lag: int = 0              # periods before src's state is felt
    window: int = 0           # keeps acting this many periods after src ends
    sd: float = 0.4           # uncertainty about ln(hr)
    why: str = ""


@dataclass
class CascadeResult:
    ids: list
    by: dict                  # id -> P(on at some point by t), t = 1..T
    draws: dict               # id -> P by T, one per parameter draw
    order: list               # (id, mean first-on period among runs where it happens), earliest first

    def p(self, i, t=None):
        return float(self.by[i][-1 if t is None else t - 1])

    def range(self, i):
        return tuple(np.quantile(self.draws[i], [.05, .95]))


def simulate(nodes, links, T, n_params=300, n_paths=200, seed=0, force=None):
    """force: {id: True/False} holds a node on or off throughout (a what-if, not a forecast)."""
    rng, ids = np.random.default_rng(seed), [n.id for n in nodes]
    ix, N, M = {i: k for k, i in enumerate(ids)}, len(ids), n_params * n_paths
    force = {ix[i]: v for i, v in (force or {}).items()}
    for l in links:
        if l.hr <= 0 or l.src not in ix or l.dst not in ix:
            raise ValueError(f"bad link {l.src}->{l.dst}")
    P = lambda draw: np.repeat(draw, n_paths)                      # one parameter set per block of paths
    rate = np.stack([P(n.rate.draw(rng, n_params)) for n in nodes])
    lnhr = [P(np.log(l.hr) + l.sd * rng.standard_normal(n_params)) for l in links]
    back = max([l.lag + l.window for l in links], default=0) + 1
    on = np.zeros((back + T, N, M), bool)                          # history, then the simulated future
    for k, nd in enumerate(nodes):
        if force.get(k, nd.on_now):
            on[max(0, back - max(nd.on_for, 1)):back, k] = True
    first = np.full((N, M), np.inf)
    for t in range(back, back + T):
        for k, nd in enumerate(nodes):
            if k in force:
                on[t, k] = force[k]
            else:
                x = np.zeros(M)
                for l, b in zip(links, lnhr):
                    if ix[l.dst] == k:
                        s = t - 1 - l.lag
                        x += b * on[s - l.window:s + 1, ix[l.src]].any(0)
                start = rng.random(M) < 1 - np.exp(-rate[k] * np.exp(x))
                stay = np.ones(M, bool) if nd.duration is None else rng.random(M) < 1 - 1 / max(nd.duration, 1)
                on[t, k] = np.where(on[t - 1, k], stay, start)
            new = on[t, k] & np.isinf(first[k])
            first[k, new] = t - back + 1
    by = {i: np.array([(first[k] <= t).mean() for t in range(1, T + 1)]) for i, k in ix.items()}
    draws = {i: np.isfinite(first[k]).reshape(n_params, n_paths).mean(1) for i, k in ix.items()}
    order = sorted(((i, float(first[k][np.isfinite(first[k])].mean())) for i, k in ix.items()
                    if np.isfinite(first[k]).any() and k not in force), key=lambda z: z[1])
    return CascadeResult(ids, by, draws, order)


def loops(links):
    """Feedback loops: (path, 'reinforcing'|'balancing', product of hazard ratios, total delay)."""
    adj, out, seen = {}, [], set()
    for l in links:
        adj.setdefault(l.src, []).append(l)
    def walk(start, at, path, used):
        for l in adj.get(at, []):
            if l.dst == start:
                key = frozenset((u.src, u.dst) for u in used + [l])
                if key not in seen:
                    seen.add(key)
                    c = used + [l]
                    neg = sum(u.hr < 1 for u in c) % 2
                    out.append((path, "balancing" if neg else "reinforcing",
                                float(np.prod([u.hr for u in c])), sum(u.lag + 1 for u in c)))
            elif l.dst not in path:
                walk(start, l.dst, path + [l.dst], used + [l])
    for s in adj:
        walk(s, s, [s], [])
    return out


def hazard_ratio(k_on, exp_on, k_off, exp_off):
    """Hazard ratio and sd of its log from counted data (0.5 added to each count)."""
    r = np.log((k_on + .5) / exp_on) - np.log((k_off + .5) / exp_off)
    return float(np.exp(r)), float(np.sqrt(1 / (k_on + .5) + 1 / (k_off + .5)))
