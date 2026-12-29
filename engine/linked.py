"""Around one forecast: the other forecasts it hangs on, and how bad the extremes can get.

Neither changes the number. Linked forecasts say what would (network.py does the maths); tails say what a yes/no
answer leaves out: the size of the move."""
from __future__ import annotations

import numpy as np

from . import tails
from .network import STRENGTH, Edge, ForecastMap, Node

MAX = 10


def linked(items, title, p):
    """items: [{id, title, p, to: 'target' or another id, strength: weak..decisive, sign: 1 or -1}]"""
    L = [x for x in items if str(x.get("title", "")).strip()]
    if not L:
        return None
    if len(L) > MAX:
        raise ValueError(f"At most {MAX} linked forecasts.")
    ids = {x["id"] for x in L} | {"target"}
    N = [Node("target", title, p=float(p))]
    E = []
    for x in L:
        try:
            q = float(x["p"])
        except (TypeError, ValueError):
            raise ValueError(f"Give a chance for the linked forecast '{x['title'][:60]}'.")
        if not 0 < q < 1:
            raise ValueError(f"The chance of '{x['title'][:60]}' must be between 0% and 100%.")
        if x["strength"] not in STRENGTH or x.get("to", "target") not in ids or x["id"] == "target":
            raise ValueError(f"The link from '{x['title'][:60]}' is not filled in correctly.")
        r = STRENGTH[x["strength"]]
        N.append(Node(x["id"], x["title"], p=q))
        E.append(Edge(x["id"], x.get("to") or "target", r if int(x["sign"]) > 0 else 1 / r))
    try:
        m = ForecastMap(N, E, "target")
    except ValueError as e:
        raise ValueError("Linked forecasts cannot run in a circle. Use the scarcity network for feedback." if "cycle" in str(e) else str(e))
    rows = [{k: float(r[k]) if k != "id" else r[k] for k in ("id", "p", "if_yes", "if_no", "bits")} for r in m.rank_drivers()]
    return dict(rows=rows, surprises=[dict(id=t["id"], value=bool(t["value"]), chance=float(t["chance"]), target=float(t["target"])) for t in m.tail_scenarios() if abs(t["move"]) >= .01][:4],
                edges=[dict(src=e.src, dst=e.dst, odds=float(e.odds_ratio)) for e in E])


def extremes(values, positive):
    """The size of rare moves over about a week (or one step, for slow series), beyond the worst on record."""
    x = np.asarray(values, float)
    positive = positive and (x > 0).mean() >= .99
    if positive:
        x = x[x > 0]                                        # oil closed below zero on one day in 2020
    step = 5 if len(x) > 2000 else 1
    x = x[::-1][::step][::-1]
    if len(x) < 260:
        return None
    r = np.diff(np.log(x)) if positive else np.diff(x)
    out = {}
    for side, s in (("down", -1), ("up", 1)):
        t = tails.fit_tail(s * r)
        size = lambda v: float(np.expm1(s * v) if positive else s * v)
        b = tails.backtest_exceedances(s * r, .5, .01)
        out[side] = dict(in100=size(t.quantile(.01)), in1000=size(t.quantile(.001)), worst=size((s * r).max()), shape=t.xi, normal=size((s * r).mean() + r.std() * 3.0902),
                         beyond=size(t.shortfall(.01)) if t.xi < 1 else None, test=b)
    return dict(step=step, n=len(r), percent=bool(positive), **out)
