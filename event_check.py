"""Does the Scarcity Equilibrium step improve forecasts of EVENTS? Replays US economic and market events since the 1970s.

Every six months, using only what was published by then: will the event start within 12 months?
  base      how often it had happened up to that date (what the dashboard calls the base rate)
  network   base rate + Scarcity Equilibrium with the shipped starter network and measured states
  direct    base rate + a plain regression of past events on the same states, no network: is there anything in the states at all?
    python event_check.py           about a minute
Statistics are as revised today, not as first published, which flatters every method a little."""
import json, sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from datetime import date
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

import feeds, networks
from engine import scarcity
from engine.core import expit, log_loss, logit

H, LAG = 12, 2                                      # months ahead; months before a statistic is published
name = lambda m: f"{m // 12}-{m % 12 + 1:02d}-01"
IDS = "USREC UNRATE INDPRO GS10 BAA AAA WTISPLC UMCSENT NASDAQCOM PERMIT CPIAUCSL TB3MS".split()


def load():
    with ThreadPoolExecutor(3) as ex:
        got = dict(zip(IDS, ex.map(lambda s: feeds.data("FRED:" + s)[0], IDS)))
    lo, hi = 1950 * 12, max(int(z["dates"][-1][:4]) * 12 + int(z["dates"][-1][5:7]) for z in got.values())
    S = {}
    for k, z in got.items():
        if not z["values"]:
            sys.exit("FRED did not return " + k)
        a, last = np.full(hi - lo, np.nan), np.nan
        m = {int(d[:4]) * 12 + int(d[5:7]) - 1: v for d, v in zip(z["dates"], z["values"])}
        for t in range(lo, hi):
            a[t - lo] = m.get(t, np.nan)
        for t in range(1, len(a)):                   # carry short gaps
            if np.isnan(a[t]) and np.isfinite(a[max(0, t - 3):t]).any() and lo + t < max(m):
                a[t] = a[t - 1]
        S[k] = a
    S["SPREAD"], S["CURVE"] = S["BAA"] - S["AAA"], S["GS10"] - S["TB3MS"]
    return lo, S


def events(S):
    """name -> (indicator per month t: did it start in (t, t+12], network, side). NaN = not at risk or unknown."""
    n = len(S["USREC"])
    def within(f, need):
        o = np.full(n, np.nan)
        for t in range(n - H):
            w = need[t:t + H + 1]
            if np.isfinite(w).all():
                r = f(t)
                o[t] = np.nan if r is None else float(r)
        return o
    fall = lambda a, c: within(lambda t: a[t + 1:t + H + 1].min() <= a[t] * (1 - c), a)
    cpi = np.r_[np.full(12, np.nan), S["CPIAUCSL"][12:] / S["CPIAUCSL"][:-12] - 1]
    return {
        "recession starts": (within(lambda t: None if S["USREC"][t] else S["USREC"][t + 1:t + H + 1].max(), S["USREC"]), "economy", "short"),
        "unemployment up 1 point": (within(lambda t: S["UNRATE"][t + 1:t + H + 1].max() >= S["UNRATE"][t] + 1, S["UNRATE"]), "economy", "short"),
        "factory output down 5%": (fall(S["INDPRO"], .05), "economy", "short"),
        "building permits down 25%": (fall(S["PERMIT"], .25), "home", "short"),
        "Nasdaq down 20%": (fall(S["NASDAQCOM"], .20), "market", "short"),
        "credit spread up 0.4 points": (within(lambda t: S["SPREAD"][t + 1:t + H + 1].max() >= S["SPREAD"][t] + .4, S["SPREAD"]), "bank", "short"),
        "oil up 40%": (within(lambda t: S["WTISPLC"][t + 1:t + H + 1].max() >= S["WTISPLC"][t] * 1.4, S["WTISPLC"]), "energy", "short"),
        "inflation up 2 points": (within(lambda t: cpi[t + 1:t + H + 1].max() >= cpi[t] + .02, cpi), "economy", "excess"),
    }


# which long-history series stands in for each shipped domain: series, measure, high = shortage
PROXY = {"credit": ("SPREAD", "level", 1), "cheap": ("GS10", "level", 1), "oil": ("WTISPLC", "level", 1), "stocks": ("NASDAQCOM", "yoy", 0), "jobs": ("UNRATE", "level", 1),
         "mood": ("UMCSENT", "level", 0), "risk": ("NASDAQCOM", "yoy", 0), "slack": ("INDPRO", "yoy", 1), "build": ("PERMIT", "yoy", 0)}


def states(S, lo):
    X = {}
    for k, (s, how, inv) in PROXY.items():
        ok = np.flatnonzero(np.isfinite(S[s]))
        m, x = scarcity.normalise([name(lo + t) for t in ok], S[s][ok], how, bool(inv))
        a = np.full(len(S[s]), np.nan); a[m - lo] = x
        X[k] = a
    return X


def job(a):
    ev, t, y, net, side, S, X, lo = a
    past = y[:t - H + 1 - LAG]                         # only windows that had closed and been published
    past = past[np.isfinite(past)]
    k, n = past.sum() / H, len(past) / H               # overlapping windows: about one case a year
    if n < 8:
        return None
    base = (k + .5) / (n + 1)
    spec = networks.build(net); spec["yes"] = side
    for nd in spec["nodes"]:
        nd["symbol"], nd["state"] = "", ""
        q = PROXY.get(nd["id"])
        if q and np.isfinite(X[nd["id"]][t - LAG]):
            ok = np.flatnonzero(np.isfinite(S[q[0]][:t - LAG + 1]))
            nd.update(dates=[name(lo + i) for i in ok], values=S[q[0]][ok].tolist(), how=q[1], invert=bool(q[2]), state="data")
    known = [nd["id"] for nd in spec["nodes"] if nd["state"] == "data"]
    p = scarcity.forecast(spec, base, base * .6, min(base * 1.5, .98), name(lo + t + H), name(lo + t), True, False, quick=True)
    # direct: logistic on the same states, slopes shrunk to zero
    ids = [i for i in known if np.isfinite(X[i][LAG:t]).sum() > 60]
    d = base
    if ids:
        Z = np.stack([X[i] for i in ids], 1)
        idx = np.array([u for u in range(LAG, t - H - LAG + 1) if np.isfinite(y[u]) and np.isfinite(Z[u - LAG]).all()], int)
        if len(idx) > 96 and y[idx].sum():
            A, Y = (Z[idx - LAG] - .5) / .12, y[idx]
            f = lambda b: log_loss(expit(b[0] + A @ b[1:]), Y).sum() / H + .5 * (b[1:] ** 2).sum() / .5 ** 2
            b = minimize(f, np.r_[logit(Y.mean()), np.zeros(len(ids))], method="BFGS").x
            d = float(expit(b[0] + (Z[t - LAG] - .5) / .12 @ b[1:]))
    return ev, t, base, p, d, y[t]


def score(R, S0=0):
    b, p, d, y = (np.array([r[i] for r in R], float) for i in (2, 3, 4, 5))
    yr = np.array([(r[1] - S0) // 24 for r in R]); W = np.unique(yr); rng = np.random.default_rng(0)     # two-year blocks: windows overlap
    B = rng.integers(0, len(W), (2000, len(W))); n = np.array([(yr == w).sum() for w in W])
    def diff(q):
        e = log_loss(q, y) - log_loss(b, y); s = np.array([e[yr == w].sum() for w in W])
        return float(e.mean()), [float(v) for v in np.quantile(s[B].sum(1) / n[B].sum(1), [.05, .95])]
    G = np.linspace(-.5, 2, 101); L = np.array([[log_loss(expit(logit(b) + g * (logit(p) - logit(b))), y)[yr == w].sum() for w in W] for g in G])
    return dict(n=len(R), happened=float(y.mean()), base=float(log_loss(b, y).mean()), network=diff(p), direct=diff(d), share=float(G[L.sum(1).argmin()]), share_90=[float(v) for v in np.quantile(G[L[:, B].sum(2).argmin(0)], [.05, .95])])


def run(kw=None):
    lo, S = load(); X = states(S, lo); E = events(S)
    J = [(e, t, y, net, side, S, X, lo) for e, (y, net, side) in E.items() for t in range(1970 * 12 - lo, len(y) - H, 6) if np.isfinite(y[t])]
    with ProcessPoolExecutor(6) as ex:
        return [r for r in ex.map(job, J, chunksize=12) if r]


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    R = run()
    show = lambda k, s: print(f"{k:28s} n {s['n']:4d} happened {s['happened']:4.0%} base {s['base']:.3f} | network {s['network'][0]:+.4f} [{s['network'][1][0]:+.3f},{s['network'][1][1]:+.3f}] | direct {s['direct'][0]:+.4f} [{s['direct'][1][0]:+.3f},{s['direct'][1][1]:+.3f}] | best share {s['share']:.0%} [{s['share_90'][0]:.0%},{s['share_90'][1]:.0%}]")
    lo = 1950 * 12
    ACT = ("recession starts", "unemployment up 1 point", "factory output down 5%", "building permits down 25%")
    G = {"all": R, "activity": [r for r in R if r[0] in ACT], "prices": [r for r in R if r[0] not in ACT]}
    out = {}
    for g, L in G.items():
        a = score(L); show(g.upper(), a)
        early, late = ([r for r in L if (r[1] + lo >= 2000 * 12) == q] for q in (False, True))
        a["early_share"], a["late_share"], a["late"] = score(early)["share"], score(late)["share"], score(late)["network"]
        print(f"      best share before 2000 {a['early_share']:.0%}, since 2000 {a['late_share']:.0%}; whole shift since 2000 {a['late'][0]:+.4f} [{a['late'][1][0]:+.3f},{a['late'][1][1]:+.3f}]")
        a["use"] = float(np.clip(a["share"] / 2, 0, 1))              # half the best share: habits drift, and the design was chosen after seeing these results
        out[g] = a
    out["events"] = {e: score([r for r in R if r[0] == e]) for e in dict.fromkeys(r[0] for r in R)}
    for e, a in out["events"].items():
        show(e, a)
    (Path(__file__).parent / "data" / "event_check.json").write_text(json.dumps(dict(run=str(date.today()), months=H, groups=out), indent=1), "utf-8")
