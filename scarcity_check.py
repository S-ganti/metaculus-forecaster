"""Does the Scarcity Equilibrium step improve forecasts? Replays market questions from the past.

At each past date, using only data up to then: ask "will it touch a level this far above (or below) within 6 months?",
answer once from past data alone and once after the network, then score both against what happened.
Prices and published statistics can be replayed like this. Nothing here tests judged states such as "trust is short".
The share of the network's shift worth keeping is fitted on the earlier half of the dates and scored on the later half.
    python scarcity_check.py            about a minute"""
import json, sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

import numpy as np

import feeds, networks
from engine import scarcity, series
from engine.core import expit, log_loss, logit

GROUPS = {
    "price": [("CL=F", "energy"), ("NG=F", "energy"), ("HG=F", "energy"), ("GC=F", "market"), ("^GSPC", "market"), ("^NSEI", "market"), ("EURUSD=X", "market"), ("BTC-USD", "market"), ("XLF", "bank")],
    "economy": [(f"FRED:{s}", "economy") for s in ("UNRATE", "INDPRO", "HOUST", "UMCSENT", "ICSA", "TCU", "RSAFS", "PERMIT", "DGORDER")]}
MONTHS = 6


def one(job):
    sym, key, data = job
    d, x = data[sym]
    fred, rows = sym.startswith("FRED:"), []
    y0, last = max(2013, int(d[0][:4]) + 5), d[-1]
    for yr in range(y0, int(last[:4]) + 1):
        for mo in (1, 7):
            asof, end = f"{yr}-{mo:02d}-01", f"{yr + (mo == 7)}-{7 if mo == 1 else 1:02d}-01"
            if end > last:
                continue
            seen = str(date.fromisoformat(asof) - timedelta(days=50)) if fred else asof      # statistics come out weeks late
            i, j = np.searchsorted(d, seen), np.searchsorted(d, end)
            y, fut = np.log(x[:i]), np.log(x[i:j])
            s = np.diff(y[-750 if not fred else -120:]).std() * (j - i) ** .5
            for way, up in (("above", True), ("below", False)):
                for m in (.5, 1.2):
                    need = m * s * (1 if up else -1)
                    a, b, n, _ = series._probs(y, j - i, [need], up, True, 1500, np.random.default_rng(0))
                    p = float(series._mix(a[0], b[0]))
                    net = networks.build(key, (sym, "level", way))
                    for nd in net["nodes"]:
                        if nd["symbol"]:
                            D, X = data[nd["symbol"]]
                            k = np.searchsorted(D, seen if nd["target"] or nd["symbol"].startswith("FRED:") else asof)
                            q = {c[:7]: (c, v) for c, v in zip(D[max(0, k - 5000):k], X[max(0, k - 5000):k])}
                            nd["dates"], nd["values"] = [c for c, _ in q.values()], [float(v) for _, v in q.values()]
                    r = scarcity.forecast(net, p, p * .7, min(p * 1.3, .99), end, asof, True, True, quick=True)
                    hit = (fut.max() > y[-1] + need) if up else (fut.min() < y[-1] + need)
                    rows.append((sym, asof, p, r, int(hit)))
    return rows


def report(name, R):
    p, q, y = (np.array([r[i] for r in R], float) for i in (2, 3, 4))
    when, rng = np.array([r[1] for r in R]), np.random.default_rng(0)
    G = np.linspace(-.5, 1.5, 81)
    W = np.unique(when)
    idx = [np.flatnonzero(when == w) for w in W]                             # dates are the independent unit
    loss = np.array([log_loss(expit(logit(p) + g * (logit(q) - logit(p))), y) for g in G])
    per = np.array([[loss[k][i].sum() for i in idx] for k in range(len(G))])
    B = rng.integers(0, len(W), (2000, len(W)))
    best = G[np.argmin(per[:, B].sum(2), 0)]
    at = lambda g: int(np.argmin(abs(G - g)))
    n = np.array([len(i) for i in idx])
    def change(g, S):
        d = per[at(g)][S] - per[at(0)][S]; m = n[S]; b = rng.integers(0, len(d), (2000, len(d)))
        return dict(change=float(d.sum() / m.sum()), range=[float(v) for v in np.quantile(d[b].sum(1) / m[b].sum(1), [.05, .95])])
    h = len(W) // 2
    g1 = float(np.clip(G[np.argmin(per[:, :h].sum(1))], 0, 1))
    o = dict(n=len(R), dates=len(W), base=float(loss[at(0)].mean()), full=change(1, slice(None)), share=float(G[np.argmin(per.sum(1))]),
             share_90=[float(v) for v in np.quantile(best, [.05, .95])], early_share=g1, later=change(g1, slice(h, None)), moved=float(abs(q - p).mean()))
    f = lambda c: f"{c['change']:+.4f} (90% range {c['range'][0]:+.4f} to {c['range'][1]:+.4f})"
    print(f"{name}: {o['n']} questions on {o['dates']} dates. Past data alone scores {o['base']:.4f}")
    print(f"   whole shift kept:   {f(o['full'])}\n   best share to keep: {o['share']:.0%} (90% range {o['share_90'][0]:.0%} to {o['share_90'][1]:.0%})")
    print(f"   share from the earlier half, {g1:.0%}, scored on the later half: {f(o['later'])}")
    for s in dict.fromkeys(r[0] for r in R):
        k = np.array([r[0] == s for r in R]); print(f"      {s:14s} {(loss[at(1)] - loss[at(0)])[k].mean():+.4f}")
    return o


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ask = [a for g in GROUPS.values() for a in g]
    need = sorted({s for s, _ in ask} | {n["symbol"] for _, k in ask for n in networks.build(k)["nodes"] if n["symbol"]})
    with ThreadPoolExecutor(6) as ex:
        got = dict(zip(need, ex.map(lambda s: feeds.data(s)[0], need)))
    data = {}
    for s, z in got.items():
        if not z["values"]:
            print("No data today, left out:", s)
            continue
        k = np.array(z["values"]) > 0
        data[s] = (np.array(z["dates"])[k], np.array(z["values"])[k])
    ask = [a for a in ask if a[0] in data]
    with ProcessPoolExecutor(6) as ex:
        R = [r for L in ex.map(one, [(s, k, data) for s, k in ask]) for r in L]
    print("Error is log loss, lower is better. A negative change means the network helped.\n")
    out = {g: report(g, [r for r in R if r[0] in {s for s, _ in L}]) for g, L in GROUPS.items()}
    (Path(__file__).parent / "data" / "scarcity_check.json").write_text(json.dumps(dict(run=str(date.today()), months=MONTHS, groups=out), indent=1), "utf-8")
