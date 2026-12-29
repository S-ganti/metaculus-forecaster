"""Worked cascade with counted, not tuned, numbers: does a US recession start within 12 months?

    python recession.py [--fetch]

Data (FRED): USREC, GS10, TB3MS, WTISPLC. Definitions were fixed before looking at results:
  inverted  10y Treasury yield below the 3-month bill in any of the previous 18 months
  oil shock WTI up 50%+ on a year earlier in any of the previous 12 months
"""
import sys, urllib.request
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from engine.cascade import Link, Stress, simulate
from engine.core import Rate, log_loss

D = Path(__file__).parent / "data" / "cache" / "fred"
PRIOR_SD = 1.0        # ln hazard ratios ~ N(0, 1): a factor of 3 either way is unremarkable


def series(name):
    f = D / f"{name}.csv"
    if "--fetch" in sys.argv or not f.exists():
        D.mkdir(parents=True, exist_ok=True)
        f.write_bytes(urllib.request.urlopen(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={name}", timeout=60).read())
    return {l.split(",")[0]: float(l.split(",")[1]) for l in f.read_text().split()[1:] if l.split(",")[1] not in ("", ".")}


def load():
    rec, g, b, o = (series(s) for s in ("USREC", "GS10", "TB3MS", "WTISPLC"))
    m = sorted(set(rec) & set(g) & set(b) & set(o))
    r, sp, oil = (np.array(v) for v in ([rec[t] for t in m], [g[t] - b[t] for t in m], [o[t] for t in m]))
    yoy = np.r_[np.zeros(12), oil[12:] / oil[:-12] - 1]
    recent = lambda x, k: np.array([x[max(0, i - k):i].any() for i in range(len(x))])   # strictly past months
    return m, r, sp, yoy, np.c_[recent(sp < 0, 18), recent(yoy >= .5, 12)].astype(float)


def fit(X, start, risk):
    """Monthly hazard = exp(a + b.x), with the N(0,1) prior on b. Returns the mode and covariance."""
    X, y = np.c_[np.ones(risk.sum()), X[risk]], start[risk]
    f = lambda t: (np.exp(X @ t) - y * (X @ t)).sum() + .5 * (t[1:] ** 2).sum() / PRIOR_SD ** 2
    t = minimize(f, np.r_[np.log(max(y.mean(), 1e-3)), 0, 0], method="BFGS").x
    H = (X * np.exp(X @ t)[:, None]).T @ X + np.diag([0, 1, 1]) / PRIOR_SD ** 2
    return t, np.linalg.inv(H)


def main():
    m, r, sp, yoy, X = load()
    prev = np.r_[r[0], r[:-1]]
    start, risk = (r == 1) & (prev == 0), prev == 0
    print(f"{m[0][:7]} to {m[-1][:7]}: {start.sum()} recessions began in {risk.sum()} months at risk\n")
    print("state (previous months)      months  starts  per year")
    for n, q in (("neither", (X.sum(1) == 0)), ("curve inverted only", (X[:, 0] == 1) & (X[:, 1] == 0)),
                 ("oil shock only", (X[:, 0] == 0) & (X[:, 1] == 1)), ("both", X.sum(1) == 2)):
        q = q & risk
        print(f"  {n:24} {q.sum():6}  {start[q].sum():5}   {start[q].sum() / max(q.sum(), 1) * 12:5.0%}")
    t, V = fit(X, start.astype(float), risk)
    for n, j in (("inverted curve", 1), ("oil shock", 2)):
        s = V[j, j] ** .5
        print(f"  hazard ratio, {n:15} x{np.exp(t[j]):.1f}  90% [{np.exp(t[j]-1.645*s):.1f}, {np.exp(t[j]+1.645*s):.1f}]")

    # ---- forward test: every month from 1980, train on the past, forecast the next 12 months
    ps, base, ys = [], [], []
    for i in range(next(k for k, d in enumerate(m) if d >= "1980"), len(m) - 12):
        if r[i]:
            continue
        T, _ = fit(X[:i - 12], start[:i - 12].astype(float), risk[:i - 12])
        ps.append(1 - np.exp(-12 * np.exp(T[0] + X[i + 1] @ T[1:])))
        base.append(Rate(start[:i - 12].sum(), risk[:i - 12].sum()).p_by(12))
        ys.append(start[i + 1:i + 13].any())
    ps, base, ys = map(np.array, (ps, base, ys))
    print(f"\nforward test 1980-2025, 12-month forecasts, {len(ys)} months ({start[[d >= '1980' for d in m]].sum()} recessions):"
          f"\n  log loss: base rate {log_loss(base, ys).mean():.3f}   this model {log_loss(ps, ys).mean():.3f}"
          f"\n  overlapping windows on so few recessions: suggestive, not proof")

    # ---- today
    x = np.array([(sp[-18:] < 0).any(), (yoy[-12:] >= .5).any()], float)
    print(f"\nNOW ({m[-1][:7]}): 10y-3m {sp[-1]:+.2f}, inverted in last 18 months: {bool(x[0])};"
          f" oil {yoy[-1]:+.0%} yoy (peak {yoy[-12:].max():+.0%}), shock: {bool(x[1])}")
    s = V[0, 0] ** .5                       # turn the fitted baseline and its error into (events, exposure)
    k = 1 / s ** 2
    spell = lambda on: on.sum() / max((on & ~np.r_[False, on[:-1]]).sum(), 1)      # mean months per episode
    nodes = [Stress("inversion", Rate(((sp < 0) & (np.r_[1, sp[:-1]] >= 0)).sum(), len(sp)), spell(sp < 0), bool(x[0]), 1),
             Stress("oil shock", Rate(((yoy >= .5) & (np.r_[0, yoy[:-1]] < .5)).sum(), len(yoy)), spell(yoy >= .5), bool(x[1]), 1),
             Stress("recession", Rate(k - .5, k / np.exp(t[0])), 11)]
    links = [Link("inversion", "recession", float(np.exp(t[1])), 0, 17, V[1, 1] ** .5, "credit gets dearer than deposits"),
             Link("oil shock", "recession", float(np.exp(t[2])), 0, 11, V[2, 2] ** .5, "energy costs squeeze demand")]
    c = simulate(nodes, links, 12, seed=1)
    lo, hi = c.range("recession")
    print(f"  P(recession starts within 3 / 6 / 12 months) = " + " / ".join(f"{c.p('recession', h):.0%}" for h in (3, 6, 12))
          + f"   12-month parameter range {lo:.0%} to {hi:.0%}")
    n = simulate(nodes, links, 12, seed=1, force={"oil shock": False})
    print(f"  same model without the oil shock: {n.p('recession'):.0%}")
    return c


if __name__ == "__main__":
    main()
