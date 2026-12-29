"""Will a published number be above or below a level, on a date or at any point before it?

Two forecasts, averaged in log-odds:
  history     what the series actually did over every past window of the same length
              (keeps its long-run trend, ignores today's calm or turbulence)
  volatility  paths rebuilt from blocks of its own past surprises, scaled to TODAY's volatility,
              which fades back to normal (no trend)
They disagree when trend or volatility matters, so the gap between them is part of the range.
backtest() replays both on the series' own past, using only what was known at each moment.
"""
from __future__ import annotations

from datetime import date

import numpy as np
from scipy.stats import beta, norm

from .core import expit, log_loss, logit

LAM, HALF_LIFE, BLOCK, PATHS = .90, 250, 8, 4000       # the first two picked on 2008-17 and confirmed on later dates by series_check.py
OLD = (.94, 40)                                          # what reports made before input version 3 used; kept so they still recompute
QS = (.01, .05, .25, .5, .75, .95, .99)


def measure(dates, x, how):
    """level, or yoy: % change on the value nearest one year earlier."""
    d, x = np.array([date.fromisoformat(s).toordinal() for s in dates]), np.asarray(x, float)
    if how == "level":
        return d, x
    j = np.searchsorted(d, d - 365, side="right") - 1
    ok = (j >= 0) & (np.abs(d - 365 - d[np.maximum(j, 0)]) < 40) & (x[np.maximum(j, 0)] > 0)
    return d[ok], (x[ok] / x[j[ok]] - 1) * 100


def _vol(r, cfg=None):
    """EWMA volatility known BEFORE each step, and the one that applies next."""
    lam = (cfg or (LAM, HALF_LIFE))[0]
    v = np.empty(len(r) + 1)
    v[0] = np.mean(r[:min(len(r), 60)] ** 2)
    for i, q in enumerate(r ** 2):
        v[i + 1] = lam * v[i] + (1 - lam) * q
    s = np.sqrt(np.maximum(v, 1e-18))
    return s[:-1], s[-1]


def _paths(r, h, n, rng, cfg=None):
    """Cumulative simulated changes, shape (n, h)."""
    s, now = _vol(r, cfg)
    z = r / np.maximum(s, 1e-9)
    z = np.clip(z - z.mean(), -12, 12) / z.std()
    long = np.sqrt(np.mean(r ** 2))
    k = np.arange(h)
    vol = np.sqrt(long ** 2 + (now ** 2 - long ** 2) * .5 ** (k / (cfg or (LAM, HALF_LIFE))[1]))
    b = min(BLOCK, max(1, len(z) // 10))
    start = rng.integers(0, len(z) - b + 1, (n, h // b + 1))
    return np.cumsum((z[start[:, :, None] + np.arange(b)].reshape(n, -1)[:, :h]) * vol, axis=1)


def _windows(y, h, touch, up):
    """Every past h-step change (or the furthest it got, for 'at any point')."""
    if not touch:
        return y[h:] - y[:-h]
    w = np.lib.stride_tricks.sliding_window_view(y[1:], h)
    return (w.max(1) if up else w.min(1)) - y[:-h]


def _probs(y, h, dist, up, touch, n, rng, cfg=None):
    """(history p, volatility p, effective sample) for each required move in `dist`."""
    r, dist = np.diff(y), np.asarray(dist, float)
    W, P = _windows(y, h, touch, up), _paths(r, h, n, rng, cfg)
    E = P[:, -1] if not touch else (P.max(1) if up else P.min(1))
    f = lambda s: np.array([(s > d).mean() if up else (s < d).mean() for d in dist])
    neff = max(len(W) / h, 1.)                       # overlapping windows are not independent
    return (f(W) * neff + .5) / (neff + 1), (f(E) * n + .5) / (n + 1), neff, P


def _mix(a, b):
    return expit((logit(a) + logit(b)) / 2)


def forecast(dates, values, target, level, direction="above", touch=False, how="level", scale="auto", today=None, seed=0, cfg=None):
    d, x = measure(dates, values, how)
    if len(x) < 60:
        raise ValueError(f"only {len(x)} data points; need at least 60")
    T, up = date.fromisoformat(target).toordinal(), direction == "above"
    if T <= d[-1]:
        raise ValueError("the target date is not after the last data point")
    if scale == "auto":
        scale = "log" if (x > 0).all() and how == "level" else "difference"
    if scale == "log" and ((x <= 0).any() or level <= 0):
        raise ValueError("a log scale needs positive values")
    y, L = (np.log(x), np.log(level)) if scale == "log" else (x, float(level))
    recent = d > d[-1] - 730
    per_day = max((recent.sum() - 1) / max(d[-1] - d[recent][0], 1), 1e-6)
    h = max(1, int(round((T - d[-1]) * per_day)))
    if h > len(y) / 4:
        raise ValueError(f"{h} steps ahead needs a longer history than {len(y)} points")
    rng = np.random.default_rng(seed)
    need = L - y[-1]
    a, b, neff, P = _probs(y, h, [need], up, touch, PATHS, rng, cfg)
    a, b = float(a[0]), float(b[0])
    p = float(_mix(a, b))
    lo, hi = beta.ppf([.05, .95], a * neff + .5, (1 - a) * neff + .5)
    back = np.exp if scale == "log" else (lambda v: v)
    k = np.unique(np.linspace(1, h, min(h, 40)).astype(int))
    fan = back(y[-1] + np.quantile(P[:, k - 1], QS, axis=0))
    step = (T - d[-1]) / h
    out = dict(p=p, history=a, volatility=b, lo=float(min(lo, a, b)), hi=float(max(hi, a, b)), steps=h,
               windows=int(len(y) - h), independent_windows=round(neff, 1), scale=scale, last=float(x[-1]),
               last_date=date.fromordinal(int(d[-1])).isoformat(), points=len(x),
               already=bool((x[-1] > level) if up else (x[-1] < level)),
               vol_ratio=float(_vol(np.diff(y), cfg)[1] / np.sqrt(np.mean(np.diff(y) ** 2))),
               fan=dict(dates=[date.fromordinal(int(d[-1] + i * step)).isoformat() for i in k], q=list(QS), v=fan.tolist()))
    out["backtest"] = backtest(y, h, need, up, touch, cfg=cfg)
    return out


def backtest(y, h, need, up, touch, origins=48, seed=1, cfg=None):
    """Replay on the past: at each origin ask this question and five easier/harder versions of it."""
    r = np.diff(y)
    first = max(len(y) // 3, 60, 4 * h)
    at = np.unique(np.linspace(first, len(y) - 1 - h, origins).astype(int)) if len(y) - 1 - h > first else np.array([], int)
    if len(at) < 8:
        return dict(n=0, note="not enough history to replay this horizon")
    unit = max(r.std() * h ** .5, 1e-12)
    grid = np.r_[need / unit, (np.array([.2, .6, 1.2, 1.8, 2.4]) * (1 if up else -1) if touch else np.array([-1.5, -.7, 0, .7, 1.5]))]
    rng, M, N, O = np.random.default_rng(seed), [], [], []
    for i in at:
        past, fut = y[:i + 1], y[i + 1:i + 1 + h]
        s = max(np.diff(past).std() * h ** .5, 1e-12)
        a, b, _, _ = _probs(past, h, grid * s, up, touch, 1000, rng, cfg)
        z = norm.sf(grid) if up else norm.cdf(grid)
        N.append(np.minimum(2 * z, .999) if touch else z)            # reflection principle
        M.append(_mix(a, b))
        e = fut[-1] - y[i] if not touch else (fut.max() if up else fut.min()) - y[i]
        O.append(e > grid * s if up else e < grid * s)
    M, N, O = np.array(M), np.clip(np.array(N), .001, .999), np.array(O).astype(int)
    bins = []
    for l, u in ((0, .1), (.1, .3), (.3, .5), (.5, .7), (.7, .9), (.9, 1.01)):
        q = (M >= l) & (M < u)
        if q.sum() >= 5:
            bins.append(dict(said=float(M[q].mean()), happened=float(O[q].mean()), n=int(q.sum())))
    diff = (log_loss(M, O) - log_loss(N, O)).mean(1)
    # moving-block bootstrap over origins: neighbouring windows overlap
    bl = max(1, int(np.ceil(h / max(np.diff(at).mean(), 1))))
    bl = min(bl, len(at) // 2)
    st = rng.integers(0, len(at) - bl + 1, (1000, len(at) // bl + 1))
    ci = np.quantile(diff[(st[:, :, None] + np.arange(bl)).reshape(1000, -1)[:, :len(at)]].mean(1), [.05, .95])
    return dict(n=len(at), questions=int(M.size), independent=round(min((at[-1] - at[0]) / h + 1, len(at)), 1),
                model=float(log_loss(M, O).mean()), normal=float(log_loss(N, O).mean()), coin=float(np.log(2)),
                diff_90=ci.tolist(), said=float(M.mean()), happened=float(O.mean()), bins=bins)
