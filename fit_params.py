"""Fit every pooling parameter on resolved questions, test forward in time, write data/params.json.

    python fit_params.py --fetch    # first time: read ForecastBench (~240 MB) into data/cache/fb
    python fit_params.py            # refit from the cache (about a minute)

Data: ForecastBench, Forecasting Research Institute, CC BY-SA 4.0
https://github.com/forecastingresearch/forecastbench-datasets
"""
import json, pickle, sys, urllib.request
from datetime import date
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from engine.core import expit
from engine.dataset import FB, MARKETS, crowd_rows, llm_rows

NDRAW = 200
RAW = "https://raw.githubusercontent.com/forecastingresearch/forecastbench-datasets/main/datasets"
TREE = "https://api.github.com/repos/forecastingresearch/forecastbench-datasets/git/trees/main?recursive=1"
TAR = "https://www.forecastbench.org/assets/data/processed-forecast-sets/processed_forecast_sets.tar.gz"
# priors: pooled shift, pooled slope, then how far one platform may sit from the pool
PR = dict(a=.5, b=.25, da=.25, db=.20)
# Only half the fitted recalibration is applied. The platform biases drift over time (full
# strength helped in two forward periods and hurt in the latest one). DAMP was picked after
# seeing the forward folds, so treat the crowd-recalibration gain as unproven.
DAMP = .5


def fetch():
    FB.mkdir(parents=True, exist_ok=True)
    get = lambda u, f: f.exists() or f.write_bytes(urllib.request.urlopen(u, timeout=300).read())
    tree = json.loads(urllib.request.urlopen(TREE, timeout=60).read())["tree"]
    for d in (Path(t["path"]).name[:10] for t in tree if "/resolution_sets/" in t["path"]):
        get(f"{RAW}/resolution_sets/{d}_resolution_set.json", FB / f"r_{d}.json")
        get(f"{RAW}/question_sets/{d}-llm.json", FB / f"q_{d}.json")
    get(TAR, FB / "processed.tar.gz")


def lg(p):
    p = np.clip(p, .005, .995)
    return np.log(p / (1 - p))


def nll(z, y):
    with np.errstate(invalid="ignore"):          # NaN = that forecaster skipped the question
        return np.logaddexp(0, -(2 * y - 1) * z)


def fit_crowd(L, y, s):
    """Partially pooled Platt scaling: each platform gets its own (a, b), tied to a common pair."""
    k = len(MARKETS)
    def obj(t):
        a, b, da, db = t[0], t[1], t[2:2 + k], t[2 + k:]
        return nll(a + da[s] + (b + db[s]) * L, y).sum() + .5 * (
            (a / PR["a"]) ** 2 + ((b - 1) / PR["b"]) ** 2 + (da ** 2).sum() / PR["da"] ** 2 + (db ** 2).sum() / PR["db"] ** 2)
    t = minimize(obj, np.r_[0, 1, np.zeros(2 * k)], method="BFGS").x
    a, b = t[0] + np.r_[0, t[2:2 + k]], t[1] + np.r_[0, t[2 + k:]]
    return np.c_[DAMP * a, 1 + DAMP * (b - 1)]                                # row 0 = pooled


def fit_w(z0, dev, y, sd=.5):
    """Weight on own-minus-crowd, with the sceptical prior w ~ N(0, 0.5).
    dev is (questions, forecasters): each question counts once, however many forecasters it has,
    so w is the weight for ONE forecaster, not for a panel's median."""
    def obj(w):
        return np.nanmean(nll(z0[:, None] + w[0] * dev, y[:, None]), axis=1).sum() + .5 * (w[0] / sd) ** 2
    return float(minimize(obj, [0.]).x[0])


def score_w(z0, dev, y, w):
    return np.nanmean(nll(z0[:, None] + w * dev, y[:, None]), axis=1)


def boot_diff(a, b, rng, n=2000):
    d = a - b
    return np.quantile([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)], [.05, .95])


def main():
    if "--fetch" in sys.argv:
        fetch()
    rng = np.random.default_rng(0)
    R = [r for r in crowd_rows() if r["closed"]]
    L, y = lg(np.array([r["p"] for r in R])), np.array([r["y"] for r in R])
    s = np.array([MARKETS.index(r["source"]) for r in R])
    frz, cls = np.array([r["freeze"] for r in R]), np.array([r["close"] for r in R])

    pk = FB / "llm.pkl"
    D = pickle.loads(pk.read_bytes()) if pk.exists() else llm_rows()
    pk.exists() or pk.write_bytes(pickle.dumps(D))
    by = {r["id"]: r for r in R}

    def own_rows(variant):
        seen = {}
        for (d, i), o in sorted(D.items()):
            if variant in o["v"] and i in by and i not in seen and o["crowd"] is not None:
                seen[i] = (d, by[i]["close"], MARKETS.index(by[i]["source"]), lg(o["crowd"]),
                           lg(np.array([f for _, f in o["v"][variant]])), by[i]["y"])
        d, c, src, Lc, own, yy = zip(*seen.values())
        O = np.full((len(own), max(map(len, own))), np.nan)
        for j, v in enumerate(own):
            O[j, :len(v)] = v
        return np.array(d), np.array(c), np.array(src), np.array(Lc), O, np.array(yy)

    # ---- forward test: train only on questions closed before T, score questions frozen after T
    print("FORWARD TEST (log loss, lower is better)")
    print("  crowd recalibration" + " " * 9 + "n    raw crowd   v1 (slope .9)   fitted")
    pool = {k: [] for k in ("raw", "v1", "fit", "src")}
    cuts = ["2025-10-01", "2026-03-01", "2026-07-01", "2099"]
    for T, U in zip(cuts, cuts[1:]):
        tr, te = cls < T, (frz >= T) & (frz < U)
        C = fit_crowd(L[tr], y[tr], s[tr])[1:]
        r = nll(L[te], y[te]), nll(.9 * L[te], y[te]), nll(C[s[te], 0] + C[s[te], 1] * L[te], y[te])
        print(f"    train<{T} ({tr.sum():4})  {te.sum():4}   {r[0].mean():.4f}      {r[1].mean():.4f}        {r[2].mean():.4f}")
        for k, v in zip(pool, (*r, s[te])):
            pool[k].append(v)
    raw, v1, fit, src = (np.concatenate(v) for v in pool.values())
    val = {"n": len(raw), "raw": raw.mean(), "v1_slope_0.9": v1.mean(), "fitted": fit.mean(),
           "fitted_minus_raw_90": boot_diff(fit, raw, rng).tolist(), "fitted_minus_v1_90": boot_diff(fit, v1, rng).tolist()}
    print(f"    ALL {val['n']:22}   {val['raw']:.4f}      {val['v1_slope_0.9']:.4f}        {val['fitted']:.4f}"
          f"   fitted-raw 90% [{val['fitted_minus_raw_90'][0]:+.4f}, {val['fitted_minus_raw_90'][1]:+.4f}]")
    for i, m in enumerate(MARKETS):
        q = src == i
        print(f"      {m:11} {q.sum():5}          {raw[q].mean():.4f}      {v1[q].mean():.4f}        {fit[q].mean():.4f}")

    C = fit_crowd(L, y, s)
    CD = np.array([fit_crowd(L[i], y[i], s[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(NDRAW))])
    out = {"fitted_on": str(date.today()), "source": "ForecastBench (CC BY-SA 4.0), closed questions only", "crowd": {}, "w": {}}
    for i, m in enumerate(("pooled",) + MARKETS):
        out["crowd"][m] = dict(a=C[i, 0], b=C[i, 1], n=int(len(y) if i == 0 else (s == i - 1).sum()),
                               draws=np.round(CD[:, i], 4).tolist())
        q = np.quantile(CD[:, i], [.05, .95], axis=0)
        print(f"  {m:11} a={C[i,0]:+.2f} [{q[0,0]:+.2f},{q[1,0]:+.2f}]  b={C[i,1]:.2f} [{q[0,1]:.2f},{q[1,1]:.2f}]")

    # ---- w: how much of a deviation from the crowd to keep
    print("\nWEIGHT ON YOUR OWN DEVIATION FROM THE CROWD")
    for key, variant in (("panel", "search_crowd"), ("search", "search_crowd"), ("none", "plain_crowd")):
        d, c, src, Lc, Lo, yy = own_rows(variant)
        if key == "panel":                       # median of about 7 separate researched forecasts
            Lo = np.nanmedian(Lo, axis=1)[:, None]
        z0 = C[src + 1, 0] + C[src + 1, 1] * Lc
        dev = Lo - Lc[:, None]
        w = fit_w(z0, dev, yy)
        draws = []
        for j in range(NDRAW):
            i = rng.integers(0, len(yy), len(yy))
            zb = CD[j][src[i] + 1, 0] + CD[j][src[i] + 1, 1] * Lc[i]
            draws.append(fit_w(zb, dev[i], yy[i]))
        # forward folds: everything (a, b, w) fitted on questions closed before T
        days = np.sort(d)
        T = [days[len(d) // 3], days[2 * len(d) // 3], "2099"]
        g, ws, when = {k: [] for k in ("crowd", "own", "v1", "fitted")}, [], []
        for t0, t1 in zip(T, T[1:]):
            tr, te = c < t0, (d >= t0) & (d < t1)
            P = fit_crowd(L[cls < t0], y[cls < t0], s[cls < t0])[1:]
            zz = P[src, 0] + P[src, 1] * Lc
            wt = fit_w(zz[tr], dev[tr], yy[tr])
            ws.append((int(tr.sum()), round(wt, 2)))
            when.append(d[te])
            for k, z, m in (("crowd", Lc, 0), ("own", Lc, 1), ("v1", .9 * Lc, .9 * 1.5 / 5.5), ("fitted", zz, wt)):
                g[k].append(score_w(z[te], dev[te], yy[te], m))
        g, when = {k: np.concatenate(v) for k, v in g.items()}, np.concatenate(when)
        diff, days = g["fitted"] - g["crowd"], [np.where(when == k)[0] for k in np.unique(when)]
        ci = np.quantile([diff[np.concatenate([days[j] for j in rng.integers(0, len(days), len(days))])].mean()
                          for _ in range(2000)], [.05, .95])          # questions from one date move together
        out["w"][key] = dict(w=w, n=len(yy), draws=np.round(draws, 4).tolist())
        val[f"w_{key}"] = {**{k: v.mean() for k, v in g.items()}, "n_test": len(when), "folds_ntrain_w": ws,
                           "fitted_minus_crowd_90": ci.tolist()}
        print(f"  {key:6} n={len(yy):4}  w={w:+.2f} [{np.quantile(draws,.05):+.2f},{np.quantile(draws,.95):+.2f}]"
              f"   forward folds (n_train, w) {ws}, n_test {len(when)}:\n         " + "  ".join(f"{k} {v.mean():.4f}" for k, v in g.items())
              + f"   fitted-crowd 90% [{ci[0]:+.4f},{ci[1]:+.4f}]")

    # ---- no crowd available: slope for a lone model view
    d, c, src, Lc, Lo, yy = own_rows("plain_blind")
    fb = lambda i: float(minimize(lambda b: np.nanmean(nll(b[0] * Lo[i], yy[i][:, None]), axis=1).sum()
                                  + .5 * ((b[0] - 1) / .5) ** 2, [1.]).x[0])
    dr = [fb(rng.integers(0, len(yy), len(yy))) for _ in range(NDRAW)]
    out["own_only"] = dict(b=fb(np.arange(len(yy))), n=len(yy), draws=np.round(dr, 4).tolist())
    print(f"  lone model, no crowd, no search: n={len(yy)} slope b={out['own_only']['b']:.2f} [{np.quantile(dr,.05):.2f},{np.quantile(dr,.95):.2f}]")

    # ---- the floor: how often do near-certain crowds get surprised?
    p = np.array([r["p"] for r in R])
    m = (p < .005) | (p > .995)
    k = int((y[m] != (p[m] > .5)).sum())
    out["floor"] = dict(value=(k + .5) / (m.sum() + 1), k=k, n=int(m.sum()))
    print(f"\nSURPRISE FLOOR  crowd beyond 0.5%/99.5%: {k} surprises in {m.sum()} -> floor {out['floor']['value']:.2%}")

    out["validation"] = val
    Path("data/params.json").write_text(json.dumps(out), "utf-8")
    print("wrote data/params.json")


if __name__ == "__main__":
    main()
