"""Are the settings of the past-data method (engine/series.py) any good? Replays them on 18 prices and statistics.

Those settings used to be conventional choices. Each is changed and scored on the same past questions, 1, 3 and 6 months ahead.
The best variant on the earlier half of the dates is then scored on the later half, which is the fair test.
    python series_check.py            about a minute"""
import json, sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

import numpy as np

import feeds
from engine import series
from engine.core import expit, log_loss, logit
from scarcity_check import GROUPS

BASE = dict(LAM=series.LAM, HALF_LIFE=series.HALF_LIFE, BLOCK=series.BLOCK)
SETS = {"as shipped": {}, "before this test: 0.94, 40 steps": dict(LAM=.94, HALF_LIFE=40), "volatility memory 0.94": dict(LAM=.94), "volatility memory 0.85": dict(LAM=.85),
        "today's volatility fades in 40 steps": dict(HALF_LIFE=40), "fades in 120 steps": dict(HALF_LIFE=120), "fades in 500 steps": dict(HALF_LIFE=500),
        "no blocks": dict(BLOCK=1), "blocks of 20": dict(BLOCK=20)}


def one(job):
    s, d, x = job
    fred, rows = s.startswith("FRED:"), []
    for yr in range(max(2008, int(d[0][:4]) + 5), int(d[-1][:4]) + 1):
        for mo in (1, 4, 7, 10):
            t0 = date(yr, mo, 1)
            i = np.searchsorted(d, str(t0 - timedelta(days=50 if fred else 0)))
            for months in (1, 3, 6):
                end = str(t0 + timedelta(days=round(30.44 * months)))
                j = np.searchsorted(d, end)
                if end > d[-1] or j <= i or i < 200:
                    continue
                y, fut = np.log(x[:i]), np.log(x[i:j])
                sd = np.diff(y[-750 if not fred else -120:]).std() * (j - i) ** .5
                for up in (True, False):
                    need = np.array([.5, 1.2, 2.]) * sd * (1 if up else -1)
                    P = []
                    for o in SETS.values():
                        for k, v in {**BASE, **o}.items():
                            setattr(series, k, v)
                        a, b, _, _ = series._probs(y, j - i, need, up, True, 600, np.random.default_rng(0))
                        P.append((a, b))
                    e = (fut.max() if up else fut.min()) - y[-1]
                    for q in range(3):
                        rows.append((str(t0), int(e > need[q] if up else e < need[q]), [(float(a[q]), float(b[q])) for a, b in P]))
    return rows


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ask = [s for g in GROUPS.values() for s, _ in g]
    with ThreadPoolExecutor(6) as ex:
        got = dict(zip(ask, ex.map(lambda s: feeds.data(s)[0], ask)))
    J = []
    for s, z in got.items():
        k = np.array(z["values"]) > 0
        if not len(k):
            print("No data today, left out:", s); continue
        J.append((s, np.array(z["dates"])[k], np.array(z["values"])[k]))
    J.sort(key=lambda a: -len(a[1]))
    with ProcessPoolExecutor(7) as ex:
        R = [r for L in ex.map(one, J) for r in L]
    when, Y = np.array([r[0] for r in R]), np.array([r[1] for r in R], float)
    A = logit(np.array([r[2] for r in R]))                                    # question x setting x (history, volatility)
    F = {k: A[:, i].mean(1) for i, k in enumerate(SETS)}
    for w in (0, .25, .75, 1):
        F[f"history counts for {w:.0%}, not half"] = w * A[:, 0, 0] + (1 - w) * A[:, 0, 1]
    W = np.unique(when); block = np.array([int(w[:4]) for w in when]); U = np.unique(block); rng = np.random.default_rng(0)
    base, late = log_loss(expit(F["as shipped"]), Y), when >= W[len(W) // 2]
    print(f"{len(R)} questions on {len(W)} dates; log loss as shipped {base.mean():.4f}. Below zero is better than shipped.\n")
    out = {}
    for k, v in F.items():
        e = log_loss(expit(v), Y) - base
        s, n = np.array([e[block == u].sum() for u in U]), np.array([(block == u).sum() for u in U])
        B = rng.integers(0, len(U), (2000, len(U)))
        out[k] = dict(change=float(e.mean()), range=[float(q) for q in np.quantile(s[B].sum(1) / n[B].sum(1), [.05, .95])], early=float(e[~late].mean()), late=float(e[late].mean()))
        print(f"{k:42s} {out[k]['change']:+.4f} [{out[k]['range'][0]:+.4f},{out[k]['range'][1]:+.4f}]  earlier half {out[k]['early']:+.4f}  later half {out[k]['late']:+.4f}")
    b = min(out, key=lambda k: out[k]["early"])
    print(f"\nBest on the earlier half: {b}. On the later half it scored {out[b]['late']:+.4f} against the shipped settings.")
    (Path(__file__).parent / "data" / "series_check.json").write_text(json.dumps(dict(run=str(date.today()), n=len(R), base=float(base.mean()), settings=out, best_early=b), indent=1), "utf-8")
