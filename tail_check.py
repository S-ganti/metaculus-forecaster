"""Does the fat-tail model predict extremes it never saw? Weekly oil prices since 1986 (FRED).

Fit on the first half, count breaches in the second half, compare with a normal curve."""
import numpy as np

from engine.tails import backtest_exceedances, fit_tail
from recession import series

x = np.array(list(series("DCOILWTICO").values()))
x = x[x > 0][::5]                                   # one price a week; the single negative day (Apr 2020) is dropped
r = np.diff(np.log(x))
for name, l in (("weekly falls", -r), ("weekly rises", r)):
    t = fit_tail(l)
    print(f"{name}: tail shape xi {t.xi:.2f}, 1-in-1000-week move {np.expm1(-t.quantile(.001)) if 'fall' in name else np.expm1(t.quantile(.001)):+.0%}")
    for p in (.01, .005, .002):
        b = backtest_exceedances(l, .5, p)
        print(f"   1-in-{1/p:.0f}: expected {b['expected']:4.1f}   fat tail {b['tail']:2}   normal curve {b['normal']:2}   (n={b['n']})")
