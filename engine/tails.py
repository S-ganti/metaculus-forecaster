"""Quantities, and the extremes no one has seen yet.

Body: your quantiles or the historical data. Tail: a generalized Pareto fitted to the worst
10% of moves (Pickands-Balkema-de Haan), so the model can go beyond the worst case on record.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import genpareto, norm


@dataclass
class Tail:
    u: float          # where the tail starts
    xi: float         # shape: 0 = exponential, >0 = power law, >=0.5 infinite variance, >=1 infinite mean
    beta: float
    share: float      # fraction of observations beyond u
    n: int            # exceedances used

    def p_beyond(self, x):
        if x < self.u:
            raise ValueError("inside the body, not the tail")
        return float(self.share * genpareto.sf(x - self.u, self.xi, scale=self.beta))

    def quantile(self, p):
        """Level exceeded with probability p (p smaller than share)."""
        return float(self.u + genpareto.isf(p / self.share, self.xi, scale=self.beta))

    def shortfall(self, p):
        """Average size of a move GIVEN it is beyond quantile(p). inf when the mean does not exist."""
        if self.xi >= 1:
            return float("inf")
        q = self.quantile(p)
        return q + (self.beta + self.xi * (q - self.u)) / (1 - self.xi)

    @property
    def warning(self):
        if self.xi >= 1:
            return "mean does not exist: never quote an average, only exceedance chances"
        if self.xi >= .5:
            return "variance does not exist: standard deviations and correlations are meaningless here"
        return ""


def fit_tail(losses, share=0.10, prior_xi=(0.2, 0.2)):
    """Fit the upper tail of `losses` (flip the sign for the lower tail).

    Tail shape from a few dozen points is very noisy, and plain maximum likelihood often says
    'thin' simply because the sample missed a disaster. So xi gets a weak prior centred on the
    mildly heavy tails typical of economic data."""
    from scipy.optimize import minimize
    x = np.sort(np.asarray(losses, float))
    u = np.quantile(x, 1 - share)
    y = x[x > u] - u
    if len(y) < 20:
        raise ValueError(f"only {len(y)} tail observations; need 20+ or use a reference class of disasters")
    def nlp(t):
        xi, b = t[0], np.exp(t[1])
        if xi < 0 and y.max() >= -b / xi:
            return 1e10
        return -genpareto.logpdf(y, xi, scale=b).sum() + .5 * ((xi - prior_xi[0]) / prior_xi[1]) ** 2
    r = minimize(nlp, [.2, np.log(y.mean())], method="Nelder-Mead").x
    return Tail(float(u), float(r[0]), float(np.exp(r[1])), len(y) / len(x), len(y))


def backtest_exceedances(losses, split, p):
    """Fit on the first `split` of the data, count breaches of the 1-in-1/p level afterwards."""
    k = int(len(losses) * split)
    a, b = np.asarray(losses[:k], float), np.asarray(losses[k:], float)
    t, g = fit_tail(a).quantile(p), a.mean() + a.std() * norm.isf(p)
    return dict(n=len(b), expected=len(b) * p, tail=int((b > t).sum()), normal=int((b > g).sum()))


def quantile_forecast(q):
    """Turn {0.05: 60, 0.5: 100, 0.95: 180} into P(X > x), log-normal pieces between the
    quantiles and an exponential-in-log (= power law) tail outside. Positive quantities only."""
    ps, xs = np.array(sorted(q)), np.log([q[k] for k in sorted(q)])
    if len(ps) < 3 or np.any(np.diff(xs) <= 0):
        raise ValueError("need 3+ increasing quantiles")
    z = norm.ppf(ps)
    def p_above(x):
        lx = np.log(x)
        if lx < xs[0]:
            return float(1 - ps[0] * np.exp((lx - xs[0]) * _rate(ps[0], z[0], (xs[1] - xs[0]) / (z[1] - z[0]))))
        if lx > xs[-1]:
            return float((1 - ps[-1]) * np.exp(-(lx - xs[-1]) * _rate(1 - ps[-1], -z[-1], (xs[-1] - xs[-2]) / (z[-1] - z[-2]))))
        return float(norm.sf(np.interp(lx, xs, z)))
    return p_above


def _rate(p, z, s):
    """Tail decay matching the body's density where they join."""
    return norm.pdf(z) / (p * s)
