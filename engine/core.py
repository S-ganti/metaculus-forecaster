"""Probability primitives. Every function has one job and a test in tests/."""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from scipy.stats import beta, gamma

EPS = 1e-6


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def expit(x):
    return 1 / (1 + np.exp(-np.asarray(x, dtype=float)))


# ---- outside view -------------------------------------------------------------------
@dataclass
class ReferenceClass:
    """k events in n INDEPENDENT past cases (Jeffreys prior)."""
    k: float
    n: float

    def __post_init__(self):
        if not 0 <= self.k <= self.n:
            raise ValueError("need 0 <= k <= n")

    @property
    def mean(self):
        return (self.k + 0.5) / (self.n + 1)

    def interval(self, mass=0.9):
        q = [(1 - mass) / 2, (1 + mass) / 2]
        return tuple(beta.ppf(q, self.k + 0.5, self.n - self.k + 0.5))


@dataclass
class Rate:
    """k events over `exposure` time units; horizon in the same units.

    The rate itself is uncertain (Gamma posterior), so P(event by t) is averaged over it:
        P = 1 - (E / (E + t)) ** (k + 0.5)
    With k = 0 this is still > 0. "It has never happened" is a rate estimate, not a zero."""
    k: float
    exposure: float

    def __post_init__(self):
        if self.k < 0 or self.exposure <= 0:
            raise ValueError("need k >= 0 and exposure > 0")

    def p_by(self, t):
        return 1 - (self.exposure / (self.exposure + t)) ** (self.k + 0.5)

    def draw(self, rng, size=None):
        return rng.gamma(self.k + 0.5, 1 / self.exposure, size)

    def interval(self, t, mass=0.9):
        r = gamma.ppf([(1 - mass) / 2, (1 + mass) / 2], self.k + 0.5, scale=1 / self.exposure)
        return tuple(1 - np.exp(-r * t))


# ---- evidence -----------------------------------------------------------------------
@dataclass
class Evidence:
    """One fact. State both likelihoods: how often would you see this if YES? if NO?

    reliability = P(the report tracks reality). An unreliable report is a mixture with
    noise that is equally common in both worlds, which is what caps its pull.
    group = facts sharing one underlying cause (ten articles on one speech = one group)."""
    what: str
    p_if_yes: float
    p_if_no: float
    reliability: float = 0.8
    group: str = ""
    source: str = ""
    date: str = ""

    @property
    def shift(self):
        a, b, r = self.p_if_yes, self.p_if_no, self.reliability
        if not (0 < a <= 1 and 0 < b <= 1 and 0 <= r <= 1):
            raise ValueError(f"bad likelihoods for {self.what!r}")
        noise = (a + b) / 2
        return math.log((r * a + (1 - r) * noise) / (r * b + (1 - r) * noise))


def update(prior, items, rho=0.7):
    """Posterior from a prior and evidence. Inside a group of n facts with correlation rho
    the summed shift is divided by 1 + (n-1)*rho (the equicorrelated-Gaussian result):
    rho=0 adds them up, rho=1 averages them. Different groups add."""
    groups = defaultdict(list)
    for i, e in enumerate(items):
        groups[e.group or f"_{i}"].append(e.shift)
    total = sum(sum(s) / (1 + (len(s) - 1) * rho) for s in groups.values())
    return float(expit(logit(prior) + total))


# ---- scoring ------------------------------------------------------------------------
def log_loss(p, y):
    p, y = np.clip(p, EPS, 1 - EPS), np.asarray(y)
    return -np.where(y == 1, np.log(p), np.log(1 - p))


def brier(p, y):
    return (np.asarray(p) - np.asarray(y)) ** 2
