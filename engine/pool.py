"""Combine the crowd with your own view, using weights FITTED on resolved questions.

    logit P = a_src + b_src * logit(crowd) + w * (logit(own) - logit(crowd))

a_src, b_src  how that platform's crowd is miscalibrated (a<0: it leans towards YES)
w             how much of your disagreement with the crowd deserves to survive
All three come from data/params.json, written by fit_params.py. Nothing here is hand-set.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .core import expit, logit

PARAMS = Path(__file__).resolve().parent.parent / "data" / "params.json"


@dataclass
class Pooled:
    p: float
    lo: float
    hi: float
    crowd_only: float
    w: float
    note: str

    def __str__(self):
        return f"{self.p:.1%}  (input uncertainty {self.lo:.1%} to {self.hi:.1%}; {self.note})"


def combine(crowd=None, own=None, source="metaculus", research="search", own_sd=0.4, params=None):
    """research: how your own number was made -
         "panel"   median of 5+ separate researched passes (best mode; its edge over the
                   crowd is positive in the forward test but not yet statistically established)
         "search"  one pass with fresh web research
         "none"    from memory / reasoning only (fitted weight: zero)
    own_sd: your honest uncertainty about your own number, in log-odds (0.4 ~ 40-60% at 50%).

    lo/hi is the 5-95% spread of the answer when the fitted weights and your own number are
    resampled. It measures how firm the INPUTS are. It is not a confidence interval on the
    event, which will simply happen or not."""
    if crowd is None and own is None:
        raise ValueError("need a crowd number, your own number, or both")
    P = params or json.loads(PARAMS.read_text("utf-8"))
    floor = P["floor"]["value"]
    rng = np.random.default_rng(0)
    if crowd is None:
        d = np.array(P["own_only"]["draws"])
        L = P["own_only"]["b"] * logit(own)
        S = d * (logit(own) + own_sd * rng.standard_normal(len(d)))
        w, base, note = 1.0, None, "no crowd: own view, shrunk by its fitted slope"
    else:
        s = P["crowd"].get(source, P["crowd"]["pooled"])
        c = np.clip(crowd, .005, .995)        # the range the fit saw; extremes handled by the floor
        Lc, W = logit(c), P["w"][research]
        D = np.array(s["draws"])
        L0, S0 = s["a"] + s["b"] * Lc, D[:, 0] + D[:, 1] * Lc
        base = float(np.clip(expit(L0), floor, 1 - floor))
        if own is None:
            L, S, w, note = L0, S0, 0.0, "crowd only, recalibrated"
        else:
            dev, w = logit(own) - Lc, max(W["w"], 0.0)   # a negative weight would mean "bet against yourself"
            L = L0 + w * dev
            S = S0 + np.maximum(W["draws"], 0) * (dev + own_sd * rng.standard_normal(len(D)))
            note = f"keeps {w:.0%} of your deviation from the crowd"
    f = lambda x: float(np.clip(expit(x), floor, 1 - floor))
    return Pooled(f(L), f(np.quantile(S, .05)), f(np.quantile(S, .95)), base, w, note)
