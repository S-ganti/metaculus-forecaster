"""Track record: append-only log of forecasts, scored against outcomes AND against the crowd."""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np

from .core import brier, log_loss, logit

LOG = Path(__file__).resolve().parent.parent / "data" / "ledger.jsonl"


def record(question, p, crowd=None, own=None, resolves="", method="v2", made=None, url="", log=LOG, without=None):
    """without: the same forecast made without the scarcity network, to learn whether the network helps."""
    if not 0 < p < 1:
        raise ValueError("p must be strictly between 0 and 1")
    _add(dict(kind="forecast", made=made or str(date.today()), question=question, p=round(p, 4),
              crowd=crowd, own=own, resolves=resolves, method=method, url=url, **({} if without is None else dict(without=round(without, 4)))), log)


def resolve(question, outcome, source, when=None, log=LOG):
    if outcome not in (0, 1, None):
        raise ValueError("outcome is 1, 0, or None for annulled")
    if question not in {r["question"] for r in read(log) if r["kind"] == "forecast"}:
        raise ValueError(f"no forecast logged for {question!r}")
    _add(dict(kind="outcome", question=question, outcome=outcome, source=source, when=when or str(date.today())), log)


def _add(r, log):
    Path(log).parent.mkdir(exist_ok=True)
    with open(log, "a", encoding="utf-8") as f:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read(log=LOG):
    p = Path(log)
    return [json.loads(x) for x in p.read_text("utf-8").splitlines() if x.strip()] if p.exists() else []


def score(log=LOG):
    rows = read(log)
    out = {r["question"]: r for r in rows if r["kind"] == "outcome"}      # last word wins
    F = [r for r in rows if r["kind"] == "forecast"]
    S = [(r, out[r["question"]]["outcome"]) for r in F if r["question"] in out and out[r["question"]]["outcome"] is not None]
    s = dict(forecasts=len(F), resolved=len(S), open=[r for r in F if r["question"] not in out])
    if not S:
        return s
    p, y = np.array([r["p"] for r, _ in S]), np.array([o for _, o in S])
    s.update(brier=float(brier(p, y).mean()), log_loss=float(log_loss(p, y).mean()),
             rows=[dict(question=r["question"], p=r["p"], crowd=r["crowd"], outcome=o, log_loss=float(log_loss(r["p"], o)),
                        crowd_log_loss=None if r["crowd"] is None else float(log_loss(r["crowd"], o))) for r, o in S])
    d = np.array([x["crowd_log_loss"] - x["log_loss"] for x in s["rows"] if x["crowd"] is not None])
    if len(d):
        s["edge"] = float(d.mean())                # >0 = beating the crowd
        s["edge_se"] = float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else None
    n = np.array([log_loss(r["without"], o) - log_loss(r["p"], o) for r, o in S if r.get("without") is not None])
    s["network"] = dict(n=len(n), edge=float(n.mean()) if len(n) else None)         # >0 = the scarcity network helped
    return s


def questions_needed(edge_p=0.05, p=0.3, power=.8):
    """How many resolved questions before a true edge shows: the crowd says p, truth is p + edge_p."""
    t = p + edge_p
    a, b = np.log(t / p), np.log((1 - t) / (1 - p))
    mean = t * a + (1 - t) * b
    return int(np.ceil(((1.645 + .84) * np.sqrt(t * (1 - t)) * abs(a - b) / mean) ** 2))
