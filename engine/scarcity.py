"""Scarcity Equilibrium: how shortage and excess in linked domains change the chance of a break.

The framework's equations, per domain i (0 = severe scarcity, 0.5 = normal, 1 = severe excess):

    dx_i = [ -k_i (x_i - s_i) + sum_j c_ji h(d_j(t - lag_ji)) + shocks_i ] dt + noise     d = x - s
    ds_i = eta [ (s0_i - s_i) + sum_j alpha_ji d_j ] dt                                   j != i
    h(d) = tanh(3 (|d| - 0.05)) with the sign of d, and 0 inside +/-0.05

What makes it usable on a real question:
  * x is a scale with a meaning: how unusual a state is. "The worst 1 in 10" is a fixed point on it.
    A domain with public data is placed on it by comparison with its own previous five years.
  * The breaking line is not chosen. The network runs in ordinary conditions and the line is put
    where the event happens as often as the base rate says. Then it runs from today's conditions.
    So a network with nothing unusual in it returns the base rate, exactly.
  * "Ordinary conditions" are real past months, with every measured domain taken from the same month.
  * Where both ends of a link have data, its strength is estimated from that data. Recovery speeds are NOT:
    estimated ones came out so slow that shortages never faded, and made replayed forecasts much worse.
Time is in months. No network access here."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import date

import numpy as np
from scipy.stats import norm

from .core import expit, logit

SHARP, BAND, ETA, ALPHA = 3., .05, .03, .5
SETS, PER = 40, 250                                 # parameter sets x noise paths
SD = .12                                            # one typical swing, on the 0-1 scale
SCALE = {1: float(expit(norm.ppf(.9) / 2) - .5), 2: float(expit(norm.ppf(.98) / 2) - .5)}      # 1 in 10, 1 in 50
STATES = {-2: "severely short", -1: "short", 0: "normal", 1: "in excess", 2: "severely in excess"}
HALF_LIFE = {"fast": 1., "medium": 4., "slow": 18.}  # months
PULL = {1: .125, 2: .25, 3: .5}                      # typical swings the target settles at if the source stays at its worst 1 in 10.
                                                     # Twice this was too strong when real events were replayed (event_check.py)
H1 = float(np.tanh(SHARP * (SCALE[1] - BAND)))


def h(d):
    return np.sign(d) * np.tanh(SHARP * np.maximum(np.abs(d) - BAND, 0))


# ---- data -> the 0-1 scale --------------------------------------------------------------
def monthly(dates, values, how="level"):
    """Last value in each calendar month; gaps up to 3 months are carried forward. -> (month numbers, values)"""
    m = {}
    for d, v in zip(dates, values):
        m[int(d[:4]) * 12 + int(d[5:7]) - 1] = float(v)
    if not m:
        return np.array([], int), np.array([])
    k = np.arange(min(m), max(m) + 1)
    x, last, seen = np.full(len(k), np.nan), np.nan, -99
    for n, t in enumerate(k):
        if t in m:
            last, seen = m[t], t
        if t - seen <= 3:
            x[n] = last
    if how == "yoy":
        k, x = k[12:], np.where(x[:-12] > 0, x[12:] / np.where(x[:-12] > 0, x[:-12], 1) - 1, np.nan)
    return k, x


def normalise(dates, values, how="level", invert=False):
    """Compare each month with the 60 months before it (at least 36): median and spread, then a logistic squash."""
    k, x = monthly(dates, values, how)
    if how == "level" and len(x) and np.nanmin(x) > 0:
        x = np.log(x)
    if len(x) <= 36:
        return k[:0], x[:0]
    w = np.sort(np.lib.stride_tricks.sliding_window_view(np.r_[np.full(60, np.nan), x], 60)[:-1], 1)      # the 60 months before each one, gaps last
    m = np.isfinite(w).sum(1)
    row = np.arange(len(x))
    lo, hi = np.maximum(m - 1, 0) // 2, m // 2
    med = (w[row, np.minimum(lo, 59)] + w[row, np.minimum(hi, 59)]) / 2
    f = np.where(np.isfinite(w), w, 0)
    c = np.maximum(m, 1)
    sd = np.sqrt(np.maximum((f ** 2).sum(1) / c - (f.sum(1) / c) ** 2, 0))
    good = (row >= 36) & (m >= 30) & (sd > 1e-9)
    z = np.full(len(x), np.nan)
    z[good] = (x[good] - med[good]) / sd[good]
    out = expit(np.clip(z, -4, 4) / 2)
    ok = np.isfinite(out)
    return k[ok], (1 - out if invert else out)[ok]


def measured(n):
    """Current state of a domain from its data, or None."""
    if not n.get("dates"):
        return None
    k, x = normalise(n["dates"], n["values"], n.get("how", "level"), bool(n.get("invert")))
    return (k, x) if len(k) >= 24 else None


# ---- strengths: judgement first, then data ----------------------------------------------
def _design(i, src, X, lags):
    """Monthly change of i against its own gap and the lagged influence of its sources."""
    at = dict(zip(*[a.tolist() for a in X[i]]))
    S = [dict(zip(*[a.tolist() for a in X[j]])) for j in src]
    rows, y, t = [], [], []
    for m, v in at.items():
        if m + 1 in at and all(m - L in s for s, L in zip(S, lags)):
            rows.append([-(v - .5)] + [float(h(np.array(s[m - L] - .5))) for s, L in zip(S, lags)])
            y.append(at[m + 1] - v); t.append(m)
    return np.array(rows), np.array(y), t


def _post(A, y, m0, s0):
    """Linear regression that starts from the stated judgement (mean m0, sd s0) and lets data move it."""
    var = max(float(np.var(y - A @ np.linalg.lstsq(A, y, rcond=None)[0])), 1e-8)
    V = np.linalg.inv(A.T @ A / var + np.diag(1 / s0 ** 2))
    return V @ (A.T @ y / var + m0 / s0 ** 2), V, var


def _fit(nodes, edges):
    """-> per node k, sd, and per edge c (mean) with draws; edges and nodes with data on both ends are estimated."""
    X = {n["id"]: measured(n) for n in nodes}
    rng = np.random.default_rng(7)
    k0 = {n["id"]: np.log(2) / HALF_LIFE[n.get("recover") or "medium"] for n in nodes}
    c0 = {e["id"]: e["sign"] * PULL[e["strength"]] * SD * k0[e["dst"]] / H1 for e in edges}
    K = {i: k0[i] * np.exp(.4 * rng.standard_normal(SETS)) for i in k0}
    sd = {i: np.full(SETS, SD) for i in k0}
    # judged links: +/-50%, the framework's own sensitivity test
    C = {e["id"]: c0[e["id"]] * np.maximum(1 + .5 * rng.standard_normal(SETS), 0) * K[e["dst"]] / k0[e["dst"]] for e in edges}
    info, tests = {}, {}
    for n in nodes:
        i = n["id"]
        E = [e for e in edges if e["dst"] == i and X[e["src"]] is not None]
        if X[i] is None:
            continue
        lags = [int(round(e["lag"])) for e in E]
        A, y, t = _design(i, [e["src"] for e in E], X, lags)
        if len(y) < 36 or not E:
            continue
        km = 1 - np.exp(-k0[i])
        m0 = np.r_[km, [c0[e["id"]] * km / k0[i] for e in E]]
        s0 = np.r_[km, [abs(v) for v in m0[1:]]]
        b, V, var = _post(A, y, m0, s0)
        D = rng.multivariate_normal(b, V, SETS)
        for q, e in enumerate(E, 1):
            C[e["id"]] = D[:, q] * K[i] / km
            info[e["id"]] = dict(months=len(y), judged=float(m0[q] / km * H1 / SD), fitted=float(b[q] / km * H1 / SD),
                                 se=float(V[q, q] ** .5 / km * H1 / SD))
        tests[i] = _walk_forward(A, y, m0, s0)
    return X, K, sd, C, info, tests


def _walk_forward(A, y, m0, s0):
    """Next-month change, predicted using only earlier months: with the links and without them."""
    a, b, start = [], [], max(36, len(y) // 2)
    if len(y) - start < 24:
        return None
    for s in range(start, len(y), 6):
        u = slice(s, s + 6)
        a.append(A[u] @ _post(A[:s], y[:s], m0, s0)[0] - y[u])
        b.append(A[u, :1] @ _post(A[:s, :1], y[:s], m0[:1], s0[:1])[0] - y[u])
    a, b = np.concatenate(a) ** 2, np.concatenate(b) ** 2
    d, rng, bl = a - b, np.random.default_rng(1), 6
    st = rng.integers(0, len(d) - bl + 1, (1000, len(d) // bl + 1))
    ci = np.quantile(d[(st[:, :, None] + np.arange(bl)).reshape(1000, -1)[:, :len(d)]].mean(1), [.05, .95]) / b.mean()
    return dict(n=len(d), change=float(a.mean() / b.mean() - 1), lo=float(ci[0]), hi=float(ci[1]))


# ---- simulation ---------------------------------------------------------------------------
class Net:
    def __init__(self, spec, months, both):
        self.n, self.e, self.s = spec["nodes"], spec["edges"], spec["shocks"]
        self.ids = [n["id"] for n in self.n]
        self.ix = {i: k for k, i in enumerate(self.ids)}
        self.H, self.both = months, both             # both: today's state of the target is already in the base rate
        self.steps = int(np.clip(np.ceil(months / .25), 16, 200))
        self.dt = months / self.steps
        self.X, K, sd, C, self.info, self.tests = _fit(self.n, self.e)
        self.t = next(k for k, n in enumerate(self.n) if n.get("target"))
        self.side = -1 if spec["yes"] == "short" else 1
        P = lambda a: np.repeat(np.asarray(a, np.float32), PER)
        N = SETS * PER
        self.K = np.stack([P(K[i]) for i in self.ids])
        self.sd = np.stack([P(sd[i]) for i in self.ids])
        self.C = np.stack([P(C[e["id"]]) for e in self.e]) if self.e else np.zeros((0, N), np.float32)
        r = np.random.default_rng(11)
        self.z0 = r.standard_normal((len(self.n), N), np.float32)
        self.Z = r.standard_normal((self.steps, len(self.n), N), np.float32)
        self.u, self.when = r.random((len(self.s), N)), r.integers(0, self.steps, (len(self.s), N))
        self.past = None
        have = [k for k, i in enumerate(self.ids) if self.X[i] is not None]
        if have:                                             # real months, all domains taken from the same month
            M = sorted(set.union(*[set(self.X[self.ids[k]][0].tolist()) for k in have]))
            A = np.full((len(self.ids), len(M)), np.nan)
            for k in have:
                A[k, np.searchsorted(M, self.X[self.ids[k]][0])] = self.X[self.ids[k]][1]
            self.past = A[:, r.integers(0, len(M), N)]
        self.state, self.how = [], []
        for n in self.n:
            m = self.X[n["id"]]
            if n.get("state") == "data" and m is not None:
                self.state.append(float(m[1][-1])); self.how.append("data")
            elif n.get("state") in (None, "", "data"):
                self.state.append(None); self.how.append("unknown")
            else:
                v = int(n["state"])
                self.state.append(.5 + np.sign(v) * SCALE[abs(v)] if v else .5); self.how.append("judged")

    def run(self, today, hold=None, force=None, power=1., line=None):
        """One world. today=False is ordinary conditions. -> (start, furthest, end) of the target on the YES side, mean paths"""
        n, N, dt = len(self.n), SETS * PER, self.dt
        x = .5 + self.sd * self.z0
        if self.past is not None:
            x = np.where(np.isfinite(self.past), self.past, x)
        for k, v in enumerate(self.state):
            if v is not None and (today or self.both and k == self.t):
                x[k] = v + (.25 * SD * self.z0[k] if self.how[k] == "judged" else 0)
        if line is not None and today and not self.both and self.state[self.t] is not None:
            edge = line - self.side * .25 * SD             # it has not broken yet, so it starts no further than the edge
            x[self.t] = np.minimum(x[self.t], edge) if self.side > 0 else np.maximum(x[self.t], edge)
        x = np.clip(x, 0, 1).astype(np.float32)
        s = np.full((n, N), .5, np.float32)
        if hold is not None:
            x[hold] = .5
        lag = [int(round(e["lag"] / dt)) for e in self.e]
        src, dst = [self.ix[e["src"]] for e in self.e], [self.ix[e["dst"]] for e in self.e]
        ad = [ALPHA * e["sign"] if e.get("adapt") else 0. for e in self.e]
        D = np.empty((self.steps + 1, n, N), np.float32); D[0] = x - s
        start = x[self.t].copy(); far = np.full(N, -np.inf, np.float32); mean = [x.mean(1)]
        decay, spread = np.exp(-self.K * dt), self.sd * np.sqrt(1 - np.exp(-2 * self.K * dt))
        hit = [self.u[q] < ((force or {}).get(q, w["now"] if today else w["usual"])) for q, w in enumerate(self.s)]
        for t in range(self.steps):
            push = np.zeros((n, N), np.float32)
            for q, _ in enumerate(self.e):
                push[dst[q]] += power * self.C[q] * h(D[max(0, t - lag[q]), src[q]])
            for q, w in enumerate(self.s):
                k, size = self.ix[w["node"]], w["dir"] * SCALE[w["size"]]
                x[k] += size * (hit[q] & (self.when[q] == t))
                if w["lasting"]:
                    push[k] += self.K[k] * size * (hit[q] & (self.when[q] <= t))
            goal = s + push / self.K
            x = np.clip(goal + (x - goal) * decay + spread * self.Z[t], 0, 1).astype(np.float32)
            for q, a in enumerate(ad):
                if a:
                    s[dst[q]] += ETA * dt * a * D[t, src[q]]
            s = np.clip(s + ETA * dt * (.5 - s), 0, 1)
            if hold is not None:
                x[hold] = s[hold] = .5
            D[t + 1] = x - s
            far = np.maximum(far, self.side * x[self.t])
            mean.append(x.mean(1))
        return dict(start=self.side * start, far=far, end=self.side * x[self.t], mean=np.array(mean))


def _share(w, L, touch):
    """Chance of the event for line L (one per parameter set), and per set."""
    L = np.repeat(L, PER)
    if not touch:
        y, ok = w["end"] >= L, np.ones(len(L), bool)
    else:
        ok = w["start"] < L                                   # the event has not already happened
        y = ok & (w["far"] >= L)
    a, b = y.reshape(SETS, PER).sum(1), ok.reshape(SETS, PER).sum(1)
    return y.sum() / max(ok.sum(), 1), (a + .5) / (b + 1)


def _line(w, p, touch):
    """The breaking line that makes ordinary conditions produce the base rate p. One z for all sets, one line per set."""
    E = (w["far"] if touch else w["end"]).reshape(SETS, PER)
    m, s = E.mean(1), E.std(1) + 1e-6
    grid = np.linspace(6, -4, 161)
    f = np.array([_share(w, m + z * s, touch)[0] for z in grid])
    j = int(np.argmax(f >= p)) if (f >= p).any() else int(np.argmax(f))
    a, b = grid[max(j - 1, 0)], grid[j]
    for _ in range(12):
        c = (a + b) / 2
        a, b = (a, c) if _share(w, m + c * s, touch)[0] >= p else (c, b)
    return m + b * s


# ---- one question ---------------------------------------------------------------------------
def clean(spec):
    """Check what came from the page, and refuse what cannot be computed."""
    N = [n for n in spec.get("nodes", []) if str(n.get("name", "")).strip()]
    ids = [n["id"] for n in N]
    if not 2 <= len(N) <= 14 or len(set(ids)) != len(ids):
        raise ValueError("The scarcity network needs 2 to 14 named domains.")
    if sum(bool(n.get("target")) for n in N) != 1:
        raise ValueError("Mark one domain in the scarcity network as the one the question is about.")
    if spec.get("yes") not in ("short", "excess"):
        raise ValueError("Say whether YES means a shortage or an excess.")
    nodes = []
    for n in N:
        st = n.get("state")
        if st not in (None, "", "data"):
            st = int(st)
            if st not in STATES:
                raise ValueError(f"unknown state for {n['name']}")
        if n.get("recover", "medium") not in HALF_LIFE:
            raise ValueError(f"unknown recovery speed for {n['name']}")
        nodes.append({**n, "state": st})
    edges, seen = [], set()
    for q, e in enumerate(spec.get("edges", [])):
        if e["src"] not in ids or e["dst"] not in ids:
            continue
        if e["src"] == e["dst"]:
            raise ValueError("A domain cannot link to itself: it would chase its own shortage.")
        if (e["src"], e["dst"]) in seen:
            raise ValueError("Two links join the same pair of domains in the same direction. Keep one.")
        seen.add((e["src"], e["dst"]))
        lag = float(e.get("lag", 1))
        if int(e["strength"]) not in PULL or int(e["sign"]) not in (-1, 1) or not 0 <= lag <= 60:
            raise ValueError("A link has a strength, direction or delay that is out of range.")
        edges.append({**e, "id": q, "strength": int(e["strength"]), "sign": int(e["sign"]), "lag": lag})
    shocks = []
    for w in spec.get("shocks", []):
        if not str(w.get("what", "")).strip():
            continue
        a, b = float(w["now"]), float(w["usual"])
        if w["node"] not in ids or not (0 <= a <= 1 and 0 <= b <= 1) or int(w["dir"]) not in (-1, 1) or int(w["size"]) not in SCALE:
            raise ValueError(f"The possible shock '{w['what']}' is not filled in correctly.")
        shocks.append({**w, "now": a, "usual": b, "dir": int(w["dir"]), "size": int(w["size"]), "lasting": bool(w.get("lasting", True))})
    return dict(yes=spec["yes"], nodes=nodes, edges=edges, shocks=shocks)


def loops(net):
    """Closed loops: sign, delay, and gain just past the threshold. Gain divides each link by the
    recovery speed of the domain it enters, because that is what decides whether a loop runs away."""
    c, k, adj, out, seen = net.C.mean(1), net.K.mean(1), {}, [], set()
    for q, e in enumerate(net.e):
        adj.setdefault(e["src"], []).append((q, e))
    def walk(start, at, path, used):
        for q, e in adj.get(at, []):
            if e["dst"] == start:
                key = frozenset(used + [q])
                if key not in seen:
                    seen.add(key)
                    g = np.prod([c[u] * SHARP / k[net.ix[net.e[u]["dst"]]] for u in used + [q]])
                    out.append(dict(path=path + [start], kind="reinforcing" if g > 0 else "balancing", gain=float(abs(g)),
                                    lag=float(sum(net.e[u]["lag"] for u in used + [q]))))
            elif e["dst"] not in path and len(path) < 8 and len(out) < 40:
                walk(start, e["dst"], path + [e["dst"]], used + [q])
    for s in adj:
        walk(s, s, [s], [])
    return sorted(out, key=lambda z: -z["gain"])[:8]


def forecast(spec, base, lo, hi, close, asof, touch=True, conditional=False, quick=False):
    """base: chance of YES in ordinary conditions, with its range. conditional=True when the base rate
    already starts from the target's value today (a price question), so only the other domains add news."""
    spec = clean(spec)
    months = (date.fromisoformat(close) - date.fromisoformat(asof)).days / 30.44
    if months <= 0:
        raise ValueError("the question has already closed")
    net = Net(spec, months, conditional)
    w0 = net.run(False)
    L = _line(w0, base, touch)
    mid = float(np.median(L)) * net.side
    p0 = _share(w0, L, touch)[0]
    if quick:                                           # scarcity_check.py: the number only
        q = _share(net.run(True, line=mid), L, touch)[0]
        return float(expit(logit(base) + logit(np.clip(q, .002, .998)) - logit(np.clip(p0, .002, .998))))
    jobs = {"now": {}}
    for k, n in enumerate(net.n):
        if k != net.t:
            jobs["hold", k] = dict(hold=k)
    for q, w in enumerate(net.s):
        jobs["yes", q], jobs["no", q] = dict(force={q: 1.1}), dict(force={q: 0.})
    def one(a):
        return net.run(True, line=mid, **a)
    def scaled(f):
        l = _line(net.run(False, power=f), base, touch)
        return _share(net.run(True, power=f, line=float(np.median(l)) * net.side), l, touch)[0]
    with ThreadPoolExecutor(4) as ex:
        half, more = ex.submit(scaled, .5), ex.submit(scaled, 1.5)
        W = {j: ex.submit(one, a) for j, a in jobs.items()}
        W = {j: f.result() for j, f in W.items()}
        half, more = half.result(), more.result()
    # the network's effect is a shift in log-odds; adding it to the base keeps "nothing unusual" exactly at the base
    fix = lambda q: float(expit(logit(base) + logit(np.clip(q, .002, .998)) - logit(np.clip(p0, .002, .998))))
    f = lambda w: fix(_share(w, L, touch)[0])
    now = W["now"]
    p = f(now)
    # how much the shift differs between parameter sets, read at a commoner event so that counting noise does not swamp it
    R = L if .15 <= base <= .85 else _line(w0, float(np.clip(base, .15, .85)), touch)
    sets = logit(_share(now, R, touch)[1]) - logit(_share(w0, R, touch)[1])
    sets += logit(p) - logit(base) - sets.mean()
    rng = np.random.default_rng(5)
    b = logit(base) + np.where((z := rng.standard_normal(4000)) < 0, z * (logit(base) - logit(lo)) / 1.645, z * (logit(hi) - logit(base)) / 1.645)
    r = np.quantile(expit(b + rng.choice(sets, 4000)), [.05, .95])
    gap = (now["mean"] - w0["mean"]) / SD                        # steps+1 x domains, in typical swings
    dom = []
    for k, n in enumerate(net.n):
        g = gap[:, k]
        j = int(np.argmax(np.abs(g)))
        first = int(np.argmax(np.abs(g) >= abs(g[j]) / 2))
        dom.append(dict(id=n["id"], name=n["name"], target=k == net.t, state=net.state[k], how=net.how[k], push=float(g[j]), when=first * net.dt,
                        end=float(g[-1]), p_if_normal=None if k == net.t else f(W["hold", k])))
    out = dict(p=p, lo=float(min(r[0], p)), hi=float(max(r[1], p)), base=base, months=months, touch=touch, yes=spec["yes"], line=mid,
               domains=dom, half=fix(half), more=fix(more),
               shocks=[dict(what=w["what"], node=w["node"], now=w["now"], usual=w["usual"], p_yes=f(W["yes", q]), p_no=f(W["no", q])) for q, w in enumerate(net.s)],
               loops=loops(net), links=[dict(src=e["src"], dst=e["dst"], sign=e["sign"], strength=e["strength"], assumed=e["sign"] * PULL[e["strength"]], lag=e["lag"], why=e.get("why", ""), pull=float(net.C[q].mean() / net.K[net.ix[e["dst"]]].mean() * H1 / SD),
                                             fit=net.info.get(e["id"])) for q, e in enumerate(net.e)],
               test=net.tests.get(net.ids[net.t]), tests={k: v for k, v in net.tests.items() if v},
               at_edge=bool(touch and not conditional and net.state[net.t] is not None and net.side * net.state[net.t] >= net.side * mid - .25 * SD))
    return out
