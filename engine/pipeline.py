"""One question in, one report out. No network access here: everything comes from `inputs`, so a
saved run can be recomputed later and must give the same number."""
from __future__ import annotations

import hashlib
import json
from datetime import date

import numpy as np

from . import linked, scarcity, series
from .core import Evidence, Rate, ReferenceClass, expit, logit, update
from .pool import PARAMS, combine

# "How much more likely would you see this if the answer is YES?" → (chance if YES, chance if NO)
STRENGTH = {1: (.55, .45), 2: (.65, .35), 3: (.80, .20), 4: (.95, .05)}
SAID = {1: "slightly", 2: "clearly", 3: "strongly", 4: "almost decisively"}
MIN_PANEL = 5


def _num(v, name, lo=0., hi=1.):
    try:
        v = float(v)
    except (TypeError, ValueError):
        raise ValueError(f"{name} is missing or not a number")
    if not (np.isfinite(v) and lo < v < hi):
        raise ValueError(f"{name} must be between {lo:g} and {hi:g}")
    return v


def outside_view(o, close, v=3):
    """-> dict(p, lo, hi, title, working[, series]) or None"""
    kind = (o or {}).get("kind", "none")
    if kind == "none":
        return None
    if kind == "series":
        s = series.forecast(o["dates"], o["values"], o.get("target") or close, float(o["level"]),
                            o.get("direction", "above"), bool(o.get("touch")), o.get("how", "level"), cfg=None if v >= 3 else series.OLD)
        way = f"{o.get('direction', 'above')} {float(o['level']):,g} " + ("at any point by" if o.get("touch") else "on") + f" {o.get('target') or close}"
        return dict(p=s["p"], lo=s["lo"], hi=s["hi"], series=s, title=f"{o.get('name') or o.get('symbol')}: {way}", working=[
            f"{s['points']:,} data points to {s['last_date']}, last value {s['last']:,.{0 if abs(s['last']) >= 1000 else 4}f}; {s['steps']} steps to the target date",
            f"Past windows of the same length: {s['history']:.1%} ended up there ({s['windows']:,} windows, about {s['independent_windows']:g} independent)",
            f"{series.PATHS:,} simulated paths at today's volatility ({s['vol_ratio']:.2f}x its long-run level): {s['volatility']:.1%}",
            f"Averaged in log-odds: {s['p']:.1%}"])
    if kind == "rate":
        k, yrs = _num(o.get("events"), "number of past events", -1, 1e6), _num(o.get("years"), "years watched", 0, 1e5)
        t = (date.fromisoformat(close) - date.fromisoformat(o["asof"])).days / 365.25
        if t <= 0:
            raise ValueError("the question has already closed")
        r = Rate(k, yrs)
        lo, hi = r.interval(t)
        return dict(p=r.p_by(t), lo=lo, hi=hi, title=f"{k:g} events in {yrs:g} years, over the next {t:.2f} years", working=[
            f"1 - ({yrs:g} / ({yrs:g} + {t:.2f})) ^ ({k:g} + 0.5) = {r.p_by(t):.1%}", "The rate itself is treated as uncertain, so zero past events never gives zero"])
    if kind == "cases":
        k, n = _num(o.get("k"), "cases that ended YES", -1, 1e6), _num(o.get("n"), "similar cases", 0, 1e6)
        r = ReferenceClass(k, n)
        lo, hi = r.interval()
        return dict(p=r.mean, lo=lo, hi=hi, title=f"{k:g} of {n:g} similar cases ended YES", working=[f"({k:g} + 0.5) / ({n:g} + 1) = {r.mean:.1%}"])
    raise ValueError(f"unknown outside view {kind!r}")


def _solve(i, out, params=None, skip=None, crowd_mult=1., w=None, outside=None):
    """The whole calculation for one set of inputs. Returns the final Pooled plus each stage."""
    crowd = None if i.get("crowd") is None else float(expit(logit(i["crowd"]) + np.log(crowd_mult)))
    ev = [e for n, e in enumerate(i["evidence"]) if n != skip]
    base = outside if outside is not None else out["p"] if out else None
    start = base if base is not None else crowd if ev else None
    model = None
    if start is not None and (base is not None or ev):
        model = update(start, ev)
    passes = list(i["passes"]) + ([model] if model is not None else [])
    own = float(expit(np.median(logit(np.array(passes))))) if passes else None
    done = bool(ev or out or i["passes_researched"])
    mode = "panel" if len(passes) >= MIN_PANEL and done else "search" if done else "none"
    if out and len(passes) == 1:
        sd = float(np.clip((logit(out["hi"]) - logit(out["lo"])) / 3.29, .2, 1.5))
    else:
        sd = float(np.clip(np.std(logit(np.array(passes))), .3, 1.5)) if len(passes) > 1 else .5
    if own is None and crowd is None:
        raise ValueError("Nothing to forecast from yet. Give a crowd number, past data, a base rate, or your own estimate.")
    P = params
    if w is not None:
        P = json.loads(json.dumps(params)); P["w"][mode]["w"] = w
    r = combine(crowd, own, i.get("platform", "pooled"), mode, sd, P)
    return dict(r=r, base=base, start=start, model=model, own=own, mode=mode, n=len(passes), crowd=crowd, sd=sd)


def _net_lines(se, base):
    name = {d["id"]: d["name"] for d in se["domains"]}
    known = [d for d in se["domains"] if d["state"] is not None]
    L = [f"{len(se['domains'])} domains, {len(se['links'])} links, possible shocks: {len(se['shocks'])}; {scarcity.SETS * scarcity.PER:,} simulated paths over {se['months']:.1f} months",
         f"Ordinary conditions: breaking line placed at {se['line']:.3f} on the 0 to 1 scale, where the event happens {base:.1%} of the time, the same as the base rate"]
    L += [f"Today: {d['name']} at {d['state']:.2f} ({'measured' if d['how'] == 'data' else 'your judgement'})" for d in known] or ["No domain has a known state, so today looks like ordinary conditions"]
    for l in se["links"]:
        f = l["fit"]
        if f:
            L.append(f"Link {name[l['src']]} → {name[l['dst']]}: {f['judged']:+.2f} assumed, {f['fitted']:+.2f} (± {1.645 * f['se']:.2f}) after {f['months']} months of data")
    return L + [f"Same network from today's conditions: {base:.1%} → {se['p']:.1%} (range {se['lo']:.1%} to {se['hi']:.1%})"] + (
        [f"Share of that shift kept: {se['keep']:.0%} → {se['kept']:.1%}"] if se["keep"] < 1 else [])


def _net_limits(se, net, ev):
    L = [net["evidence"]] if net.get("evidence") else []
    L += ["Your own track record will also test the scarcity network: the report keeps the forecast without it."]
    n = sum(1 for l in se["links"] if not l["fit"])
    if n:
        L.append(f"{n} of {len(se['links'])} links use judged strengths, not measured ones. A domain left out of the network cannot affect the result.")
    if all(d["state"] is None for d in se["domains"]) and not se["shocks"]:
        L.append("No domain was given a state, so the scarcity step changed nothing.")
    if se["at_edge"]:
        L.append("You put the main domain at or past its breaking line, yet the event has not happened. Check that state: it drives the result.")
    t = se["test"]
    if t and t["lo"] > 0:
        L.append("On past data the links made next-month predictions of this number worse. Give the scarcity step less trust here.")
    elif t and t["hi"] >= 0:
        L.append("On past data the links did not clearly improve next-month predictions of this number.")
    if any(l["gain"] >= 1 and l["kind"] == "reinforcing" for l in se["loops"]):
        L.append("One loop is strong enough to run away once it starts, so small changes in its links matter a lot.")
    if ev:
        L.append("If a headline is also the reason for a domain's state or a shock, it has been counted twice.")
    return L


def run(inputs):
    raw = PARAMS.read_text("utf-8")
    params, q = json.loads(raw), inputs["question"]
    close = q["close"]
    ev = []
    for e in inputs.get("evidence", []):
        s = int(e["strength"])
        if not s:
            continue
        if abs(s) not in STRENGTH:
            raise ValueError("evidence strength must be -4 to 4")
        a, b = STRENGTH[abs(s)] if s > 0 else STRENGTH[abs(s)][::-1]
        ev.append(Evidence(e["what"], a, b, float(e.get("reliability", .8)), (e.get("group") or "").strip().lower(), e.get("source", ""), e.get("date", "")))
    i = dict(crowd=None if inputs.get("crowd") in (None, "") else _num(inputs["crowd"], "crowd forecast"),
             platform=inputs.get("platform", "pooled"), evidence=ev,
             passes=[_num(p, "your estimate") for p in inputs.get("passes", [])], passes_researched=bool(inputs.get("passes_researched")))
    out = outside_view(inputs.get("outside"), close, inputs.get("v", 2))
    net, se = inputs.get("scarcity"), None
    if net:
        if not out:
            raise ValueError("The scarcity model needs a base rate to set its scale. Fill in what the past says, or turn the scarcity step off.")
        priced = bool(out.get("series"))
        se = scarcity.forecast(net, out["p"], out["lo"], out["hi"], (inputs["outside"].get("target") if priced else None) or close, inputs["asof"],
                               touch=bool(inputs["outside"].get("touch")) if priced else True, conditional=priced)
        # keep: the share of the network's shift that is used. scarcity_check.py measures it for published numbers
        keep = 1. if net.get("keep") is None else float(net["keep"])
        if not 0 <= keep <= 1:
            raise ValueError("the share of the network's shift must be between 0 and 1")
    past = out
    kept = lambda p, b=None: float(expit(logit(past["p"] if b is None else b) * (1 - keep) + logit(p) * keep))
    if se:
        out = {**out, "p": kept(se["p"]), "lo": kept(se["lo"], past["lo"]), "hi": kept(se["hi"], past["hi"])}
        se.update(keep=keep, kept=out["p"])
    s = _solve(i, out, params)
    r = s["r"]

    # ---- the path of the number
    path = []
    if s["base"] is not None:
        path.append(dict(label="Past data" if out.get("series") else "Base rate", p=past["p"]))
    if se:
        path.append(dict(label="After Scarcity Equilibrium", p=se["kept"]))
    if ev:
        path.append(dict(label="After the evidence" if s["base"] is not None else "Crowd, then the evidence", p=s["model"]))
    if i["passes"]:
        path.append(dict(label=f"Middle of {s['n']} estimates" if s["n"] > 1 else "Your estimate", p=s["own"]))
    if s["crowd"] is not None:
        path.append(dict(label="Crowd", p=s["crowd"]))
        path.append(dict(label="Crowd, corrected for its usual bias", p=r.crowd_only))
    path.append(dict(label="Final forecast", p=r.p))

    # ---- working, in order
    work = []
    if out:
        work.append(dict(title="Start from " + ("past data" if out.get("series") else "the base rate"), lines=[out["title"]] + out["working"]))
    if se:
        work.append(dict(title="Run the Scarcity Equilibrium network", lines=_net_lines(se, past["p"])))
    elif not out and ev and s["crowd"] is not None:
        work.append(dict(title="Start from the crowd", lines=[f"No past data or base rate was given, so the evidence moves the crowd's own {s['crowd']:.1%}"]))
    if ev:
        g = {}
        for n, e in enumerate(ev):
            g.setdefault(e.group or f"_{n}", []).append(e)
        L = [f"{e.what[:110]}: {e.p_if_yes:.0%} likely if YES, {e.p_if_no:.0%} if NO, reliability {e.reliability:.0%} → log-odds {e.shift:+.2f}" for e in ev]
        L += [f"'{k}' has {len(v)} related facts: total divided by {1 + (len(v) - 1) * .7:.1f} so one story is not counted {len(v)} times" for k, v in g.items() if len(v) > 1]
        work.append(dict(title="Apply the evidence", lines=L + [f"{s['start']:.1%} → {s['model']:.1%}"]))
    if i["passes"]:
        work.append(dict(title="Add direct estimates", lines=["Entered: " + ", ".join(f"{p:.0%}" for p in i["passes"]) + (f"; plus the {s['model']:.1%} worked out above" if s["model"] is not None else ""),
                                                             f"Median in log-odds: {s['own']:.1%}"]))
    if s["crowd"] is None:
        o = params["own_only"]
        work.append(dict(title="No crowd to compare with", lines=[f"log-odds x {o['b']:.2f} (fitted on {o['n']} questions): {s['own']:.1%} → {r.p:.1%}",
                                                                 "This is the least tested mode. A crowd number would improve it"]))
    else:
        c = params["crowd"].get(i["platform"], params["crowd"]["pooled"])
        L = [f"{i['platform'].capitalize()} correction, fitted on {c['n']:,} resolved questions: log-odds = {c['a']:+.2f} + {c['b']:.2f} x crowd: {s['crowd']:.1%} → {r.crowd_only:.1%}"]
        if s["own"] is not None:
            W, how = params["w"][s["mode"]], {"panel": f"median of {s['n']} estimates", "search": "one researched view", "none": "no research behind it"}[s["mode"]]
            dev = logit(s["own"]) - logit(np.clip(s["crowd"], .005, .995))
            L += [f"Your view differs from the crowd by {dev:+.2f} in log-odds",
                  f"Share kept: {r.w:.0%} ({how}; fitted on {W['n']:,} resolved questions)",
                  f"{r.crowd_only:.1%} moved by {r.w:.2f} x {dev:+.2f} → {r.p:.1%}"]
        work.append(dict(title="Combine with the crowd", lines=L))

    # ---- what would move it
    sens, P = [], lambda **k: _solve(i, out, params, **k)["r"].p
    add = lambda label, a, b=None: sens.append(dict(label=label, lo=min(a, b if b is not None else r.p), hi=max(a, b if b is not None else r.p)))
    if se:
        for d in se["domains"]:
            if d["p_if_normal"] is not None and abs(d["p_if_normal"] - se["p"]) > .002:
                add(f"{d['name']}: held at normal", P(outside=kept(d["p_if_normal"])))
        for w in se["shocks"]:
            add(f"{w['what'][:60]}: ruled out, or certain", P(outside=kept(w["p_no"])), P(outside=kept(w["p_yes"])))
        add("Links half as strong, or half as strong again", P(outside=kept(se["half"])), P(outside=kept(se["more"])))
        add("Network ignored, or used in full", P(outside=past["p"]), P(outside=se["p"]))
        add("Scarcity result at the ends of its range", P(outside=out["lo"]), P(outside=out["hi"]))
    elif out:
        add("Past data at the ends of its range" if out.get("series") else "Base rate at the ends of its range", P(outside=out["lo"]), P(outside=out["hi"]))
    if s["crowd"] is not None:
        add("Crowd odds a third lower or higher", P(crowd_mult=.75), P(crowd_mult=4 / 3))
        if s["own"] is not None and s["mode"] != "none":
            d = np.quantile(np.maximum(params["w"][s["mode"]]["draws"], 0), [.05, .95])
            add(f"Trust in your view, {d[0]:.0%} or {d[1]:.0%}", P(w=d[0]), P(w=d[1]))
    for n, e in enumerate(ev):
        try:
            add("Without: " + e.what[:70], P(skip=n))
        except ValueError:
            pass
    sens.sort(key=lambda z: z["lo"] - z["hi"])

    # ---- what a reader should hold against it
    lim, bt = [], (out or {}).get("series", {}).get("backtest")
    if s["crowd"] is None:
        lim.append("No crowd number was used. Crowds are hard to beat, so treat this as a first draft.")
    elif s["own"] is None:
        lim.append("This is the crowd's number with a small correction. No independent view was added.")
    elif s["mode"] == "none":
        lim.append("Your estimate had no research behind it, so it was given no weight. In tests, unresearched views made forecasts worse.")
    else:
        lim.append("The gain from adding your own view to the crowd is positive in tests but not yet proven (see AUDIT.md).")
        if s["mode"] != "none" and out:
            lim.append("The share kept was measured on forecasters who had seen the crowd's number. Your past-data figure has not, and there is no test data for that case.")
        ends = sorted((s["own"], s["crowd"]))
        if s["mode"] != "none" and not ends[0] - .001 <= r.p <= ends[1] + .001:
            lim.append(f"The forecast ({r.p:.1%}) is outside the span between your view and the crowd ({ends[0]:.1%} to {ends[1]:.1%}). The bias correction and your disagreement push the same way, so the two may be counting one thing twice.")
    if s["mode"] == "search" and s["crowd"] is not None:
        lim.append(f"A panel does better than one view. Add separate estimates until there are {MIN_PANEL}.")
    if se:
        lim += _net_limits(se, net, bool(ev))
    if ev:
        lim.append("How strongly each fact counts is your judgement, not a measurement.")
    if out and out.get("series"):
        lim.append("The data model assumes the future resembles the past. It does not know about scheduled events or news.")
        if inputs["outside"].get("touch"):
            lim.append("It uses one value per day, so a brief touch within a day is missed. The true chance of a touch is a little higher.")
        if bt["n"] == 0:
            lim.append("There was not enough history to test this method on this series.")
        elif bt["diff_90"][0] > 0:
            lim.append("On this series the method did worse than a simple normal model. Give it less trust.")
    if abs(date.fromisoformat(inputs["asof"]).toordinal() - date.fromisoformat(inputs.get("crowd_asof") or inputs["asof"]).toordinal()) > 3:
        lim.append(f"The crowd number is from {inputs['crowd_asof']}. Check the live page before relying on it.")
    more = dict(scarcity={**se, "without": P(outside=past["p"])}) if se else {}
    if inputs.get("linked"):
        more["linked"] = linked.linked(inputs["linked"], q.get("title") or "This question", r.p)
    if inputs.get("v", 0) >= 3 and past and past.get("series"):
        o = inputs["outside"]
        x = series.measure(o["dates"], o["values"], o.get("how", "level"))[1]
        rate = o.get("how") == "yoy" or str(o.get("symbol", "")).upper().startswith("FRED:") and np.median(x) < 30        # percentages move in points
        more["extremes"] = linked.extremes(x, not rate)
    return dict(p=r.p, lo=r.lo, hi=r.hi, crowd=s["crowd"], own=s["own"], **more, mode=s["mode"], weight=r.w, path=path, work=work, sensitivity=sens, limits=lim,
                outside=None if not past else {k: v for k, v in past.items() if k != "working"},
                params=dict(sha256=hashlib.sha256(raw.replace("\r\n", "\n").encode()).hexdigest(), fitted_on=params["fitted_on"]))
