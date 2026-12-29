"""Command line for the forecasting engine.

    python forecast.py pool --crowd 0.25 --own 0.40 --research search     one question
    python forecast.py map maps/grid-storage.json                         a map of linked questions
    python forecast.py rate --events 0 --years 15 --horizon 3             "it has never happened"
    python forecast.py log "Will X?" 0.31 --crowd 0.25 --resolves 2027-06-30
    python forecast.py resolve "Will X?" yes --source URL
    python forecast.py score
"""
import argparse, sys
from pathlib import Path

from engine import ledger
from engine.core import Rate
from engine.network import ForecastMap
from engine.pool import combine
from engine.render import render


def show_map(path):
    m = ForecastMap.load(path)
    p, (lo, hi) = m.marginals(), m.target_range()
    name = {n.id: n.title for n in m.nodes}
    print(f"{m.title}\n\n  {p[m.target]:.0%}   (range from uncertain inputs {lo:.0%} to {hi:.0%})\n")
    print(f"  {'what to watch':34} {'chance':>7} {'if YES':>7} {'if NO':>7} {'info (bits)':>12}")
    for r in m.rank_drivers():
        print(f"  {name[r['id']]:34} {r['p']:7.1%} {r['if_yes']:7.0%} {r['if_no']:7.0%} {r['bits']:12.3f}")
    print("\n  unlikely but big")
    for s in m.tail_scenarios()[:3]:
        print(f"  {name[s['id']]} ({'YES' if s['value'] else 'NO'}, {s['chance']:.1%}) would move it {s['move']:+.0%} to {s['target']:.0%}")
    for a in m.audit():
        print("  CONTRADICTION", a)
    print("\n  wrote", render(m, Path(path).with_suffix(".html")))


def show_score():
    s = ledger.score()
    print(f"{s['forecasts']} logged, {s['resolved']} resolved")
    for r in s.get("rows", []):
        c = "" if r["crowd"] is None else f"   crowd {r['crowd']:.1%} -> {r['crowd_log_loss']:.3f}"
        print(f"  {'YES' if r['outcome'] else 'NO ':3} you {r['p']:.1%} -> log loss {r['log_loss']:.3f}{c}   {r['question']}")
    if "edge" in s:
        se = "" if s["edge_se"] is None else f" +/- {1.645 * s['edge_se']:.3f}"
        print(f"  edge over the crowd {s['edge']:+.3f}{se} per question (above 0 is better than the crowd)")
    print(f"  to detect a real 5-point edge you need about {ledger.questions_needed()} resolved questions")
    for r in s["open"]:
        print(f"  open: {r['p']:.1%}  resolves {r['resolves'] or '?'}  {r['question']}")


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    A = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    S = A.add_subparsers(dest="cmd", required=True)
    a = S.add_parser("pool"); a.add_argument("--crowd", type=float); a.add_argument("--own", type=float)
    a.add_argument("--source", default="metaculus", choices=["metaculus", "manifold", "polymarket", "infer", "pooled"])
    a.add_argument("--research", default="search", choices=["panel", "search", "none"])
    a = S.add_parser("map"); a.add_argument("path")
    a = S.add_parser("rate"); a.add_argument("--events", type=float, required=True)
    a.add_argument("--years", type=float, required=True); a.add_argument("--horizon", type=float, required=True)
    a = S.add_parser("log"); a.add_argument("question"); a.add_argument("p", type=float)
    a.add_argument("--crowd", type=float); a.add_argument("--own", type=float); a.add_argument("--resolves", default=""); a.add_argument("--url", default="")
    a = S.add_parser("resolve"); a.add_argument("question"); a.add_argument("outcome", choices=["yes", "no", "annulled"]); a.add_argument("--source", required=True)
    S.add_parser("score")
    a = A.parse_args()
    if a.cmd == "pool":
        print(combine(a.crowd, a.own, a.source, a.research))
    elif a.cmd == "map":
        show_map(a.path)
    elif a.cmd == "rate":
        r = Rate(a.events, a.years); lo, hi = r.interval(a.horizon)
        print(f"{r.p_by(a.horizon):.1%}  (90% {lo:.1%} to {hi:.1%})")
    elif a.cmd == "log":
        ledger.record(a.question, a.p, a.crowd, a.own, a.resolves, url=a.url); print("logged")
    elif a.cmd == "resolve":
        ledger.resolve(a.question, {"yes": 1, "no": 0, "annulled": None}[a.outcome], a.source); print("logged")
    else:
        show_score()


if __name__ == "__main__":
    main()
