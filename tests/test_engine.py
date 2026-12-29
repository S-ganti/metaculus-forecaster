"""python -m unittest discover tests"""
import json, math, sys, tempfile, unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine import ledger
from engine.cascade import Link, Stress, hazard_ratio, loops, simulate
from engine.core import Evidence, Rate, ReferenceClass, expit, logit, update
from engine.network import Edge, ForecastMap, Node
from engine.pool import combine
from engine.tails import fit_tail, quantile_forecast

PAR = {"floor": {"value": .0026}, "own_only": {"b": .9, "draws": [.9] * 50},
       "crowd": {"metaculus": {"a": 0, "b": 1, "draws": [[0, 1]] * 50}, "pooled": {"a": 0, "b": 1, "draws": [[0, 1]] * 50}},
       "w": {"search": {"w": .5, "draws": [.5] * 50}, "none": {"w": -.1, "draws": [-.1] * 50}}}


class Core(unittest.TestCase):
    def test_rate_never_happened(self):
        self.assertAlmostEqual(Rate(0, 15).p_by(3), 1 - (15 / 18) ** .5)
        self.assertAlmostEqual(Rate(5000, 10000).p_by(1), 1 - math.exp(-.5), 3)       # lots of data -> Poisson

    def test_reference_class(self):
        lo, hi = ReferenceClass(3, 12).interval()
        self.assertTrue(lo < ReferenceClass(3, 12).mean < hi)
        with self.assertRaises(ValueError):
            ReferenceClass(5, 3)

    def test_evidence(self):
        e = Evidence("x", .6, .2, reliability=1)
        self.assertAlmostEqual(update(.5, [e]), .75)                                   # odds x3
        self.assertAlmostEqual(Evidence("x", .6, .2, reliability=0).shift, 0)
        same = [Evidence("x", .6, .2, 1, "g")] * 10
        self.assertAlmostEqual(update(.5, same, rho=1), .75)                           # ten copies = one fact
        self.assertGreater(update(.5, same, rho=0), .99)


class Pool(unittest.TestCase):
    def test_deviation(self):
        self.assertAlmostEqual(combine(.2, .2, params=PAR).p, .2)                      # agreement changes nothing
        self.assertAlmostEqual(logit(combine(.2, .5, params=PAR).p), logit(.2) / 2)
        self.assertAlmostEqual(combine(.2, .9, research="none", params=PAR).p, .2)     # negative weight clamps to 0

    def test_floor_and_shipped_params(self):
        self.assertGreaterEqual(combine(.001, .0001, params=PAR).p, .0026)
        r = combine(.25, .4)
        self.assertTrue(r.lo < r.p < r.hi)


class Network(unittest.TestCase):
    def net(self):
        return ForecastMap([Node("a", p=.3), Node("b", p=.2), Node("c", p=.6), Node("t", p=.4)],
                           [Edge("a", "b", 4), Edge("a", "t", 3), Edge("b", "t", 8), Edge("c", "t", .3)], "t")

    def test_forecasts_hold_at_rest(self):
        for k, v in dict(a=.3, b=.2, c=.6, t=.4).items():
            self.assertAlmostEqual(self.net().marginals()[k], v, 6)

    def test_total_probability_and_direction(self):
        m = self.net()
        y, n = m.marginals({"a": True})["t"], m.marginals({"a": False})["t"]
        self.assertAlmostEqual(.3 * y + .7 * n, .4, 6)
        self.assertGreater(y, n)
        self.assertLess(m.marginals({"c": True})["t"], .4)

    def test_see_vs_do(self):
        m = self.net()
        self.assertGreater(m.marginals({"b": True})["a"], .3)                          # learning b is news about a
        self.assertAlmostEqual(m.marginals(do={"b": True})["a"], .3, 6)                # forcing b is not

    def test_rejects(self):
        with self.assertRaises(ValueError):
            ForecastMap([Node("a", p=.3), Node("b", p=.2)], [Edge("a", "b", 2), Edge("b", "a", 2)], "b")

    def test_audit(self):
        m = ForecastMap([Node("a", p=.5), Node("t", p=.4)], [Edge("a", "t", 3, p_if_yes=.9, p_if_no=.7)], "t")
        self.assertEqual(len(m.audit()), 1)


class Cascade(unittest.TestCase):
    def test_no_links_matches_formula(self):
        r = simulate([Stress("a", Rate(4000, 40000))], [], 12, 200, 500)
        self.assertAlmostEqual(r.p("a"), 1 - math.exp(-1.2), 1)

    def test_lag(self):
        n = [Stress("a", Rate(0, 1e9), on_now=True), Stress("b", Rate(1e4, 1e6))]
        r = simulate(n, [Link("a", "b", 1e4, lag=3, sd=0)], 6, 50, 50)
        self.assertLess(r.p("b", 3), .1); self.assertGreater(r.p("b", 4), .95)

    def test_range_survives_more_runs(self):
        n = [Stress("a", Rate(2, 100))]
        w = [np.diff(simulate(n, [], 12, 300, k).range("a"))[0] for k in (100, 1000)]
        self.assertGreater(w[1], .6 * w[0])                                            # parameter uncertainty, not run count

    def test_loops(self):
        L = loops([Link("a", "b", 3), Link("b", "a", .5, 2)])
        self.assertEqual((len(L), L[0][1], L[0][3]), (1, "balancing", 4))

    def test_hazard_ratio_interval_covers(self):
        """Known truth (x3), small counts like the real data: the 90% interval must cover it ~90%."""
        rng, hit, est = np.random.default_rng(0), 0, []
        for _ in range(3000):
            hr, sd = hazard_ratio(rng.poisson(12), 200, rng.poisson(4), 200)
            est.append(np.log(hr)); hit += abs(np.log(hr) - np.log(3)) < 1.645 * sd
        self.assertAlmostEqual(np.mean(est), np.log(3), delta=.05)
        self.assertAlmostEqual(hit / 3000, .9, delta=.04)


class Tails(unittest.TestCase):
    def test_recovers_power_law(self):
        x = np.random.default_rng(1).pareto(2.5, 40000)                                # true xi = 0.4
        t = fit_tail(x)
        self.assertAlmostEqual(t.xi, .4, delta=.08)
        self.assertAlmostEqual(t.quantile(1e-3) / (1e-3 ** -.4 - 1), 1, delta=.12)

    def test_quantiles(self):
        f = quantile_forecast({.05: 60, .5: 100, .95: 180})
        for x, p in ((60, .95), (100, .5), (180, .05)):
            self.assertAlmostEqual(f(x), p, 6)
        self.assertTrue(.05 > f(200) > f(400) > 0); self.assertTrue(.95 < f(50) < f(30) < 1)


class Ledger(unittest.TestCase):
    def test_roundtrip(self):
        f = Path(tempfile.mkdtemp()) / "l.jsonl"
        ledger.record("q", .8, crowd=.6, log=f); ledger.resolve("q", 1, "s", log=f)
        s = ledger.score(f)
        self.assertAlmostEqual(s["edge"], math.log(.8 / .6))
        with self.assertRaises(ValueError):
            ledger.resolve("other", 1, "s", log=f)

    def test_edge_test_is_calibrated(self):
        n, rng = ledger.questions_needed(.1, .3), np.random.default_rng(0)
        y = rng.random((3000, n)) < .4
        d = np.where(y, np.log(.4 / .3), np.log(.6 / .7))
        self.assertAlmostEqual((d.mean(1) / (d.std(1) / n ** .5) > 1.645).mean(), .8, delta=.08)


if __name__ == "__main__":
    unittest.main()
