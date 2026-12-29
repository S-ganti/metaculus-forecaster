"""Series model, pipeline and local server. No network."""
import copy, http.client, json, sys, tempfile, threading, unittest
from datetime import date, timedelta
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dashboard, feeds, networks
from engine import linked, pipeline, scarcity, series

ASOF = "2026-12-22"


def walk(n=2500, sd=.01, seed=3):
    d0 = date(2026, 12, 22)
    x = 100 * np.exp(np.r_[0, np.cumsum(np.random.default_rng(seed).normal(0, sd, n - 1))])
    return [(d0 - timedelta(days=n - 1 - i)).isoformat() for i in range(n)], x.tolist()


def inputs(**k):
    return dict(question=dict(title="Will X?", close="2027-03-31"), asof=ASOF, crowd=.3, platform="metaculus", evidence=[], passes=[], outside=None, **k)


class Series(unittest.TestCase):
    def test_level_today_is_a_coin_flip_and_touch_is_likelier(self):
        d, x = walk()
        f = lambda m, t=False: series.forecast(d, x, "2027-01-31", x[-1] * m, touch=t)
        self.assertAlmostEqual(f(1.0)["p"], .5, delta=.08)
        self.assertGreater(f(1.05, True)["p"], f(1.05)["p"])
        self.assertGreater(f(1.03)["p"], f(1.10)["p"])

    def test_matches_theory_on_a_plain_random_walk(self):
        from scipy.stats import norm
        d, x = walk(6000)
        f = series.forecast(d, x, "2027-01-31", x[-1] * 1.05)
        self.assertAlmostEqual(f["p"], norm.sf(np.log(1.05) / (.01 * 40 ** .5)), delta=.05)

    def test_above_and_below_add_to_one(self):
        d, x = walk()
        a, b = (series.forecast(d, x, "2027-01-31", x[-1] * 1.02, w)["p"] for w in ("above", "below"))
        self.assertAlmostEqual(a + b, 1, delta=.01)

    def test_backtest_uses_only_the_past(self):
        y = np.log(walk(1500)[1])
        real, seen = series._probs, []
        series._probs = lambda past, *a, **k: (seen.append(len(past)), real(past, *a, **k))[1]
        try:
            b = series.backtest(y, 20, .02, True, False)
        finally:
            series._probs = real
        self.assertEqual(b["n"], len(seen))
        self.assertLessEqual(max(seen), len(y) - 20)

    def test_refuses_short_or_past(self):
        d, x = walk(50)
        self.assertRaises(ValueError, series.forecast, d, x, "2027-01-31", 100)
        d, x = walk()
        self.assertRaises(ValueError, series.forecast, d, x, "2026-12-01", 100)


class Pipeline(unittest.TestCase):
    def test_crowd_only(self):
        r = pipeline.run(inputs())
        self.assertIsNone(r["own"])
        self.assertAlmostEqual(r["p"], r["path"][1]["p"], places=6)

    def test_unresearched_guess_gets_no_weight(self):
        i = inputs(); i["passes"] = [.9]
        self.assertAlmostEqual(pipeline.run(i)["p"], pipeline.run(inputs())["p"], places=6)

    def test_five_estimates_make_a_panel(self):
        i = inputs(); i.update(passes=[.5, .55, .6, .45, .5], passes_researched=True)
        a = pipeline.run(i); i["passes"] = i["passes"][:4]; b = pipeline.run(i)
        self.assertEqual((a["mode"], b["mode"]), ("panel", "search"))
        self.assertGreater(a["weight"], b["weight"])

    def test_same_story_counts_once(self):
        e = lambda g: [dict(what=f"f{n}", strength=2, reliability=.8, group=g and "s") for n in range(4)]
        i, j = inputs(), inputs(); i["evidence"], j["evidence"] = e(True), e(False)
        self.assertLess(pipeline.run(i)["own"], pipeline.run(j)["own"])

    def test_rate_needs_no_crowd(self):
        i = inputs(); i.update(crowd=None, outside=dict(kind="rate", events=0, years=15, asof=ASOF))
        r = pipeline.run(i)
        self.assertTrue(0 < r["p"] < .05)
        self.assertIn("No crowd number", r["limits"][0])

    def test_nothing_to_go_on(self):
        i = inputs(); i["crowd"] = None
        self.assertRaises(ValueError, pipeline.run, i)


class Scarcity(unittest.TestCase):
    def go(self, base=.1, key="food", series=None, shocks=(), close="2027-12-22", **state):
        s = networks.build(key, series)
        for n in s["nodes"]:
            n["state"] = state.get(n["id"], "")
        s["shocks"] = list(shocks)
        return scarcity.forecast(s, base, base * .6, min(base * 1.3, .97), close, ASOF)

    def test_nothing_unusual_returns_the_base_rate(self):
        for key, base in (("food", .02), ("conflict", .3), ("market", .1), ("vote", .6)):
            r = self.go(base, key)
            self.assertAlmostEqual(r["p"], base, places=6)
            self.assertAlmostEqual(r["half"], base, delta=.003)          # whatever the links are
        w = dict(what="x", node="access", dir=-1, size=2, now=.2, usual=.2, lasting=True)
        self.assertAlmostEqual(self.go(shocks=[w])["p"], .1, delta=.004)  # a shock no likelier than usual is not news

    def test_shortage_spreads_the_right_way(self):
        p = [self.go(access=v)["p"] for v in (-2, -1, 1, 2)]
        self.assertTrue(p[0] > p[1] > .1 > p[2] > p[3])
        far = self.go(safe=-2)                                            # two links away
        self.assertGreater(far["p"], .1)
        self.assertGreater(self.go(shocks=[dict(what="x", node="access", dir=-1, size=2, now=.6, usual=.1, lasting=True)])["p"], .11)

    def test_removing_the_cause_removes_the_effect(self):
        r = self.go(access=-2)
        d = {x["id"]: x["p_if_normal"] for x in r["domains"]}
        self.assertLess(d["access"], .12)
        self.assertAlmostEqual(d["money"], r["p"], delta=.06)

    def test_loop_strength_matches_the_stability_matrix(self):
        s = scarcity.clean(networks.build("conflict"))
        net = scarcity.Net(s, 6, False)
        c, k = net.C.mean(1), net.K.mean(1)
        for l in scarcity.loops(net):
            J = -np.diag(k)
            for a, b in zip(l["path"], l["path"][1:]):
                q = next(i for i, e in enumerate(net.e) if (e["src"], e["dst"]) == (a, b))
                J[net.ix[b], net.ix[a]] = c[q] * scarcity.SHARP
            if l["kind"] == "reinforcing":
                self.assertEqual(l["gain"] > 1, np.linalg.eigvals(J).real.max() > 0)

    def test_link_strength_is_recovered_from_data(self):
        rng, k, T = np.random.default_rng(1), .25, 240
        z = np.zeros((2, T))
        for t in range(T - 1):
            z[0, t + 1] = .8 * z[0, t] + .072 * rng.standard_normal()
            z[1, t + 1] = (1 - k) * z[1, t] + .3 * scarcity.h(z[0, t]) + .03 * rng.standard_normal()
        X = {n: (np.arange(T), z[i] + .5) for i, n in enumerate("ab")}
        A, y, _ = scarcity._design("b", ["a"], X, [0])
        b, V, _ = scarcity._post(A, y, np.array([.16, .05]), np.array([.16, .05]))
        self.assertAlmostEqual(b[0], k, delta=.07); self.assertAlmostEqual(b[1], .3, delta=.05)

    def test_state_uses_only_earlier_data(self):
        d, x = walk(4000)
        k, a = scarcity.normalise(d, x); cut = 3000
        _, b = scarcity.normalise(d[:cut], x[:cut])
        np.testing.assert_allclose(a[:len(b) - 1], b[:-1])

    def test_price_networks_point_the_right_way(self):
        e = {(x["src"], x["dst"]): x["sign"] for x in networks.build("energy", ("CL=F", "level", "above"))["edges"]}
        self.assertEqual((e["ship", "target"], networks.build("energy", ("CL=F", "level", "below"))["yes"]), (-1, "short"))

    def test_pipeline_needs_a_base_rate_and_keeps_the_stated_share(self):
        i = inputs(); i["scarcity"] = networks.build("food")
        for n in i["scarcity"]["nodes"]:
            n["state"] = -2 if n["id"] == "access" else ""
        self.assertRaises(ValueError, pipeline.run, i)
        i["outside"] = dict(kind="cases", k=2, n=20)
        P = []
        for i["scarcity"]["keep"] in (0, .5, 1):
            r = pipeline.run(i); P.append(r["p"])
        self.assertTrue(P[0] < P[1] < P[2])
        self.assertAlmostEqual(P[0], r["scarcity"]["without"], places=9)

    def test_refuses_bad_networks(self):
        for bad in (dict(yes="up"), dict(nodes=[]), dict(edges=[dict(src="access", dst="access", sign=1, strength=1, lag=0)])):
            self.assertRaises(ValueError, scarcity.clean, {**networks.build("food"), **bad})

    def test_topics(self):
        for t, k in (("Will FEWS NET declare famine in Sudan?", "food"), ("Will there be a ceasefire in Ukraine?", "conflict"), ("Will the US enter a recession?", "economy"),
                     ("Will H5N1 cause a pandemic?", "health"), ("Will aliens land?", "general")):
            self.assertEqual(networks.pick(t), k)
        self.assertEqual(networks.side("conflict", "Will there be a ceasefire?"), "excess")
        for k in networks.RAW:
            scarcity.clean(networks.build(k))


class Linked(unittest.TestCase):
    A = dict(id="a", title="A", p=.3, to="target", strength="strong", sign=1)

    def test_links_explain_but_never_change_the_forecast(self):
        i = inputs(); p = pipeline.run(i)["p"]
        i["linked"] = [self.A, dict(id="b", title="B", p=.05, to="a", strength="decisive", sign=-1)]
        r = pipeline.run(i)
        self.assertEqual(r["p"], p)
        a = next(x for x in r["linked"]["rows"] if x["id"] == "a")
        self.assertAlmostEqual(a["p"] * a["if_yes"] + (1 - a["p"]) * a["if_no"], p, places=6)      # law of total probability
        self.assertTrue(a["if_no"] < p < a["if_yes"])

    def test_bad_links_are_refused(self):
        for bad in (dict(p=None), dict(p=1), dict(strength="huge"), dict(to="nowhere"), dict(id="target")):
            self.assertRaises(ValueError, linked.linked, [{**self.A, **bad}], "Q", .2)
        with self.assertRaisesRegex(ValueError, "circle"):
            linked.linked([{**self.A, "to": "b"}, {**self.A, "id": "b", "to": "a"}], "Q", .2)

    def test_extremes_go_past_a_normal_curve(self):
        x = np.exp(np.cumsum(np.random.default_rng(3).standard_t(3, 6000) * .01))
        e = linked.extremes(x, True)
        self.assertTrue(e["down"]["in1000"] < e["down"]["in100"] < 0 < e["up"]["in100"] < e["up"]["in1000"])
        self.assertLess(e["down"]["beyond"], e["down"]["in100"])
        self.assertIsNone(linked.extremes(x[:50], True))

    def test_question_kinds(self):
        for t, k in (("Will the US enter a recession?", "activity"), ("Will the S&P 500 crash?", "prices"), ("Will CPI inflation pass 4%?", "prices"),
                     ("Will US housing starts fall?", "activity"), ("Will the birth rate fall?", "all"), ("Will there be a famine in Sudan?", "all")):
            self.assertEqual(networks.kind(t), k, t)

    def test_old_reports_keep_their_settings(self):
        d, x = walk(3000); i = inputs()
        i["outside"] = dict(kind="series", dates=d, values=list(map(float, x)), level=float(x[-1] * 1.05), direction="above", touch=True, target="2027-01-31", symbol="X")
        old = pipeline.run(i); i["v"] = 3; new = pipeline.run(i)
        self.assertNotIn("extremes", old); self.assertIn("extremes", new)
        self.assertNotEqual(old["outside"]["series"]["volatility"] if "outside" in old else old["p"], new["outside"]["series"]["volatility"] if "outside" in new else new["p"])


class Guess(unittest.TestCase):
    def test_reads_titles(self):
        g = lambda t, s="metaculus": feeds.suggest(dict(title=t, source=s, criteria=""))
        a = g("Will Bitcoin dip to $40,000 by December 31, 2026?")
        self.assertEqual((a["symbol"], a["level"], a["direction"], a["touch"]), ("BTC-USD", 40000, "below", True))
        a = g("Will the S&P 500 close above 7,500 at the end of 2026?")
        self.assertEqual((a["symbol"], a["level"], a["touch"]), ("^GSPC", 7500, False))
        self.assertTrue(g("Will Bitcoin close above $80,000 on any day before April 1, 2027?")["touch"])
        self.assertFalse(g("Will Bitcoin end 2026 above $45,000?")["touch"])
        self.assertIsNone(g("Will Tesla deliver a Cybercab before 2027?")["symbol"])


class ModelPage(unittest.TestCase):
    def test_numbers_match_the_fitted_weights(self):
        """Refitting must not leave the How it works page behind."""
        page = (dashboard.WEB / "model.html").read_text("utf-8")
        k = json.loads(page.split('type="application/json">')[1].split("</script>")[0])
        d = json.loads(pipeline.PARAMS.read_text("utf-8"))
        for n, (a, b) in k["crowd"].items():
            self.assertAlmostEqual(a, d["crowd"][n]["a"], 4); self.assertAlmostEqual(b, d["crowd"][n]["b"], 4)
        for n, w in k["w"].items():
            self.assertAlmostEqual(w, max(d["w"][n]["w"], 0), 4)
        for n, v in dashboard.share().items():
            self.assertIn(f'<span data-share="{n}">{v["use"]:.0%}</span>', page)


class Server(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.old, dashboard.RUNS = dashboard.RUNS, Path(self.tmp.name)
        self.s = ThreadingHTTPServer(("127.0.0.1", 0), dashboard.Handler)
        threading.Thread(target=self.s.serve_forever, daemon=True).start()

    def tearDown(self):
        self.s.shutdown(); self.s.server_close(); dashboard.RUNS = self.old; self.tmp.cleanup()

    def ask(self, method, path, body=None, **h):
        c = http.client.HTTPConnection("127.0.0.1", self.s.server_address[1], timeout=20)
        c.request(method, path, None if body is None else json.dumps(body), {"Content-Type": "application/json", **h})
        r = c.getresponse(); b = r.read(); c.close()
        return r.status, b

    def test_other_sites_and_paths_are_refused(self):
        self.assertEqual(self.ask("GET", "/", Host="evil.example")[0], 403)
        self.assertEqual(self.ask("POST", "/api/run", {}, Origin="http://evil.example")[0], 403)
        for p in ("/../dashboard.py", "/..%2fdashboard.py", "/report/../../x", "/api/run?id=../../x"):
            self.assertIn(self.ask("GET", p)[0], (400, 404))

    def test_run_verify_tamper_and_report(self):
        i = inputs(); i["question"] = dict(title="</script><script>alert(1)</script>", close=str(date.today() + timedelta(days=90)), criteria="")
        i["evidence"] = [dict(what="a fact", strength=2, reliability=.8, group="", link="javascript:alert(1)")]
        self.assertEqual(self.ask("POST", "/api/run", dict(inputs=i, receipts=[]))[0], 400)       # box not ticked
        i["not_happened"] = True
        code, b = self.ask("POST", "/api/run", dict(inputs=i, receipts=[]))
        self.assertEqual(code, 200)
        rid = json.loads(b)["id"]
        self.assertTrue(json.loads(self.ask("POST", "/api/verify", dict(id=rid))[1])["ok"])
        with mock.patch.object(dashboard.ledger, "record") as rec:                               # the real ledger is not touched
            self.assertEqual(self.ask("POST", "/api/log", dict(id=rid))[0], 200)
            self.assertEqual(self.ask("POST", "/api/log", dict(id=rid))[0], 400)                 # once only
        self.assertEqual(rec.call_count, 1)
        page = self.ask("GET", f"/report/{rid}.html")[1].decode()
        self.assertNotIn("<script>alert(1)", page)
        bad = copy.deepcopy(dashboard._load(rid)); bad["inputs"]["crowd"] = .5
        self.assertFalse(dashboard.verify(bad)["ok"])
        bad = copy.deepcopy(dashboard._load(rid)); bad["result"]["p"] += .001
        self.assertFalse(dashboard.verify(bad)["ok"])


if __name__ == "__main__":
    unittest.main()
