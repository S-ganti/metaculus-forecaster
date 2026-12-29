"""Forecast dashboard. Runs on this computer only.

    python dashboard.py                 open the dashboard
    python dashboard.py verify <file>   recompute a saved report from its own data
"""
from __future__ import annotations

import hashlib, json, platform, re, socket, subprocess, sys, threading, webbrowser
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import scipy

import feeds, networks
from engine import ledger, pipeline, scarcity

ROOT = Path(__file__).resolve().parent
RUNS, WEB, PORT = ROOT / "runs", ROOT / "web", 8787
TYPES = {".html": "text/html", ".js": "text/javascript", ".css": "text/css"}
digest = lambda o: hashlib.sha256(json.dumps(o, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def engine_id():
    """Hash of the code that computes, so a report says exactly what produced it."""
    code = b"".join((ROOT / "engine" / f).read_bytes().replace(b"\r\n", b"\n") for f in ("core.py", "pool.py", "series.py", "scarcity.py", "network.py", "tails.py", "linked.py", "pipeline.py"))
    try:
        rev = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=5).stdout.strip()
    except Exception:
        rev = ""
    return dict(code_sha256=hashlib.sha256(code).hexdigest(), git=rev, python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__)


# ---- API ------------------------------------------------------------------------------
def api_questions(q):
    term, src = q.get("q", "").strip(), q.get("source", "all")
    rec, out = [], []
    snap, r = feeds.snapshot(); rec.append(r)
    words = term.lower().split()
    known = {(x["source"], x["id"]): x for x in snap}
    jobs = {}
    with ThreadPoolExecutor(2) as ex:
        if src in ("all", "metaculus"):
            jobs["metaculus"] = ex.submit(feeds.metaculus, term)
        if src in ("all", "manifold"):
            jobs["manifold"] = ex.submit(feeds.manifold, term)
    for j in jobs.values():
        L, r = j.result(); rec.append(r)
        for x in L:
            k = known.pop((x["source"], x["id"]), None)
            if k and x["crowd"] is None:
                x.update(crowd=k["crowd"], crowd_asof=k["crowd_asof"])
            out.append(x)
    out += [x for x in known.values() if (src in ("all", x["source"]) or src == "data" and x.get("symbol")) and all(w in x["title"].lower() for w in words)]
    today = str(date.today())
    out = [x for x in out if x["close"] > today]
    # title matches first, then questions that arrive with a crowd number or data
    out.sort(key=lambda x: (not all(w in x["title"].lower() for w in words), x["crowd"] is None and not x.get("symbol")))
    return dict(questions=out[:400], receipts=rec)


def api_open(b):
    q, rec = b["question"], []
    g = feeds.suggest(q)
    hist, series = [], None
    with ThreadPoolExecutor(3) as ex:
        N = ex.submit(feeds.news, g["query"]) if g["query"] else None
        M = ex.submit(feeds.manifold_detail, q["id"]) if q["source"] == "manifold" else None
        D = ex.submit(feeds.data, g["symbol"]) if g["symbol"] else None
        if M:
            desc, p, hist, r = M.result(); rec += r
            q["criteria"] = desc or q["criteria"]
            q["crowd"] = p if p is not None else q["crowd"]
        if D:
            series, r = D.result(); rec += r
        news, r = N.result() if N else ([], None)
        if r:
            rec.append(r)
    if series and series["values"]:
        last = series["values"][-1]
        if g["relative"]:                                # "higher than on day X": the level is that day's value
            i = max(0, np.searchsorted(series["dates"], q["crowd_asof"], side="right") - 1)
            g["level"] = series["values"][i]
        if g["how"] == "level" and not last / 20 < g["level"] < last * 20:
            g["symbol"], series = None, None             # the number in the title is not this quantity
    return dict(template=networks.pick(q["title"]), templates=networks.names(), share=share(), question=q, guess=g, news=news, history=hist, series=_thin(series), receipts=rec)


def _thin(s, n=700):
    """Last five years, few enough points to draw."""
    if not s or not s["values"]:
        return None
    cut = str(date.today().year - 5) + s["dates"][-1][4:]
    k = [i for i, d in enumerate(s["dates"]) if d >= cut] or range(len(s["dates"]))
    k = sorted({*list(k)[::max(1, len(k) // n)], len(s["dates"]) - 1})
    return dict(symbol=s["symbol"], name=s["name"], n=len(s["dates"]), first=s["dates"][0], dates=[s["dates"][i] for i in k], values=[s["values"][i] for i in k])


def api_series(b):
    s, rec = feeds.data(b["symbol"])
    if s["values"] and b.get("how") == "yoy":
        d, x = pipeline.series.measure(s["dates"], s["values"], "yoy")
        s = {**s, "dates": [date.fromordinal(int(i)).isoformat() for i in d], "values": x.round(4).tolist()}
    return dict(series=_thin(s), receipts=rec)


def api_news(b):
    n, r = feeds.news(b["query"][:200], int(b.get("days", 30)))
    return dict(news=n, receipts=[r])


def _measure(nodes):
    """Fetch each domain's data. -> ({id: monthly dates and values}, receipts)"""
    want, rec = {n["symbol"].strip() for n in nodes if n.get("symbol", "").strip()}, []
    def one(s):
        try:
            return s, *feeds.data(s)
        except ValueError as e:
            return s, None, [dict(name=s[:60], url="", at=datetime.now().astimezone().isoformat(timespec="seconds"), ok=False, error=str(e))]
    with ThreadPoolExecutor(5) as ex:
        got = {s: (d, r) for s, d, r in ex.map(one, sorted(want))}
    out = {}
    for d, r in got.values():
        rec += r
    for n in nodes:
        d = got.get(n.get("symbol", "").strip(), (None,))[0]
        if d and d["values"]:
            m = {x[:7]: (x, v) for x, v in zip(d["dates"], d["values"])}          # the last value in each month
            out[n["id"]] = dict(source=d["name"], dates=[x for x, _ in m.values()], values=[v for _, v in m.values()])
    return out, rec


def api_measure(b):
    """Where each domain stands today, on the 0-1 scale."""
    got, rec = _measure(b["nodes"][:14])
    out = {}
    for n in b["nodes"][:14]:
        if n["id"] in got:
            m = scarcity.measured({**n, **got[n["id"]]})
            out[n["id"]] = dict(source=got[n["id"]]["source"], date=got[n["id"]]["dates"][-1], value=got[n["id"]]["values"][-1], x=float(m[1][-1]) if m else None)
    return dict(states=out, receipts=rec)


def share():
    """How much of the network's shift to use by default, and why: half the best share found by replaying the past."""
    rd = lambda f: json.loads((ROOT / "data" / f).read_text("utf-8"))["groups"]
    n, e = rd("scarcity_check.json"), rd("event_check.json")
    use = lambda g: round(float(np.clip(g["share"] / 2, 0, 1)), 2)
    say = lambda g, d, r, what: f"In a replay of {g['n']:,} past {what}, the network's whole shift changed the error by {d:+.3f} (90% range {r[0]:+.3f} to {r[1]:+.3f}; below zero is better). Half the best share is used: {use(g):.0%}."
    num = lambda g, what: dict(use=use(g), text=say(g, g["full"]["change"], g["full"]["range"], what))
    ev = lambda g, what: dict(use=use(g), text=say(g, *g["network"], what))
    a = ev(e["all"], "US economic and market events")
    a["text"] = "Nothing like this question could be replayed, so the scarcity step is untested here. " + a["text"]
    return dict(price=num(n["price"], "price questions"), economy=num(n["economy"], "questions on economic statistics"),
                activity=ev(e["activity"], "US events such as recessions, job losses and falls in output"), prices=ev(e["prices"], "US market and price shocks"), all=a)


def api_network(b):
    s, t = b.get("series"), b.get("title", "")
    key = networks.pick(t) if b["template"] == "auto" else b["template"]
    if key not in networks.RAW:
        raise ValueError("unknown network")
    return {**networks.build(key, s and (s["symbol"], s["how"], s["direction"]), t), "kind": networks.kind(t)}


def api_run(b):
    i = b["inputs"]
    if not i.get("not_happened"):
        raise ValueError("First check that this has not already happened, then tick the box.")
    q = i["question"]
    if not q.get("title", "").strip() or not re.fullmatch(r"\d{4}-\d\d-\d\d", q.get("close") or ""):
        raise ValueError("The question needs a title and a closing date.")
    i["asof"], i["v"] = str(date.today()), 3
    if q["close"] <= i["asof"]:
        raise ValueError("The closing date has passed.")
    rec, o = list(b.get("receipts", [])), i.get("outside") or {}
    if o.get("kind") == "series":
        s, r = feeds.data(o["symbol"])
        if not s["values"]:
            raise ValueError(f"Could not get data for {o['symbol']}: {r[0].get('error', 'nothing came back')}")
        rec = [x for x in rec if x["url"] not in {y["url"] for y in r}] + r
        o.update(name=s["name"], dates=s["dates"], values=s["values"])
        o["data_sha256"] = digest([s["dates"], s["values"]])
    if o.get("kind") == "rate":
        o["asof"] = i["asof"]
    net = i.get("scarcity")
    if net:
        got, r = _measure(net["nodes"])
        for n in net["nodes"]:
            for k in ("dates", "values", "source"):
                n.pop(k, None)
            n.update(got.get(n["id"], {}))
            if n.get("state") == "data" and n["id"] not in got:
                raise ValueError(f"Could not get data for {n['name']} ({n.get('symbol') or 'no symbol given'}). Pick its state by hand, or choose Don't know.")
        rec = [x for x in rec if x["url"] not in {y["url"] for y in r}] + r
        why = share()[("economy" if o["symbol"].upper().startswith("FRED:") else "price") if o.get("kind") == "series" else networks.kind(q["title"])]
        net["evidence"] = why["text"]
        if net.get("keep") is None:
            net["keep"] = why["use"]
        elif net["keep"] != why["use"]:
            net["evidence"] = why["text"].replace("Half the best share is used:", "Half the best share would be") [:-1] + f"; you chose {net['keep']:.0%}."
    res = pipeline.run(i)
    now = datetime.now().astimezone()
    rid = now.strftime("%Y%m%d-%H%M%S-") + (re.sub(r"[^a-z0-9]+", "-", q["title"].lower()).strip("-")[:48].strip("-") or "question")
    run = dict(id=rid, made=now.isoformat(timespec="seconds"), inputs=i, result=res, receipts=rec, engine=engine_id(),
               inputs_sha256=digest(i), history=b.get("history", []))
    run = json.loads(json.dumps(run, allow_nan=False, default=float))
    RUNS.mkdir(exist_ok=True)
    (RUNS / f"{rid}.json").write_text(json.dumps(run, ensure_ascii=False), "utf-8")
    return _public(run)


def _public(run):
    """The run without 20 years of prices; the chart gets a thinned copy."""
    r = json.loads(json.dumps(run))
    o = r["inputs"].get("outside") or {}
    if o.get("dates"):
        d, x = pipeline.series.measure(o["dates"], o["values"], o.get("how", "level"))
        n = max(120, r["result"]["outside"]["series"]["steps"] * 5)
        d, x = d[-n:], x[-n:]
        k = sorted({*range(0, len(d), max(1, len(d) // 500)), len(d) - 1})
        o["points"], o["chart"] = len(o["dates"]), dict(dates=[date.fromordinal(int(d[j])).isoformat() for j in k], values=[float(x[j]) for j in k])
        del o["dates"], o["values"]
    for n in (r["inputs"].get("scarcity") or {}).get("nodes", []):
        n.pop("dates", None), n.pop("values", None)
    return r


def _load(rid):
    if not re.fullmatch(r"[0-9a-z-]{10,90}", rid):
        raise ValueError("unknown report")
    f = RUNS / f"{rid}.json"
    if not f.exists():
        raise ValueError("unknown report")
    return json.loads(f.read_text("utf-8"))


def verify(run):
    """Recompute from the saved inputs and compare every number in the result."""
    new = json.loads(json.dumps(pipeline.run(run["inputs"]), default=float))
    worst = [0.]
    def same(a, b):
        if isinstance(a, dict) and isinstance(b, dict):
            return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
        if isinstance(a, list) and isinstance(b, list):
            return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
        if isinstance(a, float) or isinstance(b, float):
            worst[0] = max(worst[0], abs(a - b)); return abs(a - b) <= 1e-9 * max(1, abs(a))
        return a == b
    o, e = run["inputs"].get("outside") or {}, engine_id()
    checks = [dict(name="Inputs unchanged since the report was made", ok=digest(run["inputs"]) == run["inputs_sha256"]),
              dict(name="Every number recomputes to the same value", ok=same(run["result"], new), detail=f"forecast then {run['result']['p']:.4%}, now {new['p']:.4%}")]
    if o.get("data_sha256"):
        checks.insert(1, dict(name="Data matches its fingerprint", ok=digest([o["dates"], o["values"]]) == o["data_sha256"]))
    checks.append(dict(name="Same engine code", ok=e["code_sha256"] == run["engine"]["code_sha256"], detail="" if e["code_sha256"] == run["engine"]["code_sha256"] else "The code has changed since, so numbers may differ"))
    return dict(checks=checks, ok=all(c["ok"] for c in checks[:-1]))


def api_runs(q):
    out = []
    for f in sorted(RUNS.glob("*.json"), reverse=True)[:200] if RUNS.exists() else []:
        r = json.loads(f.read_text("utf-8"))
        out.append(dict(id=r["id"], made=r["made"], title=r["inputs"]["question"]["title"], p=r["result"]["p"], crowd=r["result"]["crowd"], close=r["inputs"]["question"]["close"], logged=r.get("logged", False)))
    return dict(runs=out)


def api_log(b):
    r = _load(b["id"])
    if r.get("logged"):
        raise ValueError("This report is already in the track record.")
    x, q = r["result"], r["inputs"]["question"]
    ledger.record(q["title"], x["p"], x["crowd"], x["own"], q["close"], "dashboard", r["made"][:10], q.get("url", ""), without=(x.get("scarcity") or {}).get("without"))
    r["logged"] = True
    (RUNS / f"{r['id']}.json").write_text(json.dumps(r, ensure_ascii=False), "utf-8")
    return dict(ok=True)


def api_resolve(b):
    if not b.get("source", "").strip():
        raise ValueError("Give the source that settles it.")
    ledger.resolve(b["question"], {"yes": 1, "no": 0, "annulled": None}[b["outcome"]], b["source"].strip())
    return api_score({})


def api_score(q):
    return {**ledger.score(), "needed": ledger.questions_needed()}


def report_file(rid):
    """One self-contained HTML file: works offline, prints to PDF."""
    r = _public(_load(rid))
    j = json.dumps(r, ensure_ascii=False).replace("<", "\\u003c")
    t = (WEB / "report.html").read_text("utf-8")
    return (t.replace("/*CSS*/", (WEB / "style.css").read_text("utf-8")).replace("/*JS*/", (WEB / "report.js").read_text("utf-8")).replace("/*DATA*/", j)).encode()


GET = {"/api/templates": lambda q: dict(templates=networks.names(), share=share()), "/api/questions": api_questions, "/api/runs": api_runs, "/api/score": api_score, "/api/run": lambda q: _public(_load(q.get("id", "")))}
POST = {"/api/open": api_open, "/api/series": api_series, "/api/news": api_news, "/api/measure": api_measure, "/api/network": api_network, "/api/run": api_run, "/api/log": api_log,
        "/api/resolve": api_resolve, "/api/verify": lambda b: verify(_load(b["id"]))}


class Handler(BaseHTTPRequestHandler):
    server_version, sys_version = "forecast", ""

    def log_message(self, *a):
        pass

    def send(self, code, body, kind="application/json", extra=()):
        self.send_response(code)
        for k, v in (("Content-Type", kind + "; charset=utf-8"), ("Content-Length", len(body)), ("Cache-Control", "no-store"), ("X-Content-Type-Options", "nosniff"),
                     ("Content-Security-Policy", "default-src 'self' 'unsafe-inline'; img-src data:; frame-ancestors 'none'"), *extra):
            self.send_header(k, str(v))
        self.end_headers()
        self.wfile.write(body)

    def call(self, f, arg):
        try:
            self.send(200, json.dumps(f(arg), ensure_ascii=False, default=float).encode())
        except (ValueError, KeyError, TypeError) as e:
            self.send(400, json.dumps(dict(error=str(e) if isinstance(e, ValueError) else f"incomplete request ({type(e).__name__}: {e})")).encode())
        except Exception as e:
            self.send(500, json.dumps(dict(error=f"{type(e).__name__}: {e}")).encode())

    def local(self):
        """Only this computer, and only our own page: blocks other websites from driving it."""
        port = self.server.server_address[1]
        hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        o = self.headers.get("Origin")
        if self.headers.get("Host") in hosts and (o is None or o in {"http://" + h for h in hosts}):
            return True
        self.send(403, b'{"error":"forbidden"}')
        return False

    def do_GET(self):
        if not self.local():
            return
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        if u.path in GET:
            return self.call(GET[u.path], q)
        if u.path.startswith("/report/"):
            try:
                rid = u.path[8:].removesuffix(".html")
                return self.send(200, report_file(rid), "text/html", [("Content-Disposition", f'attachment; filename="{rid}.html"')] if "download" in q else ())
            except ValueError:
                return self.send(404, b"not found", "text/plain")
        f = WEB / {"/": "index.html"}.get(u.path, u.path.lstrip("/"))
        if f.parent == WEB and f.is_file() and f.suffix in TYPES:
            return self.send(200, f.read_bytes(), TYPES[f.suffix])
        self.send(404, b"not found", "text/plain")

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(n) if 0 < n <= 5_000_000 else b""       # read before refusing, or Windows drops the reply
        if not self.local():
            return
        if self.headers.get("Content-Type", "").split(";")[0] != "application/json" or n > 5_000_000 or self.path not in POST:
            return self.send(400, b'{"error":"bad request"}')
        try:
            b = json.loads(body)
        except ValueError:
            return self.send(400, b'{"error":"bad request"}')
        self.call(POST[self.path], b)


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if sys.argv[1:2] == ["verify"]:
        v = verify(json.loads(Path(sys.argv[2]).read_text("utf-8")))
        for c in v["checks"]:
            print(("PASS  " if c["ok"] else "FAIL  ") + c["name"] + (f"  ({c['detail']})" if c.get("detail") else ""))
        sys.exit(0 if v["ok"] else 1)
    url = f"http://127.0.0.1:{PORT}/"
    with socket.socket() as c:                            # Windows would let two servers share the port
        c.settimeout(1)
        if c.connect_ex(("127.0.0.1", PORT)) == 0:
            print(f"Port {PORT} is already in use, most likely by this dashboard. Opening {url}")
            return "--no-open" in sys.argv or webbrowser.open(url)
    s = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"Forecast dashboard: {url}\nClose this window to stop it.")
    if "--no-open" not in sys.argv:
        threading.Timer(.8, webbrowser.open, [url]).start()
    s.serve_forever()


if __name__ == "__main__":
    main()
