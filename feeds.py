"""Everything the dashboard reads from the internet. Each request leaves a receipt (address, time,
size, SHA-256 of what came back, or the error), which goes into the report's proof of work."""
from __future__ import annotations

import csv, hashlib, io, json, re, threading, time, urllib.error, urllib.parse, urllib.request
import xml.etree.ElementTree as ET
from datetime import date, datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

SNAP = Path(__file__).parent / "data" / "cache" / "snapshot.json"
FB = "https://raw.githubusercontent.com/forecastingresearch/forecastbench-datasets/main/datasets/question_sets/"
UA = {"User-Agent": "Mozilla/5.0 (personal forecasting tool)"}
FRED_UA = {"User-Agent": "python-forecast/1.0", "Accept": "*/*"}      # FRED never answers scripts that call themselves a browser
_memo, _lock = {}, threading.Lock()
_fred = threading.Semaphore(2)                          # FRED drops everything when asked for many series at once


def get(url, name, ttl=600, timeout=20):
    if "stlouisfed.org" in url:
        with _fred:
            return _get(url, name, ttl, timeout)
    return _get(url, name, ttl, timeout)


def _get(url, name, ttl, timeout):
    """-> (bytes or None, receipt). Never raises: a failed source is reported, not hidden."""
    with _lock:
        if url in _memo and time.time() - _memo[url][0] < ttl:
            return _memo[url][1:]
    rec = dict(name=name, url=url, at=datetime.now(timezone.utc).isoformat(timespec="seconds"), ok=False)
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=FRED_UA if "stlouisfed.org" in url else UA), timeout=timeout) as r:
            raw = r.read(60_000_000)
    except Exception as e:
        rec["error"] = f"HTTP {e.code}" if isinstance(e, urllib.error.HTTPError) else str(getattr(e, "reason", e)) or type(e).__name__
        return None, rec
    rec.update(ok=True, bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
    with _lock:
        _memo[url] = (time.time(), raw, rec)
    return raw, rec


def _parse(raw, rec, f, empty):
    if raw is None:
        return empty
    try:
        return f(raw)
    except Exception as e:
        rec.update(ok=False, error=f"unexpected reply ({type(e).__name__})")
        return empty


day = lambda s: (s or "")[:10] if re.match(r"\d{4}-\d\d-\d\d", s or "") else ""
esc = urllib.parse.quote


# ---- questions ------------------------------------------------------------------------
def snapshot(refresh=False):
    """The newest ForecastBench question set: real questions with a recent crowd number."""
    if SNAP.exists() and not refresh and time.time() - SNAP.stat().st_mtime < 86400:
        d = json.loads(SNAP.read_text("utf-8"))
        return d["questions"], d["receipt"]
    raw, rec = get(FB + "latest-llm.json", "ForecastBench: newest question set", 3600)
    if raw and len(raw) < 200:                              # the pointer file holds a file name
        raw, rec = get(FB + raw.decode().strip().strip('"'), "ForecastBench: newest question set", 3600, 60)
    def f(raw):
        out = []
        for q in json.loads(raw)["questions"]:
            if q["source"] not in ("metaculus", "polymarket", "manifold", "infer", "kalshi", "fred", "yfinance") or not isinstance(q["id"], str):
                continue
            market = q["source"] not in ("fred", "yfinance")
            try:
                p = float(q["freeze_datetime_value"]) if market else None
            except ValueError:
                continue
            title, crit = q["question"].split("\n")[0], q.get("market_info_resolution_criteria") or ""
            dates = q["resolution_dates"] if isinstance(q["resolution_dates"], list) else []
            tgt = next((d for d in dates if d > str(date.today() + timedelta(days=20))), "")
            if not market:
                title = title.replace("{resolution_date}", tgt).replace("{forecast_due_date}", day(q["freeze_datetime"]))
            out.append(dict(id=q["id"], source=q["source"], title=title, url=q["url"], close=day(q["market_info_close_datetime"]) if market else tgt,
                            criteria=(crit if crit != "N/A" else "") or q["background"][:3000], crowd=p, crowd_asof=day(q["freeze_datetime"]),
                            symbol=None if market else q["id"].replace("_", "/") if q["source"] == "yfinance" else "FRED:" + q["id"]))
        return out
    out = _parse(raw, rec, f, [])
    if out:
        SNAP.parent.mkdir(parents=True, exist_ok=True)
        SNAP.write_text(json.dumps(dict(questions=out, receipt=rec)), "utf-8")
    elif SNAP.exists():
        return json.loads(SNAP.read_text("utf-8"))["questions"], rec
    return out, rec


def metaculus(term="", n=30):
    u = f"https://www.metaculus.com/api/posts/?limit={n}&statuses=open&forecast_type=binary" + (f"&search={esc(term)}" if term else "&order_by=-hotness")
    raw, rec = get(u, "Metaculus: open questions")
    def f(raw):
        out = []
        for x in json.loads(raw)["results"]:
            q = x.get("question") or {}
            if q.get("type") != "binary":
                continue
            agg = ((q.get("aggregations") or {}).get("recency_weighted") or {}).get("latest") or {}
            c = (agg.get("centers") or [None])[0]
            out.append(dict(id=str(x["id"]), source="metaculus", title=x["title"], url=f"https://www.metaculus.com/questions/{x['id']}/", close=day(q.get("scheduled_close_time")),
                            criteria="\n\n".join(t for t in (q.get("resolution_criteria"), q.get("fine_print")) if t), crowd=c, crowd_asof=str(date.today()) if c else "",
                            forecasters=x.get("nr_forecasters")))
        return out
    return _parse(raw, rec, f, []), rec


def manifold(term="", n=30):
    u = f"https://api.manifold.markets/v0/search-markets?term={esc(term)}&limit={n}&filter=open&contractType=BINARY&sort={'score' if term else 'most-popular'}"
    raw, rec = get(u, "Manifold: open questions", 300)
    f = lambda raw: [dict(id=x["id"], source="manifold", title=x["question"], url=x["url"], criteria="", crowd=x["probability"], crowd_asof=str(date.today()),
                          close=datetime.fromtimestamp(min(x["closeTime"] / 1000, 4e9), timezone.utc).date().isoformat(), forecasters=x.get("uniqueBettorCount")) for x in json.loads(raw)]
    return _parse(raw, rec, f, []), rec


def manifold_detail(i):
    """-> (description, current probability, [(date, p)], receipts)"""
    raw, a = get(f"https://api.manifold.markets/v0/market/{esc(i)}", "Manifold: this question", 120)
    m = _parse(raw, a, json.loads, {})
    raw, b = get(f"https://api.manifold.markets/v0/bets?contractId={esc(i)}&limit=1000", "Manifold: price history", 300)
    h = {}
    for x in sorted(_parse(raw, b, json.loads, []), key=lambda x: x["createdTime"]):
        if x.get("probAfter") is not None:
            h[datetime.fromtimestamp(x["createdTime"] / 1000, timezone.utc).date().isoformat()] = x["probAfter"]
    return m.get("textDescription", ""), m.get("probability"), sorted(h.items()), [a, b]


# ---- news and data --------------------------------------------------------------------
def news(query, days=30, n=20):
    raw, rec = get(f"https://news.google.com/rss/search?q={esc(f'{query} when:{days}d')}&hl=en-US&gl=US&ceid=US:en", "Google News: " + query, 900)
    def f(raw):
        out, seen = [], set()
        for it in ET.fromstring(raw).iter("item"):
            t, s = it.findtext("title") or "", it.findtext("source") or ""
            t = t[:-len(s) - 3] if s and t.endswith(" - " + s) else t
            if t.lower() in seen:
                continue
            seen.add(t.lower())
            try:
                d = parsedate_to_datetime(it.findtext("pubDate")).date().isoformat()
            except Exception:
                d = ""
            out.append(dict(what=t, source=s, date=d, link=it.findtext("link") or ""))
        return sorted(out[:n], key=lambda x: x["date"], reverse=True)
    return _parse(raw, rec, f, []), rec


def _yahoo(sym):
    raw, rec = get(f"https://query1.finance.yahoo.com/v8/finance/chart/{esc(sym)}?range=20y&interval=1d", f"Yahoo Finance: {sym}", 900)
    def f(raw):
        r = json.loads(raw)["chart"]["result"][0]
        off, z = r["meta"].get("gmtoffset", 0), {}
        for t, c in zip(r["timestamp"], r["indicators"]["quote"][0]["close"]):
            if c is not None:
                z[datetime.fromtimestamp(t + off, timezone.utc).date().isoformat()] = c
        return r["meta"].get("longName") or r["meta"].get("shortName") or sym, z
    return (*_parse(raw, rec, f, (sym, {})), rec)


def data(symbol):
    """'CL=F' (Yahoo), 'FRED:UNRATE', or 'A/B' for the price ratio of two Yahoo symbols."""
    symbol = symbol.strip()
    if not re.fullmatch(r"(FRED:)?[A-Za-z0-9.^=_\-]{1,40}(/[A-Za-z0-9.^=\-]{1,20})?", symbol):
        raise ValueError("that is not a valid data symbol")
    if symbol.upper().startswith("FRED:"):
        s = symbol[5:].upper()
        raw, rec = get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={esc(s)}", f"FRED: {s}", 3600, 40)
        z = _parse(raw, rec, lambda r: {a[0]: float(a[1]) for a in list(csv.reader(io.StringIO(r.decode())))[1:] if len(a) > 1 and a[1] not in ("", ".")}, {})
        name, recs = "FRED " + s, [rec]
    elif "/" in symbol:
        (na, a, ra), (nb, b, rb) = (_yahoo(x) for x in symbol.split("/"))
        z, name, recs = {d: a[d] / b[d] for d in a if b.get(d)}, f"{na} relative to {nb}", [ra, rb]
    else:
        name, z, rec = _yahoo(symbol)
        recs = [rec]
    z = sorted(z.items())
    return dict(symbol=symbol, name=name, dates=[d for d, _ in z], values=[round(v, 6) for _, v in z]), recs


# ---- first guesses, always shown for the user to confirm --------------------------------
SERIES = [(r"brent", "BZ=F"), (r"\boil\b|\bwti\b|crude", "CL=F"), (r"natural gas|henry hub", "NG=F"), (r"\bgold\b", "GC=F"), (r"\bsilver\b", "SI=F"), (r"copper", "HG=F"),
          (r"bitcoin|\bbtc\b", "BTC-USD"), (r"ethereum|\beth\b|\bether\b", "ETH-USD"), (r"\bxrp\b", "XRP-USD"), (r"solana", "SOL-USD"), (r"dogecoin", "DOGE-USD"),
          (r"s&p|s&amp;p|\bspx\b|\bspy\b", "^GSPC"), (r"nasdaq", "^IXIC"), (r"dow jones", "^DJI"), (r"\bvix\b", "^VIX"), (r"nifty", "^NSEI"), (r"sensex", "^BSESN"),
          (r"rupee|usd/inr", "INR=X"), (r"eur/usd|euro.{0,20}dollar", "EURUSD=X"), (r"usd/jpy|\byen\b", "JPY=X"), (r"tesla|tsla", "TSLA"), (r"nvidia|nvda", "NVDA"), (r"apple|aapl", "AAPL"),
          (r"microsoft|msft", "MSFT"), (r"unemployment rate", "FRED:UNRATE"), (r"employment.{0,5}population", "FRED:EMRATIO"), (r"\bcpi\b|inflation|deflation", "FRED:CPIAUCSL"),
          (r"mortgage", "FRED:MORTGAGE30US"), (r"10.year", "FRED:DGS10"), (r"fed(eral)? funds|fed rate|interest rate", "FRED:DFF"), (r"payroll", "FRED:PAYEMS")]
STOP = set("will the a an of in on at to by be is are for and or before after than any more less with from as its it this that have has into over under above below least most between during there their "
           "january february march april may june july august september october november december end year first".split())


def suggest(q):
    text, low = q["title"], q["title"].lower()
    # an outcome on an election, sports or company event is not a price question even if it names one
    linked = re.search(r"fred\.stlouisfed\.org/series/(\w+)", q.get("criteria", ""))
    sym = q.get("symbol") or ("FRED:" + linked[1].upper() if linked else None) or None
    # a price keyword is only a guess: skip volumes, company events and "between A and B" ranges
    if not sym and not re.search(r"production|output|import|export|pipeline|barrels|employment in|ceo|market cap|largest|deliver|\bbetween\b|produced", low):
        sym = next((s for p, s in SERIES if re.search(p, low)), None)
    m = re.search(r"(above|below|over|under|exceed\w*|reach\w*|dips?(?: down)? to|hits?|falls? to|drops? to|at least|at or above|at or below|less than|more than|greater than|higher than|lower than|surpass\w*|cross\w*|(?:close|end)[^.?]{0,30}? at)"
                  r"\s+(?:or (?:above|below)\s+)?(?:a |an )?\$?\s?([\d,]*\.?\d+)\s?(k\b|thousand|million|billion|trillion|%|percent)?", low)
    level = direction = None
    if m and not re.fullmatch(r"(19|20)\d\d", m[2]) and float(m[2].replace(",", "")) > 0:
        level = float(m[2].replace(",", "")) * {"k": 1e3, "thousand": 1e3, "million": 1e6, "billion": 1e9, "trillion": 1e12}.get(m[3] or "", 1)
        direction = "below" if re.match(r"below|under|dip|fall|drop|less|lower|at or below", m[1]) else "above"
    yoy = bool(sym in ("FRED:CPIAUCSL",) or (sym or "").startswith("FRED:CPI"))
    if q["source"] in ("fred", "yfinance"):
        direction, touch = "above", False
    else:
        touch = bool(re.search(r"any (day|time|point)|ever\b", low) or re.search(r"\bdip|\breach|\bhits?\b|at any point|\bbefore\b|\bby\b|\btouch", low) and not re.search(r"\bclose[sd]?\b|\bend\b|\bsettle|\beoy\b|\b(on|by) (new year|christmas)", low))
    words = [w for w in re.findall(r"[A-Za-z][\w'&.-]*|\d{4}", text) if w.lower() not in STOP]
    return dict(symbol=sym if sym and (level is not None or q.get("symbol")) else None, maybe=sym, level=level, direction=direction or "above", touch=touch,
                how="yoy" if yoy else "level", relative=bool(q.get("symbol")), query=" ".join(words[:7]))
