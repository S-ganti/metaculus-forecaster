"""Build one-row-per-question crowd data from the cached ForecastBench files."""
import collections, glob, json, os
from pathlib import Path

FB = Path(__file__).resolve().parent.parent / "data" / "cache" / "fb"
MARKETS = ("metaculus", "manifold", "polymarket", "infer")


def crowd_rows(snapshot="2026-12-15"):
    """Resolved binary market questions, FIRST freeze only, with a `closed` flag.

    closed = scheduled close date is before the snapshot. Questions still open but already
    resolved are biased (an event can resolve YES early; it can rarely resolve NO early)."""
    rows = {}
    for f in sorted(FB.glob("q_????-??-??.json")):
        d = f.name[2:12]
        rf = FB / f"r_{d}.json"
        if not rf.exists():
            continue
        res = {r["id"]: r for r in json.loads(rf.read_text("utf-8"))["resolutions"]
               if isinstance(r["id"], str) and r["source"] in MARKETS}
        for q in json.loads(f.read_text("utf-8"))["questions"]:
            r = res.get(q["id"]) if isinstance(q["id"], str) else None
            if q["source"] not in MARKETS or not r or not r["resolved"] or r["resolved_to"] not in (0, 1):
                continue
            rows.setdefault(q["id"], dict(
                id=q["id"], source=q["source"], set=d, freeze=q["freeze_datetime"][:10],
                close=q["market_info_close_datetime"][:10], p=float(q["freeze_datetime_value"]),
                y=int(r["resolved_to"]), q=q["question"],
                closed=q["market_info_close_datetime"][:10] <= snapshot))
    return list(rows.values())


def llm_rows():
    """{(set, id): {variant: [forecasts]}, plus crowd value on the due date} from the processed archive.

    variants: search|plain x crowd|blind - did the model have web search; was it shown the crowd?"""
    import tarfile
    out = {}
    with tarfile.open(FB / "processed.tar.gz") as t:
        for m in t:
            if not m.name.endswith(".json"):
                continue
            raw = t.extractfile(m).read()
            d = json.loads(raw)
            name = (d.get("model") or "").lower()
            if d.get("organization") != "ForecastBench" or not d.get("model_organization") \
                    or d["model_organization"] == "ForecastBench":
                continue
            v = ("search" if "web-search" in name else "plain") + "_" + \
                ("crowd" if "freeze" in name else "blind")
            for f in d["forecasts"]:
                if f["source"] not in MARKETS or not isinstance(f["id"], str) or f.get("imputed"):
                    continue
                k = (d["forecast_due_date"][:10], f["id"])
                o = out.setdefault(k, {"crowd": f["market_value_on_due_date"], "v": {}})
                o["v"].setdefault(v, []).append((d["model"], f["forecast"]))
    return out
