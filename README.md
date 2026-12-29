# Metaculus Forecaster

Runs the **Scarcity Equilibrium** framework on a forecasting question: which linked domains are short or in excess today,
how that spreads, and what it does to the chance. The result is then combined with the crowd.

Reports also show which other forecasts it hangs on, and how large the extremes can get. The crowd weights are
fitted on 2,213 resolved questions, not chosen by hand.

## Dashboard

Run `python dashboard.py`, or double-click `start-dashboard.cmd`. If Windows asks which app to use for `.cmd`
files, make a shortcut to `python.exe` with the path of `dashboard.py` as its argument. It opens at http://127.0.0.1:8787 and
is reachable from this computer only.

1. **Pick a question** from Metaculus, Manifold, Polymarket, Kalshi, stock and economic data, or write your own.
2. **Check the inputs.** It fills in what it can fetch (rules, crowd, news, price history) and asks for the rest.
3. **Check the scarcity network.** It starts from a template for the topic, with states measured from public data where
   possible. Edit it, or paste one that Claude built for the question.
4. **Link other forecasts** that would change this one, with their live crowd numbers. Optional.
5. **Build the report.** Every step, source, fingerprint and known weakness. Download it as one HTML file or print to PDF.

Each report is saved in `runs/` with its raw data. `python dashboard.py verify runs/<file>.json` recomputes it.
Polymarket and Kalshi come from ForecastBench's fortnightly list, so their crowd numbers can be days old.
Metaculus hides its live crowd number: type it in from the page.

## Command line

```
python forecast.py pool --crowd 0.25 --own 0.40 --research panel   # combine with the crowd
python forecast.py map maps/grid-storage.json                      # linked questions -> interactive HTML
python forecast.py rate --events 0 --years 15 --horizon 3          # "it has never happened"
python forecast.py log "Will X?" 0.31 --crowd 0.25                 # record it before it resolves
python forecast.py resolve "Will X?" yes --source URL
python forecast.py score                                           # you against the crowd
```

Needs Python 3, numpy and scipy. Test with `python -m unittest discover tests`.

| File | What it does |
|---|---|
| `web/model.html` | **How the model works**: every equation, input and assumption, with a worked example. Also in the dashboard menu |
| `AUDIT.md` | What was wrong with v1, and how v2 did on unseen data. **Read first** |
| `METHODOLOGY.md` | The steps, black swans, sources |
| `engine/core.py` | Reference classes, uncertain rates, evidence |
| `engine/pool.py` | Your view plus the crowd, with fitted weights |
| `engine/network.py`, `render.py` | Forecast maps and the interactive page |
| `engine/linked.py` | Linked forecasts and extremes for a report |
| `engine/cascade.py` | Older hazard-rate tool, used only by `recession.py`. Scarcity Equilibrium replaced it |
| `engine/series.py` | Will a published number pass a level by a date? Tests itself on the past |
| `engine/scarcity.py` | **Scarcity Equilibrium**: the framework's equations, scaled to the base rate |
| `networks.py` | Starter networks: domains, links, data symbols. First drafts, not findings |
| `scarcity_check.py` | Replays the network on past prices and statistics (about a minute). Writes `data/scarcity_check.json` |
| `event_check.py` | Replays the network on US recessions, crashes and shocks since 1970. Writes `data/event_check.json` |
| `series_check.py` | Tests the settings of the past-data method. Writes `data/series_check.json` |
| `engine/pipeline.py` | All the steps for one question, in order |
| `dashboard.py`, `feeds.py`, `web/` | The dashboard: local server, data fetching, page |
| `engine/tails.py` | Extremes |
| `engine/ledger.py` | Track record, in `data/ledger.jsonl` |
| `fit_params.py` | Refits the weights. `--fetch` reads about 240 MB the first time |
| `recession.py`, `tail_check.py` | Worked examples with their own forward tests |
| `v1/` | The October 2026 tool, kept so its forecasts and article can be reproduced |

## Make your own map

Copy `maps/grid-storage.json`. Each node needs a title and a forecast `p`. Each arrow needs a
strength: `weak` (odds x1.5), `moderate` (x3), `strong` (x8), `decisive` (x25), with a `-` in front
when it works against, or a number. Up to 18 nodes, no cycles.

`data/params.json` is derived from ForecastBench (Forecasting Research Institute), CC BY-SA 4.0.
