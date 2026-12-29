# Method

Order matters. Write each number down before moving to the next step.

1. **Pin the question.** Exact wording, source, date. Then check whether it has *already*
   happened. The example map's headline, storage under $150/kWh, was already at $109.
2. **Start outside.** `ReferenceClass(k, n)` for cases, `Rate(events, years)` for "by date".
   Count independent cases: twelve quarters of one war are not twelve cases.
3. **Research, then judge.** For each fact ask how likely you would see it if YES, and if NO.
   Put facts with one cause in one `group`. Search for reasons you are wrong.
4. **Repeat it separately.** Five or more independent passes, take the median. A panel earned a
   weight of 0.66, a single pass 0.47, an unresearched opinion none.
5. **Combine with the crowd.** `python forecast.py pool --crowd .25 --own .40 --research panel`
6. **Link it if it depends on other questions.** In the dashboard, or `forecast.py map`. Read *what to watch* for where to
   spend research time, and *unlikely but big* for what a probability-weighted ranking hides.
   Use "I made it happen" for decisions and "I learned it happened" for news: they differ.
7. **Run Scarcity Equilibrium** for shortages that spread over time, with delays or feedback. It needs a base rate.
8. **If size matters, forecast size.** Below.
9. **Log before it resolves.** `forecast.py log`, then `resolve`, then `score`.

## Black swans

No model lists the event nobody thought of. These limit the damage:

- **Nothing is impossible.** Forecasts stop at 0.26%. Crowds beyond 0.5% or 99.5% were surprised 0 times in 194,
  which cannot support a stronger claim.
- **"Never happened" is a rate**, not a zero.
- **Look past the worst case on record.** `tails.py` fits the extremes separately. If its shape
  `xi` is 0.5 or more, averages and standard deviations mislead; at 1 or more an average does not exist.
- **Being right on yes/no is not being safe.** A 1% event that ruins you outranks a 40% event that
  annoys you. Ask what you lose, not only how likely it is.
- **Rare-event skill cannot be shown by a track record.** Prefer positions that survive being wrong.

## Sources

- Satopää et al. (2014): averaging in log-odds, and when to extremize. arxiv.org/abs/1406.2148
- Mellers et al. (2015) and the AI Impacts review of the Good Judgment Project: reference classes,
  frequent updating and teams. aiimpacts.org/evidence-on-good-forecasting-practices-from-the-good-judgment-project
- Taleb (2020), binary forecasts against real payoffs. arxiv.org/abs/1907.11162 (abstract read)
- Taleb, Bar-Yam, Cirillo (2022), point forecasts under fat tails. arxiv.org/abs/2007.16096 (summary read)
- Beutel, List and von Schweinitz, Bundesbank discussion paper 48/2018: simple logit models beat machine learning at predicting banking
  crises they had not seen, despite fitting the past less well. The reason every setting here is scored on later dates. (Search summary read)
- Tetlock, Lu and Mellers (2022), on superforecasting and black swans, and Taleb's reply, arxiv.org/abs/2301.10985: a yes/no chance says
  little about the size of a rare move. The reason extremes are shown beside the forecast, not mixed into it. (Search summaries read)
- Forecasting Research Institute, conditional trees: linked questions made on purpose were on average nine times more informative than popular platform
  questions. It tested informativeness, not accuracy, so linked forecasts do not change the number here. (Search summary read)
- ForecastBench, Forecasting Research Institute, CC BY-SA 4.0. github.com/forecastingresearch/forecastbench-datasets
- Metaculus Radiant: the map idea. Its documentation refused automated access, so this is an
  independent design, not a copy of its maths.

## Scarcity Equilibrium (`engine/scarcity.py`)

The framework's state equation, dead-band, delays and adaptive set points, with three changes that make it usable:

1. **The scale means something.** 0.5 is normal and 0.35 is the worst 1 in 10. Domains with data are compared with their own previous five years.
2. **The breaking line is solved for, not chosen.** The network runs in ordinary conditions and the line goes where the event
   happens as often as the base rate says. Then it runs from today's conditions. With nothing unusual it returns the base rate.
3. **Links are estimated where both ends have data**, starting from the judged strength.

Loop strength divides each link by the recovery speed of the domain it enters. The framework's section 4.6 leaves that out, which
makes the result depend on the time unit; its own Jacobian in section 4.8 gives the version used here.

**Tested by replay** on 862 US events since 1970 and 1,896 questions about prices and statistics. It helped on recessions, jobs and
output, did nothing measurable for prices and statistics, and hurt on market shocks since 2000. Half of the best replayed share of its shift is used for each kind.
Tables and caveats are in `AUDIT.md`. **Untested** on wars, famines, elections and anything else with no long record.
The ledger stores `without`, the forecast made without the network, so its value can be measured as questions settle.

## Data questions (`engine/series.py`)

For "will X be above L by date D", two forecasts are averaged in log-odds:

1. **History**: what the series did over every past window of the same length. Keeps the long-run trend.
2. **Volatility**: 4,000 paths built from blocks of its own past surprises, scaled to today's volatility, which fades back to normal with a 250-step half-life. No trend.

The volatility decay (0.90), half-life (250) and equal averaging were tested in `series_check.py`.
Every report replays the method on the same series and compares it with a normal curve and a coin flip.
On 24 trial setups across 8 series it scored better than the normal curve in most and about level in the rest.

**Untested:** the share of your view that is kept (0.47 or 0.66) was fitted on forecasters who had seen the
crowd's number. A past-data figure has not. ForecastBench has no researched, crowd-blind forecasts to fit this on.
Measuring disagreement from the corrected crowd instead of the raw one gave the same score within noise
(90% range -0.002 to +0.003), so the formula was left alone. The report says so when it matters.
