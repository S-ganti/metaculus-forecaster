# Audit of version 1

Every assumption in the October 2026 tool, whether it survived, and what replaced it.
Numbers come from `fit_params.py`, `recession.py` and `tail_check.py`; rerun them to check.

## Verdict

| # | What v1 assumed | Finding | Now |
|---|---|---|---|
| 1 | Fusion weights (community 3-6, inside 1.5) are precisions | Invented numbers. They fixed the share of your own view at about 27% whatever its quality | Weight fitted on resolved questions, by how the view was made |
| 2 | Base rate, news and community are independent signals | The community reads the same news. Adding them counts it twice | Only your *deviation* from the crowd is weighted |
| 3 | Calibration slope 0.9 is a safe default | Worse than leaving the crowd alone on 1,483 later questions (log loss 0.3653 against 0.3623). Close to right for Metaculus alone, wrong for Manifold and Polymarket | Fitted per platform, at half strength |
| 4 | Refit the slope after 30 questions | Far too few. Detecting a real 5-point edge takes about 2,200 | Track record reports its own error bar |
| 5 | 90% CI on the forecast | It was 1 / sqrt(sum of invented weights). It described nothing | Range from resampling fitted weights and your own uncertainty, labelled as such |
| 6 | Monte Carlo interval is "honest uncertainty" | It measured simulation noise only: run more simulations and it shrinks to nothing | Parameters are drawn from their own uncertainty. Tested not to shrink with more runs |
| 7 | The Scarcity ODE gives a probability | Its settings were adjusted until the answer looked reasonable (98%, then 0.1%, then about right). Its state scale cannot be measured | Kept the ideas, replaced the equation: `cascade.py` uses rates and hazard ratios you can count |
| 7b | (23 Dec 2026) Dropping the equation was the right fix | No. The scale was the fault, not the idea | Back as `scarcity.py`, scaled to the base rate. Then audited again: see below |
| 8 | A 30% oil or credit shock drives recession risk | Oil shocks alone: 0 recessions in 122 months. Inverted yield curve: x3.5 (90% range 1.5 to 8.2) | Counted from FRED data since 1953 |
| 9 | Likelihood ratio x reliability | Not a valid discount. Reliability is a chance of being noise, so it belongs inside the ratio | Mixture formula. You state both likelihoods |
| 10 | Cap evidence at +/-3 log-odds | Arbitrary, and hides the real problem: repeated coverage of one fact | Facts with one cause share a group and are discounted for correlation |
| 11 | Reddit and headline stance adds signal | Never tested; keyword counts | Removed from the number |
| 12 | Hazards are known | "Never happened in 15 years" was treated by feel | Rate uncertainty is averaged over. Zero in 15 years gives 9% over the next three |
| 13 | Questions stand alone | Related forecasts could contradict each other | `network.py`: linked maps, coherent by construction |
| 14 | Yes/no is enough | Says nothing about how bad | `tails.py`: chance of a level, and average size beyond it |

## Tests on data the model had not seen

**Combining with the crowd.** ForecastBench, closed questions only, forecasts scored after the
fitting period. Log loss, lower is better.

| | Questions | Crowd alone | v1 | v2 | v2 minus crowd, 90% range |
|---|---|---|---|---|---|
| Crowd recalibrated | 1,483 | 0.3623 | 0.3653 | **0.3578** | -0.0078 to -0.0013 |
| Plus a panel of researched forecasts | 392 | 0.3894 | 0.3884 | **0.3858** | -0.0120 to +0.0056 |
| Plus one researched forecast | 392 | 0.3894 | 0.3891 | **0.3886** | -0.0087 to +0.0081 |
| Plus an unresearched forecast | 1,483 | **0.3286** | 0.3350 | 0.3307 | -0.0018 to +0.0058 |

Read this plainly: **v2 beats v1 on every row, but its edge over the crowd is small and mostly
unproven.** The first row looks established, but the half-strength setting was chosen after
seeing those results, so it is flattered. Forecasting from memory made things worse.

**Extremes.** Weekly oil falls over 956 unseen weeks. Expected 1-in-500 breaches: 2.
Fat-tail model: 3. Normal curve: 10. For price *rises* at 1-in-500 the fat-tail model also
undershot (6 against 2), so treat 1-in-500 levels as rough.

**October's forecasts.** One of five has resolved: Democrats won the House. v1 said 90.0%, the
crowd 91.9%. v1 did slightly worse. One question proves nothing. The other four close by 3 January.

## Second audit, 23 December 2026: the engine itself

Same rule as before: replay the past using only what was known then, choose on the earlier dates, score on the later ones.
Log loss; below zero is better.

**Scarcity Equilibrium on events** (`event_check.py`): 8 kinds of US event, twice a year since 1970, 862 questions.

| What was questioned | Finding | Now |
|---|---|---|
| Link strengths | Too strong. The first version made event forecasts worse: +0.043 (90% range -0.001 to +0.089) | Halved |
| Recovery speeds estimated from data | Came out so slow that shortages never faded | Not estimated. Links still are |
| Ordinary conditions drawn as random noise | Missed that real shortages arrive together. Real months: +0.031 instead of +0.044 | Real past months, all domains from the same month |
| Dead-band and levelling off | Removing them made it worse (+0.062 and +0.079, against +0.031) | Kept |
| Feedback loops through the outcome | No measurable effect here | Kept, no evidence either way |
| Hiring and confidence were "not known" in the live economy network | The replay had measured both, so the live network was not the tested one | Measured from FRED: UNRATE and UMCSENT. For questions about statistics this made things slightly worse (-0.003 to +0.009, within noise) |
| With no crowd, a view is pulled towards 50% (x0.88) | Suspected of distorting counted base rates. No measurable effect: -0.002 on events, +0.002 on numbers | Kept |
| Use the whole shift on every event | Good for recessions, jobs and output, bad for market shocks | Half the best replayed share, by kind of question |

After the changes:

| Kind of question | Replayed | Whole shift, 90% range | Since 2000 only | Share used |
|---|---|---|---|---|
| US recession, jobs, output, permits | 435 | -0.040 (-0.070 to -0.009) | -0.014 (-0.050 to +0.021) | 66% |
| US market, oil, credit, inflation shocks | 427 | +0.011 (-0.007 to +0.028) | +0.022 (+0.005 to +0.039) | 3% |
| Both together | 862 | -0.015 (-0.035 to +0.004) | +0.004 (-0.015 to +0.023) | 44%, and for all other events |
| Prices reaching a level | 924 | +0.000 (-0.008 to +0.008) | | 23% |
| Statistics reaching a level | 972 | +0.009 (-0.007 to +0.028) | | 9% |

**These results flatter the model.** The halving and the grouping into two kinds were decided after seeing the replay, on the same
events. There are only about 8 recessions in it, and the statistics are as revised today. The first forward test is the ledger.
The +0.027 and +0.037 reported earlier for prices and statistics were the version before these changes.

**Past data for a number** (`series_check.py`): 21,576 questions on 18 series since 2008.

| Setting | Finding | Now |
|---|---|---|
| Volatility memory 0.94, fading in 40 steps | A textbook choice that was wrong here. Chosen on the earlier half, 0.90 and 250 steps scored -0.003 on the later half too | 0.90 and 250 |
| History and simulation count equally | 0%, 25%, 75% and 100% history all did worse | Kept |
| Runs of 8 | Single days look slightly better (-0.0015), found after the other changes | Kept, to avoid tuning again on the same data |

**Left outside the dashboard by mistake:** linked forecasts and extremes. Both are now in every report that has data for them.

**Could not be tested, so still judgement:** evidence strengths, the 0.7 overlap between facts from one story, link strengths
between forecasts, set-point speed, and everything about wars, famines, elections and resignations.

## Traps found while fitting

- Questions that resolve *early* are 72% YES against a 50% crowd price, because "will X happen
  by" can only finish early by happening. Including them would have corrupted every weight.
  Only questions past their close date are used.
- Platform biases drift. Full-strength recalibration helped in two periods and hurt in the latest.

## Still weak

- Weights were learned from language models writing one probability after a web search, after seeing
  the crowd. That is close to how this tool is used, not identical.
- Questions on one date are related, so true uncertainty is wider than any row-by-row range.
- Map link strengths are judgement. No public dataset exists to fit them.
- Six recessions since 1980 cannot settle a recession model.
- Metaculus rows are only 258 of 2,213.
