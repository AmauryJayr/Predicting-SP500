# TimesFM-3 on SPY: the whole story

An in-depth record of every TimesFM-3 study in this folder, as of 2026-11-29. The first part gives the answer and the whole story in a few lines. Sections 1 to 7 then give the details of each study: what was asked, how it was done, the tables, what they mean in plain words, and the limits. Every subsection ends with a link to the file it comes from. This page computes nothing new: every number on it comes from the linked files.

**How to read the numbers.**
- **AUC.** Take one day when SPY went up and one day when it went down. AUC is how often the model gives the up day the higher score: 0.5 is a coin flip and 1.0 is perfect.
- **Horizons.** "Tomorrow" is h = 1 and "next 5 days" is h = 5. The test period is 2019-2025 throughout.
- **Range.** The 95% range that luck alone could give.
- **Pre-registered.** The plan was hash-locked before the test was run, and the test was run once.
- **Exploratory.** Decided after the 2019-2025 results were known. Read these results as leads, not proof.

---

**Contents.**
- [The answer first](#the-answer-first)
- [1. How TimesFM-3 works and how it was tested](#1-how-timesfm-3-works-and-how-it-was-tested)
- [2. The main test result](#2-the-main-test-result)
- [3. Year by year: where it fails](#3-year-by-year-where-it-fails)
- [4. Can we correct it afterwards? The drift layer and the VIX](#4-can-we-correct-it-afterwards-the-drift-layer-and-the-vix)
- [5. Is the model itself the problem?](#5-is-the-model-itself-the-problem)
- [6. Why TimesFM cannot find the signal](#6-why-timesfm-cannot-find-the-signal)
- [7. TimesFM's habit: after a rise, expect a fall](#7-timesfms-habit-after-a-rise-expect-a-fall)
- [8. What we did not show](#8-what-we-did-not-show)
- [Map of the files](#map-of-the-files)

---

## The answer first

| Model (test 2019-2025) | Tomorrow | Next 5 days | Details |
|---|---|---|---|
| TimesFM-3 as released (no training on our data) | 0.48 | 0.46 | [TIMESFM_REPORT.md](TIMESFM_REPORT.md), section 1 |
| TimesFM-3 + drift layer (a small correction on top) | 0.52 | 0.48 | [TIMESFM_DRIFT.md](TIMESFM_DRIFT.md) |
| Our simple model (the team's fixed logistic regression, 23 features) | 0.51 | 0.54 | [TIMESFM_REPORT.md](TIMESFM_REPORT.md), section 1 |
| Chronos-2 (the team's other ready-made forecaster) | 0.48 | 0.48 | [TIMESFM_VS_CHRONOS.md](TIMESFM_VS_CHRONOS.md) |
| Timestral-209M (Mistral's ready-made forecaster) | 0.48 | 0.50 | [../timestral/TIMESTRAL_REPORT.md](../timestral/TIMESTRAL_REPORT.md) |

**In plain words.**
- Every ready-made forecaster is at or a little below a coin flip, at both horizons.
- Our simple model is a little above. Even its 0.54 has a range that includes 0.5.
- TimesFM-3 is clearly worse than our simple model only for the next 5 days.

**Tiny example.** Take 100 pairs of (up day, down day) for the next 5 days:
- TimesFM-3 puts the up day first in about 46 of them.
- Our simple model does it in about 54.
- A coin does it in 50.

**The story in short.**
1. TimesFM-3 lost the pre-registered test (sections 1 and 2). It fails most in the years with big falls (section 3).
2. Corrections on top of it do not change that (section 4).
3. We found no defect inside the model. Two other ready-made models also land at a coin flip (section 5).
4. The deeper reason is the data. SPY's own past holds almost no signal. The small signal that exists sits in links between SPY and other assets, and those links are far too weak for TimesFM to pick up (section 6).
5. With nothing real to find, TimesFM falls back on a habit: after a rise it expects a fall. We traced where that habit comes from, and it does not pay off on SPY (section 7).

---

## 1. How TimesFM-3 works and how it was tested

**Short answer.** TimesFM-3 is a pretrained forecaster that we used as released, with no training on our data. We chose its settings on 2013-2018 only, wrote down the test rules, and ran the 2019-2025 test once.

Terms used below: "tomorrow" is h=1, "next 5 days" is h=5, "range" is a 95% interval, and AUC is the chance that a random up day gets a higher score than a random down day (0.5 = coin flip).

### 1.1 What TimesFM-3 is and how it makes a forecast

**What was asked.** What exactly goes into TimesFM-3, and what comes out?

**How it works.** TimesFM-3 (Google, checkpoint `google/timesfm-3.0-pytorch`) has about 331 million parameters. It was pretrained on over 1 trillion time points of other data (public forecasting sets, Wikipedia pageviews, Google Trends, synthetic data). No overall cutoff date is published for that data. We never train or fine-tune it ("zero-shot"). This is the pre-registered setup, called `multi` with 256 days of history. One forecast is made each trading day:

```
past year of prices -> TimesFM -> 9 possible prices for 5 days later -> where today's price sits among them -> chance of "up" -> compare with a threshold -> "up" or "not up"
```

| step | what happens | details |
|---|---|---|
| 1. Input | TimesFM gets the history up to today's close (day *t*), and nothing later. | SPY's log close over the last 256 trading days (about one year), plus the log close of 15 other series over the same days: QQQ, IWM, the 9 sector ETFs, TLT, IEF, GLD and VIX. The 15 are extra context only; TimesFM does not forecast them. |
| 2. Forecast | In one pass it forecasts SPY's close for each of the next 5 trading days. | Each day gets a range instead of one number: 9 quantiles (10%, 20%, ..., 90%). |
| 3. P(up) | From that range it reads the chance that the close will be above today's close. | Forecast day 1 is used for h=1, day 5 for h=5. |
| 4. Calibration | All scores are shifted by one fixed amount, fitted once on 2013-2018. | The shift keeps the order of the scores, so the AUC does not change. |
| 5. Call | TimesFM says "up" when the calibrated P(up) is at or above a threshold. | The threshold is the share of up-labels known before 2019: 0.536 at h=1 and 0.581 at h=5. |
| 6. Next day | The 256-day window moves forward by one day and everything repeats. | Nothing is ever trained on our data. |

Quantile means: "10%: 585" says the model thinks there is a 10% chance that the price is below 585.

**Inside the model.** The setup table above says what goes in and out. These are the parts in between, in plain words (from the report's sections 3 and 4.1).
- **Size and layout.** 330,710,976 parameters, 20 layers, a model width (d_model) of 1280 and 16 attention heads. Attention is the mechanism that lets each part of the input look at the other parts.
- **Patching.** The model does not read one day at a time. It cuts the series into chunks ("patches"): an input patch is 32 consecutive time points, and the output comes out in patches of 64. The longest history it accepts is 15,360 points; we use 256.
- **Several series at once.** It can take up to 32 series ("variates") in one pass. Attention alternates between two kinds: causal attention inside each series (a point sees only earlier points of its own series) and full attention across the series. Our SPY series and its 15 extra series are such variates. In the `multi` setup the 15 extra series are passed as "past-only covariates": their history is shown but they are not forecast.
- **One pass for the whole horizon.** "Contiguous Patch Masking" means the model fills in the whole forecast horizon in a single forward pass, instead of predicting day by day and feeding its own guesses back in.
- **Normalisation (RevIN).** Inside the model the input is first detrended linearly (a straight line through the window is removed; the built-in threshold is 0.5), and then scaled by an iterative RevIN step. RevIN means reversible instance normalisation: each input window is shifted and scaled to a common size before the network sees it, and the forecast is converted back afterwards. We pass raw log prices and do no scaling of our own.
- **Quantile heads.** The output is 9 quantiles (q10 to q90); index 4 is the median. These are what step 2 and 3 of the table use.
- **Inference settings.** We use `TimesFM3Forecaster`, not `TimesFM3Evaluator`, because the evaluator's defaults include `make_positive=True` (forces forecasts to be positive) and symmetric averaging. We set `make_positive=False`, no z-norm (no extra standardisation), `device="cpu"`, `torch.manual_seed(42)` (fixed random seed), 8 torch threads and `per_core_batch_size=16` (16 windows are forecast together). Nothing is fitted or fine-tuned on the series.
- **Window length.** The history is cut to the last 256 sessions. For the longer windows tried in selection, dates before about 2014-02-25 do not have 2048 sessions, so those forecasts use the longest window available (at least 1,761 sessions). The model masks left padding, and outputs were checked to be bit-identical.
- **Pretraining and licence.** The checkpoint was released 2026-08-31 (package `timesfm==3.0.2`). The weights are under a non-commercial licence; research use is allowed.

Source: [TIMESFM_REPORT.md](TIMESFM_REPORT.md), section 3 "Model" and section 4.1 "Forecasts"

**Tiny example (made-up numbers).** SPY closes at 600 today. The model returns, for each future day, 9 prices (shown here as prices; the model works with log prices):

| day ahead | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% |
|---|---|---|---|---|---|---|---|---|---|
| t+1 | 594 | 596 | 598 | 599 | 600.5 | 601.5 | 603 | 604 | 606 |
| t+5 | 585 | 590 | 594 | 597 | 601 | 604 | 607 | 611 | 616 |

- The range gets wider further ahead (594-606 at t+1, 585-616 at t+5), because the further future is less certain.
- Today's 600 lies between the 40% line (597) and the 50% line (601), about 3/4 of the way up. So the model gives about a 47.5% chance that the close is lower, and P(up) is about 52.5%.
- This is not "5 of 9 prices are above 600". A small change in today's price moves P(up) only a little: at 599 it is 55%, at 600 it is 52.5%, at 601 it is 50%.
- 52.5% is below the h=5 threshold of 58.1%, so the call is "not up".

**Tiny example (real day, 2019-05-13, h=5).**

| step | value |
|---|---|
| Input window | 2018-05-07 to 2019-05-13 (256 trading days) |
| Forecast for 5 days later, vs today's close | 10% quantile -1.67%, median +1.79%, 90% quantile +3.97% |
| Where today's close sits | between the 20% line (-0.29%) and the 30% line (+0.59%): about the 23.3% level |
| P(up) | 0.767; 0.765 after calibration |
| Call | 0.765 is above 0.581, so "up" |
| What happened | the close 5 days later was above the next day's open (label 1), so the call was right |

**In plain words.**
- TimesFM looks at the last year of SPY and 15 related markets and draws a fan of possible prices. The share of the fan above today's price is its P(up).
- Our labels are used for one thing only: the fixed shift in step 4.
- The label compares the later close with the **next day's open**, not today's close. P(up) answers a slightly different question: the overnight gap is not modelled.
- The "past 20-day move" used in the year-by-year studies is not an input. It is only a yardstick for describing TimesFM's behaviour.

Status: pre-registered setup (chosen on 2013-2018, see 1.4).

Source: [TIMESFM_REPORT.md](TIMESFM_REPORT.md), "How TimesFM-3 makes a forecast" and section 3

### 1.2 Task and data

**What was asked.** Can TimesFM-3 tell, at the close of day *t*, whether SPY will finish higher? This is the same task as the rest of the project.

| item | definition |
|---|---|
| Decision time | close of trading day *t* |
| Label, h=1 (tomorrow) | 1 if Close[t+1] / Open[t+1] - 1 > 0 |
| Label, h=5 (next 5 days) | 1 if Close[t+5] / Open[t+1] - 1 > 0 |
| Price panel | 16 tickers on SPY's calendar, 2006-01-03 to 2025-12-31 |
| Selection folds | F1 2013-14, F2 2015-16, VAL 2017-18 |
| Test | 2019-01-02 to the last labelled day of 2025: 1,759 days (h=1), 1,755 days (h=5) |
| Purging | a label is used at day *t* only if its end date is on or before *t* |

Share of up labels in the test: 0.546 for h=1 and 0.614 for h=5. "Always say up" would therefore be right 54.6% and 61.4% of the time without knowing anything.

**In plain words.**
- Two questions: "is tomorrow's close above tomorrow's open?" and "is the close 5 days from now above tomorrow's open?"
- The test set is 7 years (2019-2025). Everything used for choosing settings ends in 2018.

**Tiny example.** On a day with h=5, the label is 1 if SPY closes 5 trading days later above the open of the next morning. The overnight gap from today's close to tomorrow's open is not part of the label.

Status: pre-registered (same task as the project).

Source: [TIMESFM_REPORT.md](TIMESFM_REPORT.md), section 2

### 1.3 How we turned forecasts into an up/down score

**What was asked.** TimesFM gives price ranges, not "up or down". How do we get one score per day, and one yes/no call?

**How it was done.**
1. **Forecasts.** One forecast per day with horizon 5, using data up to day *t* only. Step 1 serves h=1 and step 5 serves h=5. Three input variants were tried: `price` (log SPY close only), `ret` (SPY daily returns only) and `multi` (log SPY close plus the 15 other series as context).
2. **Quantiles to P(up).** The raw score is the forecast chance that the log close at *t+h* is above today's log close. It is read from the 9 quantiles by drawing a straight line between them (an interpolated cumulative distribution), then clipped to [0.05, 0.95]. For `ret` at h=5, a normal-curve approximation is used instead.
3. **Calibration.** One fixed shift is added on the log-odds scale, fitted once on all pre-2019 rows (1,510 for h=1, 1,506 for h=5) so that the average predicted P(up) matches the pre-2019 up-rate. The slope is fixed at 1, so the order of the scores cannot change: test AUC equals the raw-score AUC.
4. **Call.** "Up" if the calibrated P(up) is at or above the pre-2019 up-rate (0.536 at h=1, 0.581 at h=5).

**The flow as a picture.** (Pipeline diagram from the report.)

```mermaid
flowchart LR
    A["aligned_prices.pkl<br/>log Close, 16 tickers"] --> B["context window<br/>ends at Close[t]"]
    B --> C["TimesFM-3<br/>horizon 5, 9 quantiles"]
    C --> D["P(up) score<br/>from step-h quantile CDF"]
    D --> E["offset calibration<br/>fit on pre-2019 labels"]
    E --> F["frame [y, proba, thr, pred]<br/>on Dataset(h) test rows"]
    F --> G["metrics, paired block<br/>bootstrap, Holm"]
```

**In plain words.**
- Prices for 16 tickers go in (log close). A window that ends at today's close is cut out, TimesFM forecasts it, and the 9 quantiles become one P(up) score.
- The shift (calibration) is fitted on pre-2019 labels only. The result is a table of true label, probability, threshold and call for each test day.
- The last box is the scoring: metrics, a paired block bootstrap (for the ranges) and the Holm correction for many comparisons.

Source: [TIMESFM_REPORT.md](TIMESFM_REPORT.md), section 4 "Pipeline"

**The amendment (made before any 2019-2025 forecast existed).** The first pre-registration used two-parameter Platt scaling (a shift and a slope). Fitted on the pre-2019 rows, the slope was -0.048 at h=1 (pooled raw AUC 0.4966) and +0.214 at h=5. At h=1 this would have flipped TimesFM's scores in the test, with a sign learned from 2013-2018 labels. The rule was switched to shift-only for both horizons **before any 2019-2025 forecast was produced**. The shortlist and its hash did not change.

**In plain words.**
- The score is "how much of TimesFM's fan lies above today's price".
- The shift fixes the overall level (so the model is not always too bullish or bearish) but cannot change which day ranks above which.
- The amendment closed a loophole: a slope fitted on weak data could have turned a bad model into an upside-down one by chance.

**Tiny example (made-up numbers).** If the raw scores on 2013-2018 averaged 0.50 but 58% of the 5-day labels were up, the shift raises every score a bit. A day that ranked 3rd highest before still ranks 3rd highest.

Status: pre-registered; the amendment was made before the test run and is documented in the pre-registration file.

Source: [TIMESFM_REPORT.md](TIMESFM_REPORT.md), sections 4.1 to 4.3

### 1.4 Choosing the settings on 2013-2018

**What was asked.** Which input variant and history length should the official TimesFM-3 setup use?

**How it was done.** We tried variant x history length (256, 512, 1024, 2048 days) and scored each on the three selection folds with AUC. The full grid would have taken 3.25 CPU-hours, over the 3-hour budget. `multi` at 1024 and 2048 made up 2.57 of those hours and was dropped **before any score was computed**. That left 10 configurations (0.68 CPU-hours).

**CPU timing behind the trimming.** The time per forecast was measured on the CPU (`results/timesfm_timing.csv`). 8 threads were faster than 16 because of hyperthread contention.

| seconds per forecast | history 256 | 512 | 1024 | 2048 |
|---|---|---|---|---|
| `price` | 0.027 | 0.040 | 0.078 | 0.138 |
| `ret` | 0.034 | 0.042 | 0.075 | 0.129 |
| `multi` | 0.362 | 0.691 | 1.836 | 4.298 |

The full 3 variants x 4 histories grid over 1,510 dates would have taken 3.25 CPU-hours, above the 3-hour budget. `multi` at 1024 and 2048 accounted for 2.57 of those hours and was dropped **before any score was computed**. That left 10 configurations and 0.68 CPU-hours.

**In plain words.**
- `price` and `ret` are cheap. `multi` is the slow one because it also reads the 15 extra series, and its cost rises steeply with the history length (0.362 seconds at 256 days, 4.298 at 2048).
- The two most expensive `multi` cells were removed because of the time budget, not because of how they scored: no score existed yet.

**Tiny example.** One `multi` forecast with 256 days of history takes 0.362 seconds on the CPU. The grid needs one such forecast for each of 1,510 dates and each configuration, so the slow cells add up fast.

Source: [TIMESFM_REPORT.md](TIMESFM_REPORT.md), section 5, "Grid trimming"

**Rule.** Per horizon, take the highest mean AUC over F1, F2 and VAL among configurations whose VAL AUC is above 0.5.

| h | variant | history (days) | F1 | F2 | VAL | mean |
|---|---|---|---|---|---|---|
| 1 | **multi** | **256** | 0.478 | 0.496 | 0.505 | **0.493** (selected) |
| 1 | multi | 512 | 0.479 | 0.497 | 0.486 | 0.488 |
| 1 | price | 256 | 0.481 | 0.500 | 0.4997 | 0.494 (VAL < 0.5, not eligible) |
| 1 | price | 512 | 0.469 | 0.479 | 0.495 | 0.481 |
| 1 | price | 1024 | 0.530 | 0.468 | 0.471 | 0.490 |
| 1 | price | 2048 | 0.511 | 0.512 | 0.497 | 0.507 (VAL < 0.5, not eligible) |
| 1 | ret | 256-2048 | 0.43-0.47 | 0.45-0.49 | 0.43-0.51 | 0.452-0.478 |
| 5 | **multi** | **256** | 0.526 | 0.571 | 0.533 | **0.543** (selected) |
| 5 | multi | 512 | 0.473 | 0.577 | 0.476 | 0.509 |
| 5 | price | 256 | 0.544 | 0.551 | 0.526 | 0.540 |
| 5 | price | 512 | 0.500 | 0.537 | 0.479 | 0.505 |
| 5 | price | 1024 | 0.509 | 0.527 | 0.432 | 0.489 |
| 5 | price | 2048 | 0.520 | 0.550 | 0.448 | 0.506 |
| 5 | ret | 256-2048 | 0.41-0.47 | 0.45-0.51 | 0.45-0.49 | 0.449-0.478 |

Selected: `multi` with 256 days of history, for both horizons. The shortlist is locked by a SHA-256 hash (`results/timesfm_shortlist.json`) and the test script checks it.

**In plain words.**
- At h=1 even the winner has a mean AUC (0.493) below 0.5, so no skill was expected there.
- At h=5 the winner reaches 0.543, but that is the best of 10 tries on the same data, so it looks better than it should.
- `ret` (returns only) was the worst variant at both horizons.

**Tiny example.** If you pick the best of 10 coins by their results in 20 flips each, the winner looks lucky. Flip it again on new data and it falls back to 50%.

Status: pre-registered (selection used 2013-2018 only; the grid was trimmed before any score was computed).

Source: [TIMESFM_REPORT.md](TIMESFM_REPORT.md), section 5

### 1.5 The pre-registered test protocol and win rule

**What was asked.** How do we judge the test fairly, with no room to adjust after seeing the numbers?

**How it was done.**
- **Two comparison points.** "Chance": a constant probability equal to the known base rate, always calling "up". "Our simple model" (`fixed LR`): the team's logistic regression on 23 features, trained once on labels known at 2019-01-02.
- **Metrics.** AUC (main), balanced accuracy (BA), and Brier score. BA averages the hit rate on up days and on down days, so "always up" scores exactly 0.5. Brier is the average squared gap between the predicted probability and the outcome (lower is better).
- **Uncertainty.** A paired block bootstrap: we resample stretches of consecutive days 2,000 times, for both models together, to see how much the gap moves by luck (block length max(20, 3h), seed 42).
- **Multiple tests.** The Holm correction over 4 tests per horizon ({chance, our simple model} x {BA, AUC}). The reported p is the one-sided chance that the gap is zero or negative, so it is evidence *for* an improvement.
- **Win rule.** Holm-adjusted p < 0.05 against **both** comparison points on BA or AUC, with a non-negative point estimate on the other metric.
- One run, no changes after seeing the numbers.
- **2026 check (secondary, descriptive).** Fresh 2026 data, same locked setup and same pre-2019 calibration.

**In plain words.**
- To count as a win, TimesFM-3 had to beat both a coin flip and our simple model, with a correction for running several tests.
- The same rule applies to every year and every section that follows; nothing was loosened after the fact.

**Tiny example (made-up numbers).** Four tests per horizon means a raw p of 0.02 can become 0.08 after Holm, which is not a win.

Status: pre-registered.

Source: [TIMESFM_REPORT.md](TIMESFM_REPORT.md), section 6

---

## 2. The main test result

**Short answer.** On 2019-2025, TimesFM-3 as released ranks up days and down days slightly worse than a coin flip at both horizons (AUC 0.482 tomorrow, 0.459 next 5 days). It is clearly worse than our simple model at 5 days; at 1 day the gap could be luck. There is no evidence of a win anywhere.

### 2.1 Headline numbers

**What was asked.** How did TimesFM-3 score on the locked 2019-2025 test?

| h | model | AUC | BA | Brier | accuracy | share of days called "up" | days |
|---|---|---|---|---|---|---|---|
| 1 | **TimesFM-3** | **0.482** | **0.483** | 0.2589 | 0.482 | 0.487 | 1,759 |
| 1 | our simple model | 0.508 | 0.514 | 0.2491 | 0.491 | 0.253 | 1,759 |
| 1 | chance | 0.500 | 0.500 | 0.2480 | 0.546 | 1.000 | 1,759 |
| 5 | **TimesFM-3** | **0.459** | **0.467** | 0.2612 | 0.478 | 0.543 | 1,755 |
| 5 | our simple model | 0.536 | 0.536 | 0.2390 | 0.531 | 0.483 | 1,755 |
| 5 | chance | 0.500 | 0.500 | 0.2380 | 0.614 | 1.000 | 1,755 |

**In plain words.**
- TimesFM-3 is below the coin-flip line at both horizons. Out of 100 random (up day, down day) pairs it puts the up day first in about 48 pairs at h=1 and about 46 at h=5. Our simple model does so in about 51 and 54.
- Do not read the accuracy column alone. SPY went up in 61.4% of the 5-day windows, so "always say up" already scores 0.614. That is why we judge on AUC and BA.
- TimesFM's probabilities are also badly sized. Its Brier score is worse than chance at both horizons: it moves further from 50% than its weak ranking justifies, and confident wrong calls are penalised.

**Tiny example.** At h=5, always saying "up" gives 61.4% accuracy and BA 0.500. TimesFM calls "up" on 54.3% of days and gets 47.8% accuracy: lower, and it also has BA 0.467.

Status: pre-registered test.

Source: [TIMESFM_REPORT.md](TIMESFM_REPORT.md), sections 1.1 and 1.2

### 2.2 Head-to-head against chance and against our simple model

**What was asked.** Is the gap to chance and to our simple model real, or could it be luck?

Each row is TimesFM-3 minus the other model. Negative means TimesFM is worse. Brackets are 95% block-bootstrap intervals.

| h | vs | delta BA [95% range] | delta AUC [95% range] | delta Brier (+ = better) | Holm p (BA / AUC) |
|---|---|---|---|---|---|
| 1 | chance | -0.017 [-0.040, +0.006] | -0.018 [-0.048, +0.009] | -0.011 | 1.00 / 1.00 |
| 1 | our simple model | -0.031 [-0.061, +0.000] | -0.026 [-0.062, +0.011] | -0.010 | 1.00 / 1.00 |
| 5 | chance | -0.033 [-0.070, +0.006] | -0.041 [-0.088, +0.010] | -0.023 | 1.00 / 1.00 |
| 5 | our simple model | **-0.070 [-0.120, -0.023]** | **-0.076 [-0.137, -0.020]** | -0.022 | 1.00 / 1.00 |

**In plain words.**
- If a range contains 0, the gap could be luck. That holds for the first three rows. TimesFM is not better than a coin flip, but the data cannot rule out that it is equal to one.
- The last row is a real loss. At h=5 the whole range against our simple model is below zero. Even the most favourable end (-0.020 AUC) is a loss.
- Holm p is the evidence that TimesFM is *better*. All values are 1.00, so there is no evidence of improvement anywhere. The win rule (p < 0.05 against both) is not met at either horizon.

**Tiny example.** At h=5, "-0.076 [-0.137, -0.020]" says: our best guess is that TimesFM loses 0.076 AUC to our simple model, and plausible values run from 0.137 to 0.020 lost. No plausible value is a gain.

Status: pre-registered.

Source: [TIMESFM_REPORT.md](TIMESFM_REPORT.md), section 1.4

### 2.3 Year by year

**What was asked.** Is the weak result spread over all years, or driven by a few?

AUC by test year (each year has about 250 days):

| h | model | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 |
|---|---|---|---|---|---|---|---|---|
| 1 | TimesFM-3 | 0.467 | 0.466 | 0.480 | 0.516 | 0.505 | **0.421** | 0.512 |
| 1 | our simple model | 0.502 | 0.515 | 0.504 | 0.493 | 0.463 | 0.498 | 0.515 |
| 5 | TimesFM-3 | 0.490 | **0.377** | 0.480 | **0.392** | 0.507 | 0.506 | 0.425 |
| 5 | our simple model | 0.478 | 0.519 | 0.481 | 0.490 | 0.540 | 0.432 | 0.524 |

**In plain words.**
- No year is convincingly good for TimesFM. Its best years only reach about 0.51.
- The worst years are 2020 and 2022 at h=5 (0.377 and 0.392).
- Our simple model has bad years too (0.432 at h=5 in 2024), so no model is stable here. TimesFM's bad years are deeper.
- One year has only about 250 days, so a single cell moves a lot by chance. Read the table for patterns, not for one cell.

Status: the yearly table is part of the pre-registered test output; reading it year by year is descriptive.

Source: [TIMESFM_REPORT.md](TIMESFM_REPORT.md), section 1.5

### 2.4 Is it just the last two years? / 2026 out-of-sample check

**What was asked.** Did a bad 2024-2025 drag the whole test down? And does fresh 2026 data change the picture?

**Last two years (exploratory).** This split was made **after** the test results were known and was not planned. AUC:

| period | h=1 | h=5 | our simple model, h=5 | TimesFM minus our simple model, h=5 [95% range] |
|---|---|---|---|---|
| 2013-2018 (used to choose the setup) | 0.497 | 0.548 | n/a | n/a |
| 2019-2023 (test without the last two years) | 0.489 | 0.457 | 0.556 | -0.099 [-0.170, -0.031] |
| 2024-2025 (last two years) | 0.462 | 0.464 | 0.477 | -0.013 [-0.134, +0.102] |
| 2019-2025 (full test) | 0.482 | 0.459 | 0.536 | -0.076 [-0.137, -0.020] |

**2026 check (pre-registered as a secondary, descriptive check).** Fresh 2026 data, same locked setup:

| h | days | BA | AUC | delta AUC vs chance [95% range] |
|---|---|---|---|---|
| 1 | 201 | 0.502 | 0.513 | [-0.066, +0.081] |
| 5 | 197 | 0.492 | 0.493 | [-0.150, +0.121] |

**In plain words.**
- Removing 2024-2025 does not help. At h=5, 2019-2023 (0.457) is about the same as the full test (0.459). At h=1 it only moves from 0.482 to 0.489.
- The break is at 2019, not 2024. Before 2019 TimesFM looked mildly useful at h=5 (0.548, range against chance [+0.007, +0.106]). After 2019 that disappears.
- The 0.548 is flattering: 2013-2018 are the years used to pick the best of 10 setups.
- 2026 is close to 0.5 at both horizons. With about 200 days, the ranges run from clearly bad to clearly good, so 2026 tells us very little and does not change the conclusion.

**Tiny example.** 2026 at h=5: AUC 0.493, but the range [-0.150, +0.121] around the gap to chance is wider than the whole 0.45-0.55 band in which all the models in this study sit.

Status: the subperiod split is exploratory; the 2026 check is secondary and descriptive.

Source: [TIMESFM_REPORT.md](TIMESFM_REPORT.md), sections 1.6 and 1.7

### 2.5 Other assets: QQQ, gold, bonds

**What was asked.** If SPY is too hard, does zero-shot TimesFM-3 do better on the Nasdaq-100 (QQQ), gold (GLD), long-term Treasuries (TLT) or medium-term Treasuries (IEF)?

**How it was done.** Same model, one pass, 2019-2025, 1,755 days per asset and horizon. Input is each asset's own log close only (`price`), 256-day history, no calibration. This is not the official SPY setup (which adds 15 other series), so the SPY row differs slightly from section 2.1 (0.453 here vs 0.459 there at h=5). Ranges are block bootstraps (20-day blocks, 1,000 draws). This check was made after the SPY test and is exploratory.

AUC, 2019-2025:

| asset | h=1 AUC [95% range] | h=5 AUC [95% range] | corr. of P(up) with the past 20-day move (h=5) |
|---|---|---|---|
| SPY (S&P 500) | 0.500 [0.475, 0.524] | 0.453 [0.406, 0.499] | -0.36 |
| QQQ (Nasdaq-100) | 0.509 [0.481, 0.536] | 0.472 [0.422, 0.518] | -0.31 |
| GLD (gold) | 0.509 [0.484, 0.537] | **0.543 [0.501, 0.583]** | -0.22 |
| TLT (long-term Treasuries) | 0.498 [0.471, 0.524] | 0.496 [0.450, 0.540] | -0.07 |
| IEF (medium-term Treasuries) | 0.492 [0.468, 0.518] | 0.500 [0.455, 0.551] | -0.03 |

Gold at h=5 by year: 2019 0.512, 2020 0.465, 2021 0.525, 2022 0.418, 2023 0.570, 2024 0.527, 2025 0.583.

At h=5, one-line rules (score = the asset's own past change over 5, 20 or 256 days) all land near 0.5:

| asset | TimesFM-3 | past 5 days | past 20 days | past 256 days |
|---|---|---|---|---|
| SPY | 0.453 | 0.499 | 0.503 | 0.501 |
| QQQ | 0.472 | 0.494 | 0.513 | 0.494 |
| GLD | 0.543 | 0.483 | 0.486 | 0.509 |
| TLT | 0.496 | 0.491 | 0.503 | 0.505 |
| IEF | 0.500 | 0.486 | 0.514 | 0.536 |

**In plain words.**
- QQQ behaves like SPY: below 0.5 at h=5, with a similar bet on a turn.
- The bond funds are a coin flip at both horizons.
- h=1 is a coin flip for every asset (0.49-0.51, every range contains 0.5).
- Gold at h=5 is the only range entirely above 0.5, but its lower end is 0.501. It is 1 of 10 tests (5 assets x 2 horizons); even if all ten were pure coin flips, at least one would land fully above 0.5 about 22% of the time (1 - 0.975^10). After a correction for 10 tests it is no longer significant.
- Gold's 0.543 is not steady: 2020 and 2022 are below 0.5, 2022 (0.418) is close to SPY's worst years.
- The settings were chosen on SPY, nothing was pre-registered for gold, and no simple rule finds anything on gold, so there is no known pattern for TimesFM to pick up. A clean test would need a fixed setup scored once on unseen data (for example 2026), but about 200 days gives a range of roughly +/-0.13.

**Tiny example.** Ask 10 people to flip a coin 20 times each. One will usually look lucky. That does not make them good at flipping coins.

Status: exploratory, after the SPY test.

Source: [TIMESFM_OTHER_ASSETS.md](TIMESFM_OTHER_ASSETS.md), sections 1 to 3

### 2.6 What published studies found

**What was asked.** Does our result fit what others found?

Several studies found that TimesFM does not predict stock returns or direction well when used as released. The closest one tested TimesFM-2.5 on about 600 US stocks and found it below an "always up" rule at every horizon. Others found directional accuracy near 50% or no gain over a random walk. TimesFM did better on a different target (volatility, risk) and when fine-tuned or pre-trained on financial data.

| paper | what they tested | what they found |
|---|---|---|
| [1] Cheung 2026 (arXiv, preprint) | TimesFM-2.5, zero-shot and LoRA fine-tuned. About 600 US stocks (NASDAQ-100 and S&P 500), 2005-2026, direction up to 128 days ahead. | "Zero-shot TimesFM is below the base rate everywhere" (Sec. 6.2): direction accuracy below the "always up" rule at every horizon (for example -0.024 at h=2 and -0.125 at h=128 on the S&P 500 list, Table 5). Fine-tuning cut the point error but gave no directional skill over the base rate. |
| [2] Rahimikia et al. 2025 (arXiv, preprint) | TimesFM 1 and 2, zero-shot, fine-tuned and pre-trained from scratch. Daily excess returns of firms in 94 countries, next day. | "Off-the-shelf pre-trained TSFMs perform poorly in zero-shot and fine-tuning settings" (abstract). TimesFM (500M): out-of-sample R2 -2.80% and "directional accuracy just below 50%" (Sec. 1). Only models pre-trained from scratch on finance data did much better. |
| [3] Noguer i Alonso and Franklin 2026 (arXiv, preprint) | TimesFM-2.5 and others, zero-shot. Five US stocks, 20-day returns, error vs a random walk. | TimesFM-2.5 had one of the two best average ranks, but "gains over the random-walk benchmark are small and sparse" (abstract). On AAPL and JPM the random walk was more accurate (Table 7). |
| [4] Goel et al. 2024 (arXiv, preprint) | TimesFM, zero-shot and fine-tuned. 19 years of daily S&P 100 returns, one-day risk estimate (Value-at-Risk). | "Fine-tuning significantly improves accuracy, showing that zero-shot use is not optimal for VaR" (abstract). The fine-tuned model was among the best methods. |
| [5] Fu et al. 2024 (arXiv, preprint) | TimesFM on financial prices; continued pre-training on about 100 million price points. | "Due to the irregular nature of price data, directly applying TimesFM gives unsatisfactory results" (abstract). The fine-tuned version did better. |
| [6] Goel et al. 2025 (arXiv, preprint) | TimesFM, zero-shot and fine-tuned. Realized volatility of the S&P 500 and stocks, one day ahead. | The balance case. Zero-shot was "a reasonable baseline", and fine-tuned versions "statistically outperform traditional models" (abstract). |

**In plain words.**
- Two studies (1, 2) test direction directly. Both find zero-shot TimesFM no better than a simple baseline: below "always up" in study 1, just under 50% in study 2.
- A third (3) finds no clear win over a random walk.
- The papers that report a good TimesFM (4, 5, 6) fine-tuned it first, or predicted volatility or risk instead of direction.
- **How our result compares.** It fits the pattern: AUC 0.482 (h=1) and 0.459 (h=5), slightly under 0.5. The setups differ (paper 1 used accuracy against an always-up rule on single stocks; paper 2 single firms; paper 3 error on returns; papers 4-6 risk, not direction). None tested TimesFM-3 or SPY direction itself, so they support our direction of result but are not a direct check. We found no paper that reports TimesFM predicting stock direction well.

**Tiny example.** If 70% of days in the data were up, "always say up" scores 70%. A model must beat that number, not 50%.

**References**

1. T. Cheung. "When Directional Accuracy Lies: A Base-Rate-Honest Benchmark for LoRA-Adapted TimesFM on Equity Forecasting." arXiv:2607.12248, 2026. https://arxiv.org/abs/2607.12248
2. E. Rahimikia, H. Ni, W. Wang. "Re(Visiting) Time Series Foundation Models in Finance." arXiv:2511.18578, 2025. https://arxiv.org/abs/2511.18578
3. M. Noguer i Alonso, R. P. Franklin. "Pretrained Time-Series Foundation Models for Financial Return Forecasting." arXiv:2606.27100, 2026. https://arxiv.org/abs/2606.27100
4. A. Goel, P. Pasricha, J. Kanniainen. "Time-Series Foundation Model for Value-at-Risk." arXiv:2410.11773, 2024. https://arxiv.org/abs/2410.11773
5. X. Fu, M. Hirano, K. Imajo. "Financial Fine-tuning a Large Time Series Model." arXiv:2412.09880, 2024. https://arxiv.org/abs/2412.09880
6. A. Goel, P. Pasricha, M. Magris, J. Kanniainen. "Foundation Time-Series AI Model for Realized Volatility Forecasting." arXiv:2505.11163, 2025. https://arxiv.org/abs/2505.11163

All six are arXiv preprints; none is confirmed peer-reviewed.

Status: literature review, not an experiment of ours.

Source: [TIMESFM_REPORT.md](TIMESFM_REPORT.md), "What other studies found"

### 2.7 Checks and limitations

**What was asked.** Could a bug or leak explain the result, and what does the study not cover?

**Checks (all done before the test).**
- **Look-ahead.** Cutting every price series right after day *t* leaves the forecast for *t* unchanged (max change in any quantile = 0), for 3 variants x 3 random dates.
- **Batching.** Running one date alone or inside a batch gives bit-identical outputs, including mixed history lengths.
- **Alignment.** Prediction tables have exactly the test-day index; the bootstrap asserts identical days and labels for both models.
- **Rehearsal.** The full test path was dry-run on the 2017-2018 validation fold (writing separate files) before the single test run. There, calibrated AUC equalled raw AUC (0.5052 and 0.5334), as expected with slope 1.

**Limitations.**
- 2019-2025 was used in other sub-studies of this project, so it is not a pristine hold-out for the project as a whole. It was untouched by this study's selection.
- Zero-shot only: this tests the pretrained forecaster, not a fine-tuned TimesFM.
- `multi` with 1024 or 2048 days of history was not evaluated, for compute reasons.
- The score models close-to-close direction; the label runs from the next open to a later close. Only the level part of that mismatch is absorbed by the calibration shift.
- The 2026 check has about 200 days per horizon and is too small for conclusions.

**In plain words.**
- The checks say the forecasts use only past data and the comparison is like for like. A leak is not the explanation for the weak result.
- The main caveats are scope (zero-shot, one setup family) and the small 2026 sample.

**Tiny example.** Look-ahead check: delete all prices after 2019-05-13, re-run the forecast for 2019-05-13, and get exactly the same 9 quantiles.

**Reproduce.** `timesfm_study.py validate`, `select`, `test` (the test run takes about 10 minutes on CPU and asserts the shortlist hash); `timesfm_other_assets.py` for the asset check (about 3 minutes). Results land in `results/`.

Status: checks and limitations are pre-registered; reproduce notes are for reference.

Source: [TIMESFM_REPORT.md](TIMESFM_REPORT.md), sections 7 to 9

---

## 3. Year by year: where it fails

**Short answer.** Over 2019-2025, TimesFM-3 as released scored slightly worse than a coin flip: AUC 0.482 for tomorrow and 0.459 for the next 5 days. Three years did most of the damage at the next-5-days horizon: 2020 (0.377), 2022 (0.392) and 2025 (0.425). Each had a sharp fall followed by a quick recovery. In the four calm years the score sits near 0.5, which is what a model with nothing to find looks like. The per-year scores come from the pre-registered test. Every explanation of *why* in this section was made after the 2019-2025 results were known, so it is exploratory.

### 3.1 What SPY did each year and how TimesFM-3 scored (the year table)

**What was asked.** Does the score line up with what the market did each year?

**How it was done.** For each test year we took SPY's yearly return, its biggest fall from a high, how many days moved more than 2%, and the share of 5-day windows that ended higher. We put TimesFM-3's AUC (0.5 = coin flip) next to them. Prices include dividends; dates are closing days. The SPY numbers come from `timesfm_explore_spy_years.py` (`results/timesfm_spy_years.csv`).

| year | SPY over the year | biggest fall from a high | back at that high on | days that moved more than 2% | 5-day windows that went up | AUC, tomorrow | AUC, next 5 days |
|---|---|---|---|---|---|---|---|
| 2019 | +31% | -7% (May 3 - Jun 3) | Jun 20 | 7 | 68% | 0.467 | 0.490 |
| 2020 | +18% | -34% (Feb 19 - Mar 23) | Aug 10 | 43 | 63% | 0.466 | **0.377** |
| 2021 | +29% | -5% (Sep 2 - Oct 4) | Oct 20 | 8 | 63% | 0.480 | 0.480 |
| 2022 | -18% | -25% (Jan 3 - Oct 12) | not in 2022 | 46 | 46% | 0.516 | **0.392** |
| 2023 | +26% | -10% (Jul 31 - Oct 27) | Nov 30 | 2 | 62% | 0.505 | 0.507 |
| 2024 | +25% | -8% (Jul 16 - Aug 5) | Sep 19 | 7 | 64% | **0.421** | 0.506 |
| 2025 | +18% | -19% (Feb 19 - Apr 8) | Jun 26 | 14 | 64% | 0.512 | **0.425** |

**In plain words.**

- Most years went up. In 6 of the 7 years, 62-68% of the 5-day windows went up. That alone does not help AUC, because AUC only checks whether the up-days got higher scores than the down-days.
- The bad years line up with the big falls. 2020, 2022 and 2025 each fell 19% or more and had the most big-move days (14 to 46).
- The same table in words: 2020 was the Covid crash and rebound. 2022 was a bear market from Fed rate hikes. 2025 was the April tariff shock. 2023 and 2024 were the AI-led rally, and they were TimesFM's two most normal years at 5 days (about 0.51). So the bad result is not "Covid plus AI". It comes from the drop-and-rebound episodes.

**Tiny example.** Take 4 days from a rising year: 3 go up, 1 goes down. A model that gives every day the score 0.6 is right on 3 of 4 if it calls "up" every day, but it never ranks an up-day above the down-day, so its AUC is 0.5. A model that gives the 3 up-days higher scores than the down-day gets AUC 1.0.

Source: [TIMESFM_REPORT.md](TIMESFM_REPORT.md), "In short: why TimesFM did badly, and what SPY did each year (easy English)"

### 3.2 The years one by one

**What was asked.** For each test year: what did SPY do, and on which days did TimesFM say "up" and was it right?

**How it was done.** This is exploratory: it describes what happened and changes no pre-registered result. All tables use the official TimesFM-3 score (SPY plus 15 covariates, 256 days of history, calibrated threshold 0.58). Each year is cut into phases by the date of the forecast. For 2020, 2022 and 2025 the phases are the falls and recoveries from SPY's own highs and lows. For the other four years, the "fall" runs from the day after the year's high to the low, and the "recovery" runs from the day after the low to the day SPY was back at the high. "other" is every other day. Columns: *days* = number of forecasts in the phase; *market went up after* = days after which the next 5 days ended higher; *TimesFM said "up"* = days with score above 0.58; *TimesFM right* = days where its call matched what happened; *"always up" right* = what a rule that always says "up" would get right (equal to *market went up after*). Many phases have fewer than 30 days, and neighbouring 5-day windows overlap, so short phases are marked "(noisy)": read them as description, not measurement. Ranges are 95% intervals.

**2019: a calm climb with one small dip.** Result: AUC 0.490 for the next 5 days (range 0.339 to 0.640), 0.467 for tomorrow (0.408 to 0.528). Both are indistinguishable from a coin flip. SPY rose almost all year (+31%); the biggest fall was 6.6% (May 3 - Jun 3), back at the high on Jun 20; 55% of days closed above their open. TimesFM said "up" on 40% of days while 68% of windows went up.

| phase (dates) | days | market went up after | TimesFM said "up" | TimesFM right | "always up" right |
|---|---|---|---|---|---|
| fall, May 6 - Jun 3 (noisy) | 20 | 9 (45%) | 18 (90%) | 9 (45%) | 9 (45%) |
| recovery, Jun 4 - Jun 20 (noisy) | 13 | 8 (62%) | 5 (38%) | 4 (31%) | 8 (62%) |
| other (rest of the year) | 219 | 154 (70%) | 77 (35%) | 98 (45%) | 154 (70%) |

In the long "other" stretch the market rose in 70% of windows but TimesFM said "up" on only 35% of days. Nothing else stands out; the two short phases are too small to read. Balanced accuracy (average of the hit rate on up-days and on down-days) at 5 days was 0.474. Our simple model scored 0.478 (5 days) and 0.502 (tomorrow).

*Tomorrow (h=1) details for 2019.* AUC against the real label 0.467 (label: close above the next open); AUC against close-to-close 0.520; against the overnight gap 0.547. The h=1 score's correlation with SPY's past 1-day move is +0.21 and with the past 5-day move -0.06. All near 0.5, so nothing needs explaining at tomorrow. At h=5 the year was called "up" on 40% of days (mean P(up) 0.545).

*Brier for 2019.* Brier score is the average squared gap between the predicted chance of "up" and what happened (1 if the market went up, 0 if not). Lower is better. The "chance baseline" is a constant forecast equal to the up-rate known before 2019. Brier at 5 days: 0.254 against 0.228 for the chance baseline; at tomorrow: 0.259 against 0.248. The report did not check year by year why Brier is worse than the baseline for each year; over the whole test it is worse than the baseline at both horizons.

*Status.* The AUCs and Brier scores come from the pre-registered test. The splits by label type and past move were made after the test (exploratory) and change no result. The same two paragraphs follow for each other year (2024 already has its own h=1 text above).

**2020: the crash and the rebound.** Result: AUC 0.377 for the next 5 days (range 0.257 to 0.499), clearly below a coin flip but only just: the top of the range is 0.499. Tomorrow: 0.466 (0.378 to 0.539), coin flip. SPY fell fast in Feb-Mar (-33.7%, Feb 19 - Mar 23), was back at the high on Aug 10, and ended +18%.

| phase (dates) | days | market went up after | TimesFM said "up" | TimesFM right | "always up" right |
|---|---|---|---|---|---|
| fall, Feb 20 - Mar 23 (noisy) | 23 | 7 (30%) | 23 (100%) | 7 (30%) | 7 (30%) |
| recovery, Mar 24 - Aug 31 | 112 | 79 (71%) | 69 (62%) | 50 (45%) | 79 (71%) |
| other (rest of the year) | 118 | 74 (63%) | 75 (64%) | 55 (47%) | 74 (63%) |

During the fall TimesFM said "up" every day and the market went up in only 30% of windows. During the recovery the market went up in 71% of windows, but TimesFM was right on only 45% of days, below always saying "up". Balanced accuracy was 0.393. Our simple model scored 0.519. Switching detrending off barely changes the SPY-only forecast (0.383 vs 0.380), so detrending is not the cause here.

*Tomorrow (h=1) details for 2020.* AUC against the real label 0.466; against close-to-close 0.434; against the overnight gap 0.477. Correlation of the h=1 score with SPY's past 1-day move -0.14 and past 5-day move -0.25. The h=1 range (0.378 to 0.539) contains 0.5, so there is no h=1 cause to look for. At h=5 the year was called "up" on 66% of days (mean P(up) 0.635) while 63% of windows went up.

*Brier for 2020.* Brier at 5 days: 0.270 against 0.235 for the chance baseline; at tomorrow: 0.257 against 0.246.

**2021: a smooth climb.** Result: AUC 0.480 for the next 5 days (0.363 to 0.581) and 0.480 for tomorrow (0.399 to 0.538). Both are coin flips. SPY rose 29% with only small dips (biggest fall 5.1%, Sep 2 - Oct 4).

| phase (dates) | days | market went up after | TimesFM said "up" | TimesFM right | "always up" right |
|---|---|---|---|---|---|
| fall, Sep 3 - Oct 4 (noisy) | 21 | 5 (24%) | 21 (100%) | 5 (24%) | 5 (24%) |
| recovery, Oct 5 - Oct 20 (noisy) | 12 | 11 (92%) | 12 (100%) | 11 (92%) | 11 (92%) |
| other (rest of the year) | 219 | 143 (65%) | 195 (89%) | 139 (63%) | 143 (65%) |

TimesFM said "up" on 90% of all days (mean P(up) 0.680), almost like always saying "up". Its hit rate (63% in "other") therefore shows no skill. Balanced accuracy was 0.510. Our simple model scored 0.481 (5 days).

*Tomorrow (h=1) details for 2021.* AUC against the real label 0.480; against close-to-close 0.480; against the overnight gap 0.543. Correlation of the h=1 score with SPY's past 1-day move -0.18 and past 5-day move -0.50. The h=1 range (0.399 to 0.538) contains 0.5. At h=5 the year was called "up" on 90% of days (mean P(up) 0.680).

*Brier for 2021.* Brier at 5 days: 0.245 against 0.235 for the chance baseline; at tomorrow: 0.261 against 0.248. Our simple model scored 0.504 at tomorrow.

**2022: a year of falls and bounces.** Result: AUC 0.392 for the next 5 days (0.321 to 0.497), clearly below a coin flip but only just (top of range 0.497). Tomorrow: 0.516 (0.473 to 0.585), coin flip. The Fed raised rates fast. SPY fell in three big steps with sharp bounces between them (-24.5%, Jan 3 - Oct 12) and was not back at the high within the year. Only 46% of 5-day windows went up.

| phase (dates) | days | market went up after | TimesFM said "up" | TimesFM right | "always up" right |
|---|---|---|---|---|---|
| fall 1, Jan 4 - Mar 8 | 44 | 16 (36%) | 41 (93%) | 17 (39%) | 16 (36%) |
| rebound 1, Mar 9 - Mar 29 (noisy) | 15 | 13 (87%) | 0 (0%) | 2 (13%) | 13 (87%) |
| fall 2, Mar 30 - Jun 16 | 55 | 16 (29%) | 24 (44%) | 31 (56%) | 16 (29%) |
| rebound 2, Jun 17 - Aug 16 | 41 | 29 (71%) | 3 (7%) | 15 (37%) | 29 (71%) |
| fall 3, Aug 17 - Oct 12 | 40 | 11 (28%) | 17 (42%) | 22 (55%) | 11 (28%) |
| rebound 3, Oct 13 - Nov 30 | 34 | 22 (65%) | 1 (3%) | 11 (32%) | 22 (65%) |
| other (rest of the year) (noisy) | 22 | 8 (36%) | 9 (41%) | 9 (41%) | 8 (36%) |
| all three falls | 139 | 43 (31%) | 82 (59%) | 70 (50%) | 43 (31%) |
| all three rebounds | 90 | 64 (71%) | 4 (4%) | 28 (31%) | 64 (71%) |

In the three rebounds together TimesFM said "up" on only 4% of days while the market rose in 71% of windows. In the falls it said "up" on 59% of days. Mean P(up) was 0.61 in the falls and 0.46 in the rebounds. Balanced accuracy was 0.416. Our simple model scored 0.490. Detrending off does not help (0.455 as shipped, 0.442 off).

*Tomorrow (h=1) details for 2022.* AUC against the real label 0.516; against close-to-close 0.443; against the overnight gap 0.480. Correlation of the h=1 score with SPY's past 1-day move +0.21 and past 5-day move -0.22. All near 0.5. At h=5 the year was called "up" on 38% of days (mean P(up) 0.553) while 46% of windows went up.

*Brier for 2022.* Brier at 5 days: 0.291 against 0.263 for the chance baseline; at tomorrow: 0.254 against 0.251.

**2023: a calm climb with a 10% dip.** Result: AUC 0.507 for the next 5 days (0.331 to 0.689, the widest range of the seven years) and 0.505 for tomorrow (0.451 to 0.564). Both are coin flips. A steady AI-led climb (+26%) with a 10.0% dip (Jul 31 - Oct 27), back at the high on Nov 30.

| phase (dates) | days | market went up after | TimesFM said "up" | TimesFM right | "always up" right |
|---|---|---|---|---|---|
| fall, Aug 1 - Oct 27 | 63 | 23 (37%) | 33 (52%) | 23 (37%) | 23 (37%) |
| recovery, Oct 30 - Nov 30 (noisy) | 23 | 20 (87%) | 13 (57%) | 12 (52%) | 20 (87%) |
| other (rest of the year) | 164 | 112 (68%) | 27 (16%) | 75 (46%) | 112 (68%) |

In "other", the market rose in 68% of windows but TimesFM said "up" on only 16% of days. Overall it said "up" on 29% of days. Our simple model scored 0.540 (5 days) and 0.463 (tomorrow). One oddity: for the SPY-only forecast, detrending off (0.487) is higher than as shipped (0.447). We did not look into why.

*Tomorrow (h=1) details for 2023.* AUC against the real label 0.505; against close-to-close 0.574; against the overnight gap 0.594. Correlation of the h=1 score with SPY's past 1-day move +0.16 and past 5-day move +0.03. The h=1 range (0.451 to 0.564) contains 0.5. At h=5 the year was called "up" on 29% of days (mean P(up) 0.525) while 62% of windows went up.

*Brier for 2023.* Brier at 5 days: 0.255 against 0.237 for the chance baseline; at tomorrow: 0.255 against 0.245.

**2024: the tomorrow year.** Result: AUC 0.506 for the next 5 days (0.415 to 0.654), a coin flip. But tomorrow: 0.421 (0.343 to 0.461), the worst single cell and clearly below a coin flip. SPY rose 25% with one short, sharp drop (-8.4%, Jul 16 - Aug 5), back at the high on Sep 19.

| phase (dates), next 5 days | days | market went up after | TimesFM said "up" | TimesFM right | "always up" right |
|---|---|---|---|---|---|
| fall, Jul 17 - Aug 5 (noisy) | 14 | 4 (29%) | 14 (100%) | 4 (29%) | 4 (29%) |
| recovery, Aug 6 - Sep 19 | 32 | 24 (75%) | 29 (91%) | 27 (84%) | 24 (75%) |
| other (rest of the year) | 206 | 134 (65%) | 145 (70%) | 111 (54%) | 134 (65%) |

For tomorrow, the 0.421 is not explained. It is not the overnight gap (AUC against the gap is 0.502), not the label (close-to-close is 0.441, also below 0.5 but less so), and not past moves (the plain rules "up after an up day" and "up after a 5-day rise" score 0.467 and 0.454). Our simple model scored 0.498 (tomorrow). We did not test whether 0.421 could be luck given how many year-and-horizon cells we looked at.

**2025: the tariff fall and the recovery.** Result: AUC 0.425 for the next 5 days (0.323 to 0.546), whose range contains 0.5 even though the point value is low. Tomorrow: 0.512 (0.415 to 0.595), coin flip. SPY fell from February to early April (-18.8%, Feb 19 - Apr 8), then climbed back by Jun 26 and ended +18%.

| phase (dates) | days | market went up after | TimesFM said "up" | TimesFM right | "always up" right |
|---|---|---|---|---|---|
| fall, Feb 20 - Apr 8 | 34 | 13 (38%) | 34 (100%) | 13 (38%) | 13 (38%) |
| recovery, Apr 9 - Sep 30 | 120 | 91 (76%) | 17 (14%) | 40 (33%) | 91 (76%) |
| other (rest of the year) | 91 | 52 (57%) | 50 (55%) | 49 (54%) | 52 (57%) |

In the recovery the market rose in 76% of windows but TimesFM said "up" on only 14% of days and was right on 33%. Balanced accuracy was 0.436. Our simple model scored 0.524.

*Tomorrow (h=1) details for 2025.* AUC against the real label 0.512; against close-to-close 0.492; against the overnight gap 0.426. Correlation of the h=1 score with SPY's past 1-day move +0.02 and past 5-day move -0.31. The h=1 range (0.415 to 0.595) contains 0.5, and nothing unusual was found at h=1. At h=5 the year was called "up" on 41% of days (mean P(up) 0.554) while 64% of windows went up.

*Brier for 2025.* Brier at 5 days: 0.276 against 0.234 for the chance baseline; at tomorrow: 0.261 against 0.249.

**In plain words.**

- Result and range for 2020, 2022 and 2025 are all low, but only 2020 and 2022 have a range below 0.5, and even they only just.
- The four calm years (2019, 2021, 2023, 2024) have ranges that contain 0.5 with room to spare at 5 days. Nothing needs explaining there.
- The Brier score (squared error of the probabilities; lower is better) was worse than the chance baseline in every year's table. Example: 2025, 0.276 against 0.234 at 5 days.
- A low "TimesFM right" count does not by itself make a low AUC, because AUC only looks at the ranking of the scores.

**Tiny example.** Take 10 recovery days like 2025, where the market goes up after 7. TimesFM says "up" on about 1 and "down" on the other 9. At most 3 of the 9 "down" calls can be right, so most calls are wrong. Always saying "up" would be right on 7.

Source: [TIMESFM_REPORT.md](TIMESFM_REPORT.md), "Each year in detail" (2019, 2020, 2021, 2022, 2023, 2024, 2025)

### 3.3 Falls and recoveries: what TimesFM did inside the bad years

**What was asked.** In 2020, 2022 and 2025, what did TimesFM do while the market was falling, and while it was recovering? (Exploratory.)

**How it was done.** We split the three worst years into falling and recovering stretches using SPY's highs and lows, then looked at the average P(up), how often it called "up", and how often the next 5 days really went up.

| stretch | SPY move | TimesFM's average P(up) | days it called "up" | days that actually went up over the next 5 days |
|---|---|---|---|---|
| 2020 fall (Feb 20 - Mar 23) | -34% | 0.83 | 100% | 30% |
| 2020 recovery (Mar 24 - Aug 31) | +57% | 0.60 | 62% | 71% |
| 2022 falls (3 legs, Jan - Oct) | -13%, -21%, -17% | 0.61 | 59% | 31% |
| 2022 rebounds (3 legs, Mar - Nov) | +11%, +18%, +14% | 0.46 | 4% | 71% |
| 2025 fall (Feb 20 - Apr 8) | -19% | 0.75 | 100% | 38% |
| 2025 recovery (Apr 9 - Sep 30) | +35% | 0.48 | 14% | 76% |

We also split each year's days into three equal groups by TimesFM's score. In all three years the top-scored group went up less often than the bottom-scored group: 54% vs 78% in 2020, 35% vs 58% in 2022, and 60% vs 68% in 2025. And in every test year, the more SPY had risen over the past 20 days, the lower TimesFM's P(up): the correlation is between -0.21 and -0.68 each year.

**In plain words.**

- It got the direction backwards in every stretch. In falls it called "up" on almost every day (every single day in 2020 and 2025). In recoveries it mostly stopped calling "up", although 71-76% of windows went up.
- Its highest scores landed on the wrong days. That is exactly what an AUC below 0.5 means.
- Our first guess was that TimesFM continues the recent trend. The daily scores showed nearly the opposite: it bets on a turn (a bounce after a fall, a pullback after a rise).
- Is it just a simple rule in disguise? Two one-line rules were scored on the same days. "Bounce after a fall" (the bigger the 20-day drop, the higher the score) scored AUC 0.497 over 2019-2025 at 5 days. "Keep going" (the bigger the 256-day rise, the higher the score) scored 0.501. TimesFM-3 scored 0.459. Neither rule's yearly AUC tracks TimesFM's (correlation 0.03 and 0.30), so TimesFM is not just one of them. With 7 years, these correlations are very rough.
- Where the turn bet comes from was checked inside the model: it comes from the network, not from the detrending step. That check is covered in another section.

**Tiny example.** In the 2020 fall, TimesFM called "up" on all 23 days. Only 7 of those windows went up. It was right on exactly the 30% that went up, the same as always saying "up".

Source: [TIMESFM_REPORT.md](TIMESFM_REPORT.md), "1.3 Why it fails (possible reasons)"

### 3.4 The calm years are not good either

**What was asked.** Is the poor score only a crash problem, or are the calm years also weak? (Exploratory.)

**How it was done.** We compared each year's 5-day AUC with its 95% interval (block bootstrap, which resamples runs of neighbouring days so that overlapping windows are respected; `results/timesfm_split_years.csv`).

| | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 |
|---|---|---|---|---|---|---|---|
| AUC, next 5 days | 0.490 | 0.377 | 0.480 | 0.392 | 0.507 | 0.506 | 0.425 |
| 95% interval | 0.34-0.64 | 0.26-0.50 | 0.36-0.58 | 0.32-0.50 | 0.33-0.69 | 0.42-0.65 | 0.32-0.55 |

The calm years 2021, 2023 and 2024 reach only 0.48-0.51, far from the 0.548 of 2013-2018. That earlier figure is partly flattering, because those years were used to choose the setup.

**In plain words.**

- A single year's AUC moves by 0.1 or more by luck alone. A year has about 250 days, and neighbouring 5-day windows mostly overlap, so it holds far fewer independent outcomes than it seems.
- The calm years look exactly like a model with no information. The ranges of 2019, 2021, 2023 and 2024 all contain 0.5, so there is nothing special to explain.
- Only 2020 and 2022 are below 0.5, and just barely: the upper ends are 0.499 and 0.497.
- 2021 acts like a model that gives every day nearly the same high score. 63% of windows went up, and TimesFM called "up" on 90% of days. Its accuracy was 0.615, close to the 0.631 from always saying "up". But its AUC was 0.480: inside 2021, the days it scored higher were not followed by a rise any more often than the others.
- Not explained: why no year after 2019 was really good. Reading (not tested): the more likely reason is that SPY's short-term direction has no stable pattern to find. Both simple rules sitting near 0.50 point the same way. Over 2019-2025, SPY's move in the last 20 days has correlation 0.00 with its next 5 days.

**Tiny example.** In 2021, if TimesFM says "up" on 9 of 10 days picked at random, and the market goes up after 6 of the 10, it is right on about 0.9 x 6 + 0.1 x 4 = 5.8 of 10. A hit rate near 60% shows no skill.

Source: [TIMESFM_REPORT.md](TIMESFM_REPORT.md), "1.3 Why it fails (possible reasons)" (calm years, 95% intervals, 2021)

### 3.5 Is the bet on a turn what made 2020, 2022 and 2025 bad?

**What was asked.** TimesFM bets on a turn. Did that bet sink the three bad years? (Exploratory.) Answer: mostly not.

**How it was done.** We split TimesFM's 5-day forecast into two parts and scored each on its own. The *turn part* is whatever can be computed from SPY's moves over the last 20 days, with the pull-back allowed to grow with volatility. It accounts for 59% of how the forecast moves from day to day. The *rest* is everything else. This uses the SPY-only forecast with detrending as shipped (`timesfm_explore_split.py`). The official score gives the same picture.

AUC of each part, by year:

| year | whole forecast (P(up)) | turn part | rest |
|---|---|---|---|
| 2019 | 0.511 | 0.583 | 0.471 |
| **2020** | **0.383** | 0.487 | **0.375** |
| 2021 | 0.493 | 0.555 | 0.510 |
| 2022 | 0.455 | 0.505 | 0.460 |
| 2023 | 0.447 | 0.480 | 0.452 |
| 2024 | 0.468 | 0.566 | 0.479 |
| **2025** | **0.459** | 0.530 | **0.392** |

And by stretch, the share of days on which each part points up (the "rest" points up when it is above its usual level, so a random pusher scores 50%):

| stretch | windows that went up | turn part points up | rest pushes the forecast up |
|---|---|---|---|
| 2020 fall | 30% | 100% | 70% |
| 2020 recovery | 71% | 62% | 52% |
| 2022 falls (3 legs) | 31% | 100% | 36% |
| 2022 rebounds (3 legs) | 71% | 79% | 20% |
| 2025 fall | 38% | 100% | 88% |
| 2025 recovery | 76% | 82% | 20% |

The official score agrees. Take out the part explained by the past 20-day move, and what is left scores 0.357 in 2020, 0.368 in 2022 and 0.407 in 2025. The 20-day part scores 0.541, 0.507 and 0.497.

**In plain words.**

- The turn part never sank a year. On its own it scores 0.48-0.58 every year.
- The rest sank 2020 and 2025 (0.375 and 0.392).
- The turn part was wrong in the falls and right in the recoveries. It pointed "up" in both, so over a year the two roughly cancel.
- The rest is what stopped TimesFM from calling "up" in the recoveries. In the 2022 rebounds and the 2025 recovery it pushed the forecast down on 80% of days, while 71-76% of windows went up. In the 2020 and 2025 falls it mostly pushed up, which was wrong too.
- The rest is not a simple combination of past moves. Adding SPY's moves over the past 1-3 months and the past year (also allowed to change with volatility) explains 69% of the forecast, but what is left still scores 0.39-0.40 in 2020 and 2025.

**Tiny example (shaped like 2025).** Take 4 days: 2 in the fall (both went down) and 2 in the recovery (both went up).

- The turn part says "up" on all 4: wrong twice, right twice. A coin flip.
- The rest says "up" on the 2 fall days and "down" on the 2 recovery days: wrong all 4 times.
- Add them and the forecast is worse than a coin flip, because of the rest.

Source: [TIMESFM_REPORT.md](TIMESFM_REPORT.md), "1.3 Why it fails (possible reasons)" (Is the bet on a turn what made 2020, 2022 and 2025 bad? Mostly not)

### 3.6 What the rest reacts to: found for part of 2025, not for 2020 and 2022

**What was asked.** What in TimesFM's input does the "rest" react to? (Exploratory.)

**How it was done.** We changed the 256 days that TimesFM sees and watched the AUC of the rest (`timesfm_verify_rest.py`, `results/timesfm_rest_*.csv`; SPY-only input, detrending as shipped). "Straight-line trend" means the line the built-in detrending step fits through the past 256 days and continues into the forecast.

| what we changed in the 256 days TimesFM sees | rest AUC 2020 | 2022 | 2025 | 2025 recovery days where the rest pushes up |
|---|---|---|---|---|
| nothing (reference) | 0.375 | 0.460 | 0.392 | 29% |
| removed the straight-line trend | 0.408 | 0.455 | 0.469 | 50% |
| reversed the straight-line trend | 0.378 | 0.447 | 0.544 | 75% |
| one older stretch made random (days 21-60, 61-120, 121-190 or 191-255 back) | 0.37-0.38 | 0.41-0.48 | 0.33-0.40 | 29-40% |
| all of days 21-255 back made random | 0.515 | 0.468 | 0.432 | 45% |

Detrending switched off, SPY-only AUC:

| year | as shipped | detrending off |
|---|---|---|
| 2023 | 0.447 | 0.487 |
| 2024 | 0.468 | 0.428 |
| 2025 | 0.459 | 0.496 |

Over 2019-2025 the two are the same (0.453 vs 0.455; the source does not say which is which).

**In plain words.**

- In 2025, part of the rest is the built-in detrending. When a straight line fits the last 256 days well, TimesFM continues that line into its forecast (on made-up data with a steady drift, the forecast equals the continued line almost exactly). During the 2025 recovery, that line pulled the forecast down. Remove the line and the 2025 rest goes from 0.39 to 0.47, with recovery days back at 50%.
- Detrending matters year by year but not overall: it helps in 2025 and 2023 when off, hurts in 2024, and cancels out over 2019-2025.
- 2020 and 2022: not found. Making any single older stretch random does not remove the problem, and neither does removing the line. Only making all of the older 235 days random does, but then TimesFM's whole forecast has no signal left (AUC 0.50 over all years), so that tells us nothing.
- It is not a stable rule either. A flexible model trained on SPY's past moves (last 20 days, all 255 days, or features like the fall from the 1-year high) cannot predict the rest in a year it has not seen: it explains about 0% of it.
- Tomorrow is not covered. Everything in 3.5 and 3.6 is about the next 5 days. The worst tomorrow year is 2024 (0.421), and none of this explains it.

**What we can say.**

- Measured: in its three worst years, TimesFM expected a bounce while the market was still falling, and a pullback while it was still recovering.
- Checked: the bet on a turn comes from the network, not from detrending, and on its own it scores about 0.5 in every year. The loss comes from the rest, which kept pointing down in recoveries. In 2025, part of the rest is the detrending line.
- Not found: what the rest reacts to in 2020 and 2022.
- Data leakage does not explain it. TimesFM's pretraining data could include public price history before about 2023, but 2019-2023 is its weakest stretch, so memorising SPY cannot be behind the result.
- Decision: TimesFM-3 used as released is not usable for this task. It is reported as a negative result and left out of the final model.

**Tiny example.** In the 2025 recovery, the rest pushes the forecast up on only 29% of days. With the straight line removed from the input it pushes up on 50% (a coin flip), and with the line reversed on 75%.

Source: [TIMESFM_REPORT.md](TIMESFM_REPORT.md), "1.3 Why it fails (possible reasons)" (What the rest reacts to: found for part of 2025, not for 2020 and 2022)

---

## 4. Can we correct it afterwards? The drift layer and the VIX

**Short answer.** No. We put four "correction layers" (the team's drift methods) and five uses of the VIX on top of the unchanged TimesFM-3 score. None of them beats both TimesFM-3 as released and our simple model after the Holm correction. The best layer, a small model on top for tomorrow, reaches AUC 0.524 (TimesFM-3 as released: 0.482), but the gain comes from the width of TimesFM's forecast range, which acts as a volatility gauge. It does not come from TimesFM's direction call.

Terms used in this section:

* **Drift layer**: a small piece of code placed after TimesFM. It takes TimesFM's daily score and adjusts it, using only past data, so that it follows a changing market. TimesFM itself is never retrained.
* **Recalibration**: shifting (and maybe tilting) all probabilities so that, on average, they match what recently happened.
* **Stacking**: fitting a small logistic regression whose inputs are TimesFM's outputs (score, median forecast, range width). The regression learns how to weigh them.
* **Hedge**: a method that mixes several "experts" and gives more weight to the one with the lower recent log loss (a loss that punishes confident wrong probabilities).
* **Drift detector**: an alarm that fires when the model's recent errors jump. When it fires, the calibration is refitted.
* **Balanced accuracy (BA)**: the average of the hit rate on up days and the hit rate on down days. 0.5 = coin flip.
* **Brier score**: the mean squared error of the probabilities. Lower is better. A forecast that always says "the base rate" scores about 0.248 for tomorrow and 0.238 for next 5 days.
* **Holm correction**: when we make many comparisons, some look good by luck. Holm raises the p-values to account for the number of tests. A result counts only if the adjusted p is below 0.05.
* **Sharpe ratio**: return per unit of risk (annual return divided by annual volatility, roughly).

All tests below use the same rows as the main TimesFM study: 1,759 days for tomorrow and 1,755 for next 5 days (2019-2025, run once).

---

### 4.1 The drift layer: four ways to correct TimesFM's output

*Pre-registered.* Settings were chosen on 2015-2018 and locked (file hash and timestamps) before the 2019-2025 test was run.

**What was asked.** The team has a set of drift methods from its main experiment. Can they repair TimesFM's score if we leave the model frozen?

**How it was done.** The cached forecasts of the official setup are read; no model call is made. The score is TimesFM's probability of "up", read off its forecast quantiles. At each decision date only labels that were already known are used (checked by an assertion in every fit). Four layers:

| Layer | What it does in plain words |
|---|---|
| Recalibration | Looks at the last N known days and shifts TimesFM's probabilities so their average matches the real up-rate. Refit every R days. Either shift only ("offset") or shift and tilt ("Platt", where the tilt may turn negative and flip the ranking). |
| Stacking | A standardised logistic regression on TimesFM's score, optionally plus its median forecast return and its q90-q10 spread (the width of the range). Fitted once, on an expanding window, or on a rolling window. |
| Hedge | Mixes three experts (TimesFM as released, our simple model, the base rate) with weights from their recent discounted log loss. It never knows more than its experts; it only picks among them. |
| Detector | Runs a drift detector (Page-Hinkley or ADWIN) on TimesFM's own loss. When it fires, at least 21 days after the last fit, the calibration is refitted on a recent window. |

**How settings were fixed.** Each family had a small grid (34 configurations per horizon: recalibration 12, stacking 8, Hedge 6, detector 8). A configuration was "eligible" if it beat TimesFM-3 as released on both AUC and BA in both selection folds (2015-16 and 2017-18). Of the eligible ones, the best was taken. The team's third fold (2013-14) was not used, because TimesFM's cached forecasts begin on 2013-01-02 and there is nothing earlier to calibrate on.

**Result of the selection: no configuration was eligible in any family at either horizon.** So each chosen configuration is only the "least bad" one. Most config-fold pairs were worse than TimesFM on AUC, because TimesFM was a strong reference in the selection years (next-5-days AUC 0.571 and 0.533 in the two folds). We ran the test as pre-registered anyway.

| h | family | chosen config | what it is |
|---|---|---|---|
| tomorrow | recalibration | platt-7 | shift only, window 252, refit every 63 rows |
| tomorrow | stacking | stack-4 | score + median return + q90-q10 spread; fitted once |
| tomorrow | Hedge | hedge-1 | eta 20, loss half-life 252 |
| tomorrow | detector | detect-0 | Page-Hinkley; refit window 504 |
| next 5 days | recalibration | platt-6 | shift only, window 252, refit every 21 rows |
| next 5 days | stacking | stack-7 | same three inputs; rolling 504, refit every 21 |
| next 5 days | Hedge | hedge-1 | eta 20, loss half-life 252 |
| next 5 days | detector | detect-5 | ADWIN on 0/1 error; expanding refit window |

**In plain words.**

* The layers only use TimesFM's output. They add information only through the extra experts (Hedge) or the extra inputs (stacking).
* The order of events is on record: the choices file was written 11 seconds before the test started, and the test refuses to run if the file hash differs from the one in the pre-registration.

**Tiny example.**

* *Recalibration.* Over the last 252 days TimesFM's average P(up) was 0.50 but 60% of days were up. The shift moves every probability up so the average becomes 0.60. This changes the Brier score and the threshold, but not which days rank above which, so AUC barely moves. Only a tilt that turns negative reverses the ranking.
* *Hedge.* Recent average log losses are 0.70 (TimesFM), 0.69 (our simple model), 0.69 (base rate). With eta 20 the weights are about 0.29 / 0.36 / 0.36: a weak tilt away from TimesFM.
* *Detector.* Page-Hinkley adds up how much the loss exceeds its running average. If the loss jumps from 0.69 to 0.79 for a week, the sum passes the alarm level after about five days and the calibration is refitted.

Source: [TIMESFM_DRIFT.md](TIMESFM_DRIFT.md), section 2

---

### 4.2 Drift results

*Pre-registered main test.*

**What was asked.** Does any layer beat TimesFM-3 as released and our simple model? The pre-registered rule needs both: adjusted p below 0.05 against the static score on AUC and BA, and the same against our simple model.

**Levels** (AUC: 0.5 = coin flip; BA: 0.5 = coin flip).

Tomorrow (n = 1,759):

| Method | Config | AUC | BA | Brier | Share of days predicted up |
|---|---|---|---|---|---|
| TimesFM-3 as released | | 0.482 | 0.483 | 0.2589 | 0.49 |
| Recalibration | platt-7 | 0.487 | 0.477 | 0.2606 | 0.47 |
| Stacking | stack-4 | 0.524 | 0.537 | 0.2476 | 0.66 |
| Hedge | hedge-1 | 0.481 | 0.470 | 0.2494 | 0.37 |
| Detector | detect-0 | 0.482 | 0.477 | 0.2486 | 0.41 |
| Our simple model | | 0.508 | 0.514 | 0.2491 | 0.25 |
| Chance (base rate) | | 0.500 | 0.500 | 0.2480 | 1.00 |

Next 5 days (n = 1,755):

| Method | Config | AUC | BA | Brier | Share of days predicted up |
|---|---|---|---|---|---|
| TimesFM-3 as released | | 0.459 | 0.467 | 0.2612 | 0.54 |
| Recalibration | platt-6 | 0.481 | 0.487 | 0.2686 | 0.50 |
| Stacking | stack-7 | 0.489 | 0.507 | 0.2407 | 0.62 |
| Hedge | hedge-1 | 0.484 | 0.480 | 0.2399 | 0.50 |
| Detector | detect-5 | 0.459 | 0.463 | 0.2397 | 0.45 |
| Our simple model | | 0.536 | 0.536 | 0.2390 | 0.48 |
| Chance (base rate) | | 0.500 | 0.500 | 0.2380 | 1.00 |

**Differences** (method minus comparator; positive = method better; Brier sign flipped; 95% block-bootstrap interval; p is one-sided, raw / Holm over 16 tests per horizon). Block bootstrap means we resample runs of consecutive days, so that the day-to-day dependence is kept.

Method minus TimesFM-3 as released:

| h | Method | dAUC [CI] | p / Holm | dBA [CI] | p / Holm |
|---|---|---|---|---|---|
| tomorrow | Recalibration | +0.006 [-0.003, +0.015] | 0.103 / 1.000 | -0.006 [-0.020, +0.008] | 0.782 / 1.000 |
| tomorrow | Stacking | +0.043 [-0.003, +0.090] | 0.037 / 0.562 | +0.054 [+0.016, +0.091] | 0.002 / 0.032 |
| tomorrow | Hedge | -0.001 [-0.012, +0.008] | 0.621 / 1.000 | -0.013 [-0.031, +0.003] | 0.937 / 1.000 |
| tomorrow | Detector | +0.000 [+0.000, +0.000] | 1.000 / 1.000 | -0.005 [-0.017, +0.007] | 0.807 / 1.000 |
| next 5 days | Recalibration | +0.022 [+0.001, +0.046] | 0.019 / 0.312 | +0.020 [-0.007, +0.047] | 0.074 / 1.000 |
| next 5 days | Stacking | +0.030 [-0.050, +0.113] | 0.215 / 1.000 | +0.040 [-0.026, +0.108] | 0.113 / 1.000 |
| next 5 days | Hedge | +0.025 [-0.004, +0.056] | 0.042 / 0.630 | +0.013 [-0.016, +0.044] | 0.185 / 1.000 |
| next 5 days | Detector | +0.000 [+0.000, +0.000] | 1.000 / 1.000 | -0.003 [-0.019, +0.013] | 0.659 / 1.000 |

Method minus our simple model:

| h | Method | dAUC [CI] | p / Holm | dBA [CI] | p / Holm |
|---|---|---|---|---|---|
| tomorrow | Recalibration | -0.020 [-0.056, +0.017] | 0.837 / 1.000 | -0.037 [-0.067, -0.005] | 0.988 / 1.000 |
| tomorrow | Stacking | +0.017 [-0.023, +0.059] | 0.215 / 1.000 | +0.023 [-0.008, +0.057] | 0.076 / 1.000 |
| tomorrow | Hedge | -0.027 [-0.058, +0.002] | 0.965 / 1.000 | -0.044 [-0.070, -0.017] | 0.999 / 1.000 |
| tomorrow | Detector | -0.026 [-0.062, +0.011] | 0.907 / 1.000 | -0.036 [-0.065, -0.007] | 0.993 / 1.000 |
| next 5 days | Recalibration | -0.054 [-0.108, -0.000] | 0.976 / 1.000 | -0.050 [-0.093, -0.005] | 0.985 / 1.000 |
| next 5 days | Stacking | -0.046 [-0.113, +0.024] | 0.898 / 1.000 | -0.030 [-0.085, +0.031] | 0.847 / 1.000 |
| next 5 days | Hedge | -0.052 [-0.092, -0.012] | 0.995 / 1.000 | -0.056 [-0.094, -0.020] | 0.998 / 1.000 |
| next 5 days | Detector | -0.076 [-0.137, -0.020] | 0.995 / 1.000 | -0.073 [-0.120, -0.028] | 0.999 / 1.000 |

**What each layer did in 2019-2025.**

| h | Layer | Refits or alarms | Share of fits with a negative slope on the score | Mean slope |
|---|---|---|---|---|
| tomorrow | Recalibration (shift only) | 28 refits | 0% (slope fixed at 1) | 1.00 |
| tomorrow | Stacking | 1 fit | 100% | -0.009 |
| tomorrow | Detector (Page-Hinkley) | 0 alarms | 0% | +0.023 |
| next 5 days | Recalibration (shift only) | 84 refits | 0% (slope fixed at 1) | 1.00 |
| next 5 days | Stacking (rolling) | 83 refits | 79% | -0.164 |
| next 5 days | Detector (ADWIN) | 0 alarms | 0% | +0.214 |

Mean Hedge weights (TimesFM / our simple model / base rate): 0.24 / 0.37 / 0.39 for tomorrow and 0.15 / 0.42 / 0.44 for next 5 days.

**Which two layers were used in the talk.** The slides show "TimesFM + drift layer". For tomorrow this is the small model on top (stack-4). For next 5 days it is the monthly shift (platt-6: a shift refitted every 21 days on the last 252 labels). Both are the pre-registered configurations of their family. The VIX follow-up (4.6) says the slides' choice of these two as the layer was made by a rule set after the layer's own test.

**In plain words.**

* No layer wins. Stacking for tomorrow is the only one with an adjusted p below 0.05 against TimesFM-3 as released (BA +0.054, adjusted p 0.032). Against our simple model its adjusted p is 1.0, and its AUC gain over TimesFM has an interval that includes 0. The rule needs both, so the verdict is "no win" for every method at both horizons.
* For next 5 days, recalibration and Hedge have raw p of 0.019 and 0.042 on AUC, but after Holm they are 0.312 and 0.630.
* The detector never fired. It therefore ranks days exactly as TimesFM-3 as released does (same AUC to the last digit).
* Brier caution: Hedge and the detector improve Brier by about 0.010 (tomorrow) and 0.021 (next 5 days). The detector has the same AUC as TimesFM, so that gain is only shrinking probabilities toward the base rate. It is not better ranking.
* Stacking says "up" on 66% of days for tomorrow, while up days are about 55% of the sample. This helps BA.
* Our simple model stays best for next 5 days (AUC 0.536). Every drift method is 0.05-0.08 lower in AUC; the intervals for Hedge and the detector exclude 0.

**Tiny example (AUC).** With 10 up days and 10 down days there are 100 up/down pairs. AUC 0.52 means the model puts the up day higher in about 52 pairs. A coin flip gives 50 and 0.48 gives 48.

**Tiny example (the win rule).** Stacking passes "adjusted p below 0.05 against TimesFM on BA" (0.032). It fails the same test against our simple model (adjusted p 1.0; its BA is +0.023 higher but the interval [-0.008, +0.057] contains 0).

**Exploratory add-on: AUC by year** (not pre-registered, no correction; about 250 days per year, so each cell is noisy, roughly +/-0.04).

Tomorrow:

| Method | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 |
|---|---|---|---|---|---|---|---|
| TimesFM-3 as released | 0.467 | 0.466 | 0.480 | 0.516 | 0.505 | 0.421 | 0.512 |
| Recalibration | 0.456 | 0.474 | 0.478 | 0.505 | 0.506 | 0.427 | 0.499 |
| Stacking | 0.572 | 0.474 | 0.582 | 0.538 | 0.491 | 0.599 | 0.548 |
| Hedge | 0.463 | 0.463 | 0.483 | 0.509 | 0.491 | 0.432 | 0.506 |
| Our simple model | 0.502 | 0.515 | 0.504 | 0.493 | 0.463 | 0.498 | 0.515 |

Next 5 days:

| Method | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 |
|---|---|---|---|---|---|---|---|
| TimesFM-3 as released | 0.490 | 0.377 | 0.480 | 0.392 | 0.507 | 0.506 | 0.425 |
| Recalibration | 0.479 | 0.363 | 0.488 | 0.383 | 0.472 | 0.539 | 0.395 |
| Stacking | 0.359 | 0.614 | 0.478 | 0.514 | 0.443 | 0.357 | 0.575 |
| Hedge | 0.462 | 0.434 | 0.465 | 0.429 | 0.518 | 0.470 | 0.397 |
| Our simple model | 0.478 | 0.519 | 0.481 | 0.490 | 0.540 | 0.432 | 0.524 |

(The detector row equals the TimesFM row in every year and is omitted. Our simple model's 2025 value for next 5 days is printed in the source as 0.524.)

* For tomorrow, stacking is above 0.5 in five of seven years (2019, 2021, 2022, 2024, 2025). TimesFM as released is below 0.5 in four of seven.
* For next 5 days, TimesFM as released collapses in 2020 (0.38), 2022 (0.39) and 2025 (0.42). Recalibration and Hedge fall in the same years. Stacking does the opposite in 2020 (0.61) but loses badly in 2019 and 2024 (0.36 each): it flipped direction at the wrong time.

Source: [TIMESFM_DRIFT.md](TIMESFM_DRIFT.md), sections 1.1-1.4 and 2.2

---

### 4.3 Why the drift layer raised AUC: tomorrow

*Exploratory.* Everything in 4.3 and 4.4 was computed after the 2019-2025 test numbers were known, on the same rows, with no model call. About 170 AUC figures and 11 paired bootstrap contrasts were computed; the intervals are the only inference offered and none should be read as a significance claim.

**What was asked.** Stack-4 lifted AUC from 0.482 to 0.524. What did it learn?

**What stack-4 learned.** It was fitted once on 2013-2018 (1,510 rows, up-rate 0.542).

| input | standardised coefficient |
|---|---|
| TimesFM logit score | -0.003 |
| median forecast return | -0.022 |
| spread q90-q10 (range width) | +0.046 |

So the layer throws away TimesFM's direction call. It bets on the width of the forecast range: a wider range gives a slightly higher P(up). One standard deviation of width (about 1% in price) moves the odds of an up day by about +1.1 percentage points.

**Single-feature AUCs.**

| feature | AUC 2013-2018 (fit window) | AUC test 2019-2025 |
|---|---|---|
| TimesFM logit score | 0.497 | 0.482 |
| median forecast return | 0.500 | 0.491 |
| range width (spread q90-q10) | 0.520 | 0.520 |
| width / its trailing-252 mean | 0.518 | 0.510 |
| VIX level | 0.513 | 0.506 |
| 20-day realised volatility (rv20) | 0.524 | 0.507 |
| stack-4 (fixed layer) | - | 0.524 |

The width alone reaches nearly all of stack-4, and it has the same AUC (0.520) in the fit window and in the test.

**Is the width a volatility gauge?** Yes, largely. Spearman rank correlation of the width with the VIX is 0.867 (2013-18) and 0.801 (2019-25); with rv20 it is 0.806 and 0.855. With TimesFM's own score it is 0.076 and -0.025. (Spearman correlation compares rankings: 1 = same order.)

Fixed layers fitted on the same window as stack-4, test AUC:

| model | test AUC |
|---|---|
| LR on width only | 0.520 |
| LR on VIX only | 0.506 |
| LR on rv20 only | 0.507 |
| LR on width + VIX | 0.518 |
| LR on width + rv20 | 0.509 |
| stack-4 | 0.524 |
| width with VIX removed (linear / log) | 0.512 / 0.513 |
| width with rv20 removed (linear / log) | 0.521 / 0.518 |

Paired bootstrap, difference in test AUC (p unadjusted; two to six looks at the same rows):

| A | B | A - B | 95% CI | one-sided p |
|---|---|---|---|---|
| stack-4 | LR on rv20 | +0.017 | [-0.001, +0.038] | 0.029 |
| stack-4 | LR on VIX | +0.018 | [-0.007, +0.042] | 0.082 |
| stack-4 | LR on width | +0.005 | [-0.012, +0.024] | 0.277 |
| stack-4 | LR on width + VIX | +0.006 | [-0.012, +0.026] | 0.239 |
| LR on width | LR on rv20 | +0.012 | [+0.001, +0.025] | 0.020 |
| LR on width | TimesFM as released | +0.038 | [-0.002, +0.073] | 0.031 |

**Up-rate by width quintile** (days split into five equal groups by width; each cell is about 300-350 days, so one cell is uncertain by about 2.7 points).

| width quintile (low to high) | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| 2013-2018 | 0.536 | 0.500 | 0.525 | 0.587 | 0.560 |
| 2019-2025 | 0.491 | 0.540 | 0.593 | 0.580 | 0.528 |

**By year.** AUC of each feature in the test:

| feature | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 |
|---|---|---|---|---|---|---|---|
| width | 0.556 | 0.452 | 0.585 | 0.563 | 0.477 | 0.561 | 0.551 |
| VIX | 0.561 | 0.445 | 0.546 | 0.561 | 0.466 | 0.525 | 0.525 |
| rv20 | 0.531 | 0.455 | 0.555 | 0.531 | 0.488 | 0.540 | 0.540 |
| stack-4 | 0.572 | 0.474 | 0.582 | 0.538 | 0.491 | 0.599 | 0.548 |
| TimesFM as released | 0.467 | 0.466 | 0.480 | 0.516 | 0.505 | 0.421 | 0.512 |

Test AUC after dropping stress years:

| sample | width | VIX | rv20 | stack-4 | TimesFM as released |
|---|---|---|---|---|---|
| all 2019-2025 | 0.520 | 0.506 | 0.507 | 0.524 | 0.482 |
| without 2020 | 0.530 | 0.509 | 0.516 | 0.534 | 0.483 |
| without 2022 | 0.536 | 0.514 | 0.520 | 0.540 | 0.474 |
| without 2020 and 2022 | 0.553 | 0.520 | 0.534 | 0.557 | 0.474 |

**In plain words.**

* The layer does not use TimesFM's direction. It uses one number: how wide TimesFM's range is.
* The width is mostly a volatility gauge, a ranking of "calm day vs nervous day". The rule it found is "more volatile than usual, a bit more likely to close up". The effect is worth a few AUC points.
* We cannot say the width beats a plain VIX or rv20 layer. Stack-4 minus the rv20 layer is +0.017 [-0.001, +0.038]. Stack-4 minus the VIX layer is +0.018 [-0.007, +0.042]. Against the width alone the gap is 0.005. What is left of the width after removing the VIX still ranks at AUC 0.512, and after removing rv20, 0.521, which is within noise.
* The pattern points the same way in five of seven years (not 2020, not 2023), and the width, VIX and rv20 fail in the same two years. Removing 2020 and 2022 raises the AUC (width 0.553), so those years do not create the effect; they dilute it.
* The relation is a weak slope, not clean: in 2019-2025 the up-rate is 49% on the calmest fifth, 58-59% in the middle-high fifths, and 53% in the top fifth.
* Reading (not tested): the test period (2019-2025) is more volatile than the fit window (749 of 1,759 days are above the fit window's top width quintile). Whether the effect would hold in a calm decade is unknown.

**Tiny example.** If you rank days only by "wider range = more likely up", then a random up day is ranked above a random down day about 52 times in 100.

Source: [TIMESFM_DRIFT.md](TIMESFM_DRIFT.md), section 7 (7.1-7.4)

---

### 4.4 Why the drift layer raised AUC: next 5 days

*Exploratory* (computed after the test).

**What was asked.** The monthly shift (platt-6) lifted AUC from 0.459 to 0.481. Where does that gain come from?

**Finding 1: the gain is entirely between blocks.** Every 21 days the shift is refitted. Inside one 21-day block the shift is the same for all days, so the order of days inside the block does not change. All the gain therefore comes from comparing days in different blocks. AUC is the share of (up day, down day) pairs where the up day gets the higher score; there are 729,806 such pairs.

| | all pairs | within-block pairs (1.0%) | between-block pairs (99.0%) |
|---|---|---|---|
| TimesFM as released | 0.4592 | 0.5219 | 0.4585 |
| platt-6 | 0.4810 | 0.5219 | 0.4806 |
| gain (AUC points) | +0.0219 | 0.0000 | +0.0219 |

By calendar structure: same block 1.0% of pairs, gain 0.0000; same year but a different block 13.0%, AUC 0.448 to 0.439, gain -0.0011; different years 86.0%, AUC 0.460 to 0.487, gain +0.0230.

**The teacher analogy.** Imagine a teacher who adds 5 marks to one whole class and subtracts 5 from another. Inside each class, the ranking of students is unchanged. But if you now rank students from both classes together, the order changes. The shift did not make the teacher better at judging students. It only moved the classes up or down relative to each other. Here the "classes" are the 21-day blocks and the "marks" are TimesFM's scores. A down day in 2022 now sits below an up day in 2024 because the shift in 2022 was lower, not because TimesFM said anything about those two days.

**Finding 2: what the shift tracks.** Over the 84 refit blocks, the shift equals the trailing up-rate minus TimesFM's trailing mean P(up) (correlation 0.9997). Test AUC of related signals (all known at the decision date; 1,755 rows):

| signal | test AUC |
|---|---|
| TimesFM as released | 0.459 |
| platt-6 | 0.481 |
| the shift alone (constant within a block) | 0.518 |
| trailing-252 up-rate, refreshed every 21 rows (no TimesFM) | 0.491 |
| trailing-252 up-rate, refreshed daily (no TimesFM) | 0.498 |
| trailing-252 mean TimesFM P(up) | 0.470 |
| TimesFM logit minus its own trailing-252 mean (21-row refresh; no labels) | 0.481 |
| same, refreshed daily | 0.482 |

**The no-label version.** Subtract TimesFM's own trailing average from its score, using no labels at all, and you get the same AUC as platt-6 (0.481; platt-6 minus this version is -0.0002 [-0.016, +0.017]). So the useful part of the shift is the "minus TimesFM's own average" part. The slow level of TimesFM's P(up) is anti-informative: its trailing mean has AUC 0.470 (reversed: 0.529; the sign was chosen after seeing the test, so this is descriptive only). Removing it helps. A base rate with no TimesFM at all (0.491-0.498) gets as high as platt-6 (0.481).

Other paired differences (platt-6 minus B): versus TimesFM as released +0.022 [+0.001, +0.046]; versus the trailing up-rate refreshed every 21 rows -0.010 [-0.052, +0.030]; refreshed daily -0.017 [-0.064, +0.028]; versus the shift alone -0.037 [-0.077, -0.0004].

**Finding 3: 2022 carries it.**

| year | rows | up-rate | AUC TimesFM as released | AUC platt-6 | change within year | mean shift |
|---|---|---|---|---|---|---|
| 2019 | 252 | 0.679 | 0.490 | 0.479 | -0.011 | -0.054 |
| 2020 | 253 | 0.632 | 0.377 | 0.363 | -0.014 | +0.153 |
| 2021 | 252 | 0.631 | 0.480 | 0.488 | +0.008 | +0.100 |
| 2022 | 251 | 0.458 | 0.392 | 0.383 | -0.010 | -0.508 |
| 2023 | 250 | 0.620 | 0.507 | 0.472 | -0.035 | +0.132 |
| 2024 | 252 | 0.643 | 0.506 | 0.539 | +0.033 | +0.285 |
| 2025 | 245 | 0.637 | 0.425 | 0.395 | -0.029 | -0.157 |

Robustness of the pooled gain to dropping a year: all years +0.022 (0.459 to 0.481); without 2022, -0.006 (0.455 to 0.449); without 2020, +0.025; without 2022 and 2024, -0.011.

**In plain words.**

* Inside a single year the layer makes the ranking worse in five of seven years (it helps only in 2021 and 2024).
* The pooled gain exists because the layer ranks different years against each other. 2022 was a down year (up-rate 0.458) with the lowest shift (-0.51). Remove 2022 and the +0.022 turns into -0.006.
* A base rate with no TimesFM is as good as the layer. The gain is not evidence that TimesFM's daily calls got better. Platt-6 is still below 0.5 (0.481).

**Tiny example.** After a long stretch of TimesFM saying "66% up", the shift is negative (-0.52 in January 2019, when the trailing mean P(up) was 0.66). That pushes all days of the next block down a little, whatever TimesFM says about each day.

Source: [TIMESFM_DRIFT.md](TIMESFM_DRIFT.md), sections 7.5-7.8

---

### 4.5 The VIX: five ways to use it (V1-V5)

*Pre-registered.* The exploratory by-regime table at the end is not.

**What was asked.** The team had a VIX study on its simple model. Does the VIX help the frozen TimesFM score? (The VIX is the market's "fear gauge": the implied volatility of S&P 500 options.) Settings were chosen on 2015-2018 and locked before the test, as in 4.1. The regime variable is the 1-year percentile rank of the VIX close, known at the close of each day.

**The five ways.**

| | What it does in plain words |
|---|---|
| V1 VIX-triggered recalibration | Refit the shift on the last 252 labels only when the VIX rank crosses a cut (0.9), at least 21 rows after the last refit. Twin without the VIX: refit every 63 rows. |
| V2 VIX-regime selection | Three experts (TimesFM with a shift, our simple model, always-up). Each day pick the one with the lowest Brier on past days of the same VIX regime (terciles). Twin: the same selection ignoring the regime. |
| V3 VIX-conditioned stacking | Logistic regression on TimesFM's score, the VIX rank and score times VIX rank, so the VIX can change how much the score is trusted. Twin: the same stack on the score alone. |
| V4 VIX removed from the input | Re-run TimesFM itself with the 14 other covariates and no ^VIX series. This is the only one that calls the model. The re-run reproduces the existing cache exactly (max difference 0). |
| V5 volatility-managed SPY | Hold less SPY when estimated variance is high. This is a risk use, not a direction forecast. |

As in 4.1, no configuration was eligible in any family, so each chosen config is "least bad".

**Levels (V1-V4).**

Tomorrow (n = 1,759):

| Method | Config | AUC | BA | Brier | Share predicted up |
|---|---|---|---|---|---|
| TimesFM-3 as released (with VIX input) | | 0.482 | 0.483 | 0.2589 | 0.49 |
| V1 VIX-triggered recalibration | recal-5 | 0.486 | 0.483 | 0.2610 | 0.42 |
| V2 VIX-regime selection | select-3 | 0.463 | 0.494 | 0.2482 | 0.97 |
| V3 VIX-conditioned stacking | stack-4 | 0.497 | 0.505 | 0.2479 | 0.39 |
| V4 TimesFM without ^VIX input | | 0.483 | 0.490 | 0.2571 | 0.49 |
| Our simple model | | 0.508 | 0.514 | 0.2491 | 0.25 |
| VIX-free twins (V1 / V2 / V3) | | 0.487 / 0.461 / 0.518 | 0.477 / 0.500 / 0.518 | | |

Next 5 days (n = 1,755):

| Method | Config | AUC | BA | Brier | Share predicted up |
|---|---|---|---|---|---|
| TimesFM-3 as released (with VIX input) | | 0.459 | 0.467 | 0.2612 | 0.54 |
| V1 VIX-triggered recalibration | recal-5 | 0.474 | 0.476 | 0.2801 | 0.41 |
| V2 VIX-regime selection | select-2 | 0.478 | 0.497 | 0.2426 | 0.66 |
| V3 VIX-conditioned stacking | stack-7 | 0.470 | 0.511 | 0.2453 | 0.57 |
| V4 TimesFM without ^VIX input | | 0.463 | 0.461 | 0.2583 | 0.54 |
| Our simple model | | 0.536 | 0.536 | 0.2390 | 0.48 |
| VIX-free twins (V1 / V2 / V3) | | 0.472 / 0.504 / 0.494 | 0.486 / 0.520 / 0.490 | | |

**Against TimesFM-3 as released and our simple model** (difference, 95% block-bootstrap CI, Holm p; 12 primary tests per horizon).

| h | Method | vs | dAUC [CI] | Holm p | dBA [CI] | Holm p |
|---|---|---|---|---|---|---|
| tomorrow | V1 | TimesFM | +0.005 [-0.001, +0.011] | 0.61 | +0.000 [-0.013, +0.013] | 1.0 |
| tomorrow | V2 | TimesFM | -0.019 [-0.052, +0.014] | 1.0 | +0.012 [-0.013, +0.036] | 1.0 |
| tomorrow | V3 | TimesFM | +0.016 [-0.030, +0.066] | 1.0 | +0.022 [-0.017, +0.063] | 1.0 |
| tomorrow | V1 | our model | -0.021 [-0.058, +0.015] | 1.0 | -0.031 [-0.059, -0.001] | 1.0 |
| tomorrow | V2 | our model | -0.045 [-0.084, -0.006] | 1.0 | -0.019 [-0.039, +0.004] | 1.0 |
| tomorrow | V3 | our model | -0.010 [-0.047, +0.030] | 1.0 | -0.009 [-0.039, +0.025] | 1.0 |
| next 5 days | V1 | TimesFM | +0.014 [-0.004, +0.035] | 0.76 | +0.009 [-0.016, +0.034] | 1.0 |
| next 5 days | V2 | TimesFM | +0.019 [-0.032, +0.073] | 1.0 | +0.031 [-0.015, +0.077] | 0.93 |
| next 5 days | V3 | TimesFM | +0.011 [-0.069, +0.090] | 1.0 | +0.044 [-0.016, +0.103] | 0.81 |
| next 5 days | V1 | our model | -0.062 [-0.118, -0.007] | 1.0 | -0.061 [-0.106, -0.018] | 1.0 |
| next 5 days | V2 | our model | -0.057 [-0.098, -0.017] | 1.0 | -0.039 [-0.072, -0.003] | 1.0 |
| next 5 days | V3 | our model | -0.065 [-0.124, -0.005] | 1.0 | -0.026 [-0.075, +0.027] | 1.0 |

**Is the VIX the reason? Each method minus its VIX-free twin** (Holm over 6 tests per horizon).

| h | Method | twin | dAUC [CI] | Holm p |
|---|---|---|---|---|
| tomorrow | V1 | scheduled refits every 63 rows | -0.001 [-0.009, +0.006] | 1.0 |
| tomorrow | V2 | regime-blind selection | +0.002 [-0.005, +0.009] | 1.0 |
| tomorrow | V3 | stack without VIX terms | -0.021 [-0.049, +0.010] | 1.0 |
| next 5 days | V1 | scheduled refits every 63 rows | +0.002 [-0.022, +0.025] | 1.0 |
| next 5 days | V2 | regime-blind selection | -0.026 [-0.056, +0.002] | 1.0 |
| next 5 days | V3 | stack without VIX terms | -0.024 [-0.056, +0.011] | 1.0 |

(The BA columns of this table are in the source; all Holm p are 1.0 except V3 next 5 days, 0.97.)

**What the layers did.** V2 for tomorrow never picked TimesFM: it chose always-up on 1,685 of 1,759 days and our simple model on 74. This is why its predictions are almost always "up" (97%) and its AUC is below 0.5. V3 for next 5 days had a negative slope on the score in 80% of its 83 refits (mean -0.22), as in the drift study.

**V4: removing the VIX from TimesFM's input.**

| Input | tomorrow AUC | tomorrow BA | next 5 days AUC | next 5 days BA |
|---|---|---|---|---|
| SPY + 15 covariates incl. ^VIX (official) | 0.482 | 0.483 | 0.459 | 0.467 |
| SPY + 14 covariates, no ^VIX | 0.483 | 0.490 | 0.463 | 0.461 |
| SPY + ^VIX only | 0.482 | 0.483 | 0.439 | 0.447 |
| SPY alone | 0.501 | 0.498 | 0.453 | 0.451 |

Primary (official minus no-VIX; positive = the VIX in the input helps; Holm over AUC and BA): tomorrow AUC -0.001 [-0.015, +0.012] (p 1.0), BA -0.008 [-0.024, +0.009] (p 1.0). Next 5 days AUC -0.003 [-0.020, +0.013] (p 0.62), BA +0.006 [-0.013, +0.026] (p 0.55). Secondary (SPY + ^VIX only minus SPY alone): tomorrow AUC -0.018 [-0.038, -0.004], i.e. the VIX alone was slightly worse than no covariate at all. It is not part of the win rule.

**V5: risk check (secondary).** Weight = min(cap, c / estimated variance), decided at the close and held for the next day. Here c scales the managed return to the buy-and-hold volatility on earlier data. Caps were chosen on 2015-2018. Three variance signals: TimesFM's range width (q90-q10 for tomorrow, squared), the VIX, and 20-day realised variance (rv20). Test 2019-2025, 5 bps cost per unit of turnover (bps = hundredths of a percent).

| Strategy | Sharpe | Annual return | Annual volatility | Max drawdown | Sharpe minus buy-and-hold [CI] |
|---|---|---|---|---|---|
| Buy-and-hold SPY | 0.95 | 17.5% | 18.9% | -32.1% | |
| TimesFM range width | 0.60 | 6.5% | 11.8% | -15.1% | -0.35 [-0.90, +0.29] |
| VIX | 0.96 | 10.4% | 10.9% | -15.9% | +0.01 [-0.45, +0.50] |
| 20-day realised variance | 1.04 | 13.0% | 12.5% | -13.8% | +0.09 [-0.40, +0.65] |

At 0 bps: TimesFM width 0.76, VIX 1.05, rv20 1.08, buy-and-hold 0.95 (all intervals of the difference include 0; Holm p 0.99 for all three). Direct comparison at 5 bps: TimesFM width minus VIX -0.37 [-0.66, -0.00]; TimesFM width minus rv20 -0.44 [-0.71, -0.15]; VIX minus rv20 -0.08 [-0.36, +0.19].

**Exploratory (after the test): TimesFM by VIX regime.** AUC in terciles of the VIX level (cuts 14.5 and 20.4, from pre-2019 data).

| h | Model | low VIX | mid VIX | high VIX |
|---|---|---|---|---|
| tomorrow | TimesFM as released | 0.482 | 0.468 | 0.497 |
| tomorrow | TimesFM without VIX input | 0.499 | 0.466 | 0.496 |
| next 5 days | TimesFM as released | 0.455 | 0.463 | 0.460 |
| next 5 days | TimesFM without VIX input | 0.433 | 0.471 | 0.469 |

**In plain words.**

* The VIX does not help TimesFM. No V1-V3 method beats TimesFM-3 as released after Holm (smallest adjusted p: 0.61 for AUC, 0.81 for BA), so none "helps" under the pre-registered rule. Several are clearly worse than our simple model.
* The VIX-free twins do as well or better than the VIX versions. The VIX-free stack for tomorrow has AUC 0.518 against 0.497 with the VIX terms (not significant). The VIX is not what makes any layer work, because none works.
* Taking the VIX out of TimesFM's input changes almost nothing (AUC -0.001 and -0.003, intervals about +/-0.015).
* As a risk signal, TimesFM's range width is the weakest of the three (Sharpe 0.60 against 0.96 for the VIX and 1.04 for rv20). None beats buy-and-hold in Sharpe significantly. All three cut the maximum drawdown from -32% to about -14% to -16%, at the cost of return. This does not change the direction verdict.
* TimesFM as released is below 0.5 in every VIX regime at both horizons: there is no regime where it works.
* Our simple model's weakness in high VIX at next 5 days (0.489 in the team's table) is not reproduced with our terciles (0.569). The result depends on where the VIX cuts are. We could not recover the team's cuts, so the two regime tables are not comparable.

**Tiny example.** In V2, the last 300 high-VIX days gave Brier 0.26 (TimesFM), 0.25 (our simple model), 0.25 (always-up), with our model slightly lowest. Today is a high-VIX day, so our model's prediction is used, not TimesFM's. A worked real case: on 2020-03-09 (VIX 54.5) V2 chose our simple model, predicted down, and the next day was up.

Source: [TIMESFM_VIX.md](TIMESFM_VIX.md), sections 1.1-1.7 and 2

---

### 4.6 The VIX on top of the drift layer (follow-up D1-D4)

*Exploratory.* It was asked after the TimesFM, drift and VIX test results were all known, and the drift layer itself was picked by a rule set after its own test. It has its own hash-locked pre-registration and nothing in it was tuned, but it is not a clean out-of-sample check.

**What was asked.** The slides report "TimesFM + drift layer" (D0: stack-4 for tomorrow, platt-6 for next 5 days). Does the VIX improve that layer? Same four ideas, each changing D0 only through the VIX. All settings (cut 0.9, minimum gap 21, split, lookback) were inherited from 4.5; nothing was selected.

| | What it does |
|---|---|
| D1 VIX-triggered refit | Refit the layer when the VIX rank crosses 0.9, instead of once (tomorrow) or every 21 rows (next 5 days). |
| D2 VIX-regime selection | Pick between D0, our simple model and always-up by Brier in the same VIX regime. |
| D3 VIX terms in the layer | Add the VIX rank and score times rank to the layer. |
| D4 VIX removed from the input | Run D0 on the forecasts made without ^VIX (already cached, so no new inference). |

**Results** (1,759 rows tomorrow, 1,755 next 5 days).

| method | tomorrow AUC | tomorrow BA | next 5 days AUC | next 5 days BA |
|---|---|---|---|---|
| D0 TimesFM + drift layer | 0.524 | 0.537 | 0.481 | 0.487 |
| D1 VIX-triggered refit | 0.521 | 0.521 | 0.474 | 0.475 |
| D2 VIX-regime selection | 0.463 | 0.494 | 0.486 | 0.507 |
| D3 VIX terms in the layer | 0.514 | 0.511 | 0.476 | 0.491 |
| D4 drift layer, VIX removed from input | 0.530 | 0.531 | 0.479 | 0.485 |
| regime-blind selection (D2 twin) | 0.461 | 0.500 | 0.504 | 0.520 |
| our simple model | 0.508 | 0.514 | 0.536 | 0.536 |

Primary family (first minus second; positive = the VIX variant is better; for D4 it is D0 minus D4, so positive = the VIX in the input helps). Holm over 8 tests per horizon.

| h | comparison | dAUC [95% CI] | Holm p | dBA [95% CI] | Holm p |
|---|---|---|---|---|---|
| tomorrow | D1 - D0 | -0.004 [-0.014, +0.007] | 1.00 | -0.015 [-0.032, +0.001] | 1.00 |
| tomorrow | D2 - D0 | -0.061 [-0.104, -0.020] | 1.00 | -0.042 [-0.067, -0.018] | 1.00 |
| tomorrow | D3 - D0 | -0.011 [-0.030, +0.009] | 1.00 | -0.026 [-0.047, -0.005] | 1.00 |
| tomorrow | D0 - D4 | -0.005 [-0.016, +0.005] | 1.00 | +0.005 [-0.010, +0.022] | 1.00 |
| next 5 days | D1 - D0 | -0.008 [-0.033, +0.017] | 1.00 | -0.011 [-0.035, +0.011] | 1.00 |
| next 5 days | D2 - D0 | +0.005 [-0.049, +0.058] | 1.00 | +0.021 [-0.025, +0.066] | 1.00 |
| next 5 days | D3 - D0 | -0.005 [-0.025, +0.012] | 1.00 | +0.004 [-0.018, +0.026] | 1.00 |
| next 5 days | D0 - D4 | +0.002 [-0.011, +0.015] | 1.00 | +0.002 [-0.021, +0.022] | 1.00 |

Isolating family (D2 minus the same selection ignoring the VIX regime): tomorrow dAUC +0.002 [-0.005, +0.009] (Holm p 0.69), dBA -0.006 [-0.014, +0.003] (0.91); next 5 days dAUC -0.018 [-0.045, +0.008] (1.00), dBA -0.013 [-0.036, +0.010] (1.00).

Against our simple model: no layer is significantly above it at either horizon (Holm p = 1.00 for AUC). For tomorrow D0 is +0.017 AUC above it, CI [-0.023, +0.059]. For next 5 days every TimesFM layer, with or without the VIX, is below it (D0 -0.055 AUC, CI [-0.108, -0.000]).

Diagnostics: D1 refit 20 times at both horizons over seven years. D2 for tomorrow chose always-up on 1,685 of 1,759 days and our simple model on 74 (D0 on none), so its AUC is mostly that of a near-constant score. For next 5 days it chose our model on 841 days, always-up on 840, D0 on 74. On the 2015-2018 validation years (information only), D1 for next 5 days was slightly above D0 in both folds (+0.013 and +0.001), and the test reversed the sign (-0.008).

**In plain words.**

* Nothing helps. No VIX variant is significantly better than D0 on AUC or BA at either horizon (all Holm p = 1.00).
* The layer does not get better with the VIX, and it does not get worse without it: D4 scores as well as D0 (tomorrow AUC 0.530 against 0.524; next 5 days 0.479 against 0.481).
* The small gains seen, for example D2 for next 5 days (AUC +0.005, BA +0.021), are far inside the noise. The same selection without the VIX is as good or better.
* Intervals are wide (AUC half-widths about 0.01 to 0.05), so small effects cannot be ruled out.

**Tiny example.** D1 asks: "when the VIX jumps into a fear state, should we refit the layer?" For the monthly shift, the answer in the data was no. Refitting at VIX flips (20 times in seven years) scored AUC 0.474 against 0.481 for refitting every 21 days.

Source: [TIMESFM_VIX.md](TIMESFM_VIX.md), section "Follow-up: the VIX on top of the drift layer"

---

### 4.7 Checks, caveats and limits

**Checked.**

* Four drift families and three VIX uses, each with a small grid chosen on two folds and tested once on the exact TimesFM test rows. Every comparison uses block bootstrap and Holm.
* Purging (only labels already known at the decision date) is asserted in every fit. The 2019-2025 rows match the main TimesFM study (asserted). No score after 2018 was loaded in the selection runs.
* Order of events is on record (UTC timestamps; the test refuses to run if the choices-file hash differs). Drift: choices written 01:40:13, test started 01:40:25. VIX: choices written 04:08:34, test started 04:08:40. Follow-up: choices written 06:13:26, test started 06:13:32.
* V4 reproduction: the official run re-done on 64 random dates (and the univariate run on 16) equals the existing cache exactly. In the follow-up, D0 reproduced the drift study's test frames (probabilities to 1e-9, AUC to 1e-5).

**Not checked.**

* Other TimesFM variants (`price`, `ret`, longer contexts), other grid points, other VIX features (VIX change, term structure), other regime cuts than 0.8 and 0.9, and finer grids. The grids were small and fixed in advance.
* The team's third selection fold (2013-14); scores before 2013; fine-tuning TimesFM (out of scope by design).
* Other adaptive models on top of the score (GBDT, online SGD, regime models); trading costs beyond 0 and 5 bps; leverage limits; taxes; data after 2025.
* Why the range width carries some rank information for tomorrow, and whether it lasts. This is a single exploratory check.
* Power: with about 1,750 overlapping daily rows, AUC differences of 0.02 cannot be told from noise (the intervals are 0.03-0.15 wide). So "no significant difference" does not prove "no effect".

**Caveats.**

* The test period is not a clean hold-out for these questions. TimesFM's 2019-2025 results (AUC 0.482 tomorrow, 0.459 next 5 days) and our simple model's were already known, as was the fact that the static score did not work. The pre-registrations lock the configurations before their own test metrics existed, but they cannot undo that knowledge.
* Possible pretraining leakage: TimesFM-3 may have seen SPY's public history. This affects every method alike.
* Selection on two folds with an empty eligible set is weak evidence about which configuration is best. The test numbers for the chosen configurations are not "the best each idea can do".
* The V2 TimesFM expert is the walk-forward shifted score, not the once-fitted static frame. Its test AUC is within 0.001 of the static one (0.4822 against 0.4819 tomorrow; 0.4597 against 0.4592 next 5 days), so this does not drive the result.
* V4 changes the model's input, so the no-VIX forecasts are a different series. It shows what this covariate does inside TimesFM, not whether the VIX is informative in general.
* The score approximates the project's label (open of t+1 to close of t+h); the overnight gap is not modelled.
* Everything in 4.3, 4.4 and 4.6 is exploratory. The mechanisms are hypotheses consistent with the numbers, not tested claims.
* **Neither layer shows that TimesFM's direction forecast is informative.** The tomorrow layer ignores the direction. The next-5-days gain is matched by a rule with no labels and nothing from TimesFM beyond its own average.

**How to re-run.** From `timesfm3_experiment/`: `PYTHONDONTWRITEBYTECODE=1 python timesfm_drift_study.py report` rebuilds the drift tables, and `timesfm_vix_study.py` and `timesfm_vixdrift_study.py` have the same `report` command. The `select` and `test` steps refuse to run twice. Exact script names and flags for the VIX study are in the reproduce section of its file.

Source: [TIMESFM_DRIFT.md](TIMESFM_DRIFT.md), sections 3-4 and 6; [TIMESFM_VIX.md](TIMESFM_VIX.md), sections 3-4 and the follow-up

---

## 5. Is the model itself the problem?

**Short answer.** We could not show that the neural network, the built-in trend line, or the transformer design is the cause of TimesFM-3's below-0.5 AUC. Every part we pulled apart, every simple non-AI forecaster, and two other pretrained models (Chronos-2, Timestral-209M) all land between about 0.45 and 0.51, and no difference between them is clearly bigger than noise. The one clear pattern is that whether a model "bets on a turn" or "follows the trend" depends on the kind of series it is shown, not on the model.

**Status of this section.** The root-cause tests (5.1 to 5.4) and the Chronos comparison (5.5 to 5.8) were all run after the 2019-2025 test result was known, so they are **exploratory**: not pre-registered, and not corrected for the number of looks. The Timestral test itself (5.9) was **pre-registered** (rules locked before any 2019+ forecast); only its per-year look is exploratory.

A few words used below:

- **Transformer.** The kind of neural network inside TimesFM-3 (and Chronos-2, and Timestral). It reads the whole window of past values at once and outputs a forecast.
- **Detrending / RevIN.** Before the network sees the data, TimesFM-3 can subtract a straight line fitted through the last 256 days (detrending) and then rescales the window to mean 0 and spread 1 (RevIN, "reversible instance normalisation"). After the network answers, both steps are undone.
- **Random walk with drift.** "Tomorrow looks like today, plus the average daily move of the past." The simplest forecaster there is.
- **AR(5).** A small linear model: tomorrow's return is a weighted sum of the last 5 returns.
- **Spearman correlation.** How well two lists agree in ranking. +1 = same order, 0 = unrelated, -1 = opposite order.
- **Quantile.** The value below which a given share of the forecast lies. TimesFM-3 outputs 9 of them (10% ... 90%).
- **Bootstrap interval.** A 95% range that shows how much a number could move by luck. If it contains 0 (for a difference) or 0.5 (for an AUC), we cannot call the result real.

---

### 5.1 Inside TimesFM: the neural network's part vs the built-in trend line

**What was asked.** TimesFM-3 as released scores AUC 0.459 (next 5 days) and 0.482 (tomorrow). Is that because of the network, or because of the straight line that the model removes and adds back?

**How it was done.** The team re-ran the official forecast for all 1,759 test days with hooks on the model's own code and stored what the network said and what the line added. The re-run matched the official forecasts exactly (max difference 0.0). Then:

On a day when detrending is applied (40.5% of days, 712 of 1,759), the model draws a line through the 256-day window, shows the network the series *minus the line*, and adds the line back at the end. So, in log-price units:

`official median change = (network's own call) + (days ahead x line slope per day)`

This split holds on every test day (max error 5e-6). On days without detrending, the second term is 0.

Three scores were then computed with the same read-out as the official one:

- **Official**: the full forecast.
- **Transformer part only**: P(up) from the network's quantiles compared with today's residual (today's distance from the line).
- **Detrending-line slope only**: the line's slope plus the network's spread, but none of the network's own drift.

**Tiny example.** Today's log close is 6.000. The line passes through 5.980 today with slope +0.001 per day. The network sees today's residual as +0.020 and forecasts +0.015 at day 5 (a pull back of 0.005). The official forecast at day 5 is 5.980 + 0.005 + 0.015 = 6.000, a change of 0. That is the network's -0.005 plus the slope's +0.005. The "transformer part" says down; the "line slope part" says up.

**Table 5.1a. AUC at next 5 days, pooled and per year (0.5 = coin flip)**

| Forecaster | Pooled | 95% interval | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 |
|---|---|---|---|---|---|---|---|---|---|
| TimesFM-3 as released | 0.459 | 0.412 to 0.509 | 0.490 | 0.377 | 0.480 | 0.392 | 0.507 | 0.506 | 0.425 |
| Transformer part only | 0.480 | 0.434 to 0.526 | 0.488 | 0.382 | 0.533 | 0.405 | 0.553 | 0.541 | 0.461 |
| Detrending-line slope only | 0.470 | 0.431 to 0.514 | 0.521 | 0.458 | 0.396 | 0.459 | 0.370 | 0.352 | 0.380 |
| No model: minus today's z-score in the window | 0.473 | 0.426 to 0.522 | 0.651 | 0.538 | 0.588 | 0.574 | 0.427 | 0.535 | 0.482 |

**Table 5.1b. Same at tomorrow**

| Forecaster | Pooled | 95% interval | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 |
|---|---|---|---|---|---|---|---|---|---|
| TimesFM-3 as released | 0.482 | 0.454 to 0.509 | 0.467 | 0.466 | 0.480 | 0.516 | 0.505 | 0.421 | 0.512 |
| Transformer part only | 0.487 | 0.461 to 0.513 | 0.460 | 0.461 | 0.495 | 0.525 | 0.520 | 0.436 | 0.505 |
| Detrending-line slope only | 0.488 | 0.467 to 0.511 | 0.499 | 0.513 | 0.433 | 0.489 | 0.466 | 0.436 | 0.512 |
| No model: minus today's z-score in the window | 0.509 | 0.482 to 0.534 | 0.574 | 0.491 | 0.563 | 0.555 | 0.474 | 0.551 | 0.547 |

(The "no model" row simply scores "the further today is above its 256-day average, the lower P(up)". It needs no forecaster at all.)

**In plain words.**

- Every pooled number is between 0.46 and 0.51, and every interval contains 0.5.
- TimesFM-3 as released is the lowest pooled number, but it is not clearly below its own network part (+0.021 for network minus official, interval -0.007 to +0.047) or its line-slope part (+0.011, interval -0.031 to +0.052).
- Years tell more. At 5 days, 2020 and 2022 are low for the network part (0.382, 0.405). 2025 is low for the line slope (0.380) but not for the network part (0.461).
- At tomorrow, nothing separates the parts (0.482, 0.487, 0.488).
- The intervals are about +/-0.045 wide at 5 days, so a true gap of 0.02 to 0.03 between parts can be neither detected nor ruled out.

Source: [TIMESFM_ROOT_CAUSE.md](TIMESFM_ROOT_CAUSE.md), sections 1 and 2 (exploratory)

---

### 5.2 Does the detrending step matter?

**What was asked.** Is the detrending/RevIN step adding a bias? Does turning it off or always on change the result?

**How it was done.** Two cuts. (1) Split the test days into days where the model did apply detrending and days where it did not (it applies it only when the line fits the window well). (2) Compare the official setting against "detrending always off" and "always on" runs that were cached earlier.

**Table 5.2a. Detrended vs not-detrended days (AUC)**

| Horizon | Subset | Days | Official | Transformer part | Official 2020 | Official 2022 | Official 2025 |
|---|---|---|---|---|---|---|---|
| next 5 days | detrending applied | 712 | 0.467 | 0.475 | 0.360 (n=46) | 0.463 (n=46) | 0.527 (n=60) |
| next 5 days | not applied | 1,043 | 0.486 | 0.486 (same) | 0.392 (n=207) | 0.388 (n=205) | 0.511 (n=185) |
| tomorrow | detrending applied | 712 | 0.457 | 0.469 | 0.429 | 0.577 | 0.270 |
| tomorrow | not applied | 1,047 | 0.502 | 0.502 (same) | 0.458 | 0.510 | 0.549 |

**Table 5.2b. Detrending off / official / always on (next 5 days, AUC)**

| Variant | Pooled | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 |
|---|---|---|---|---|---|---|---|---|
| Official (detrend when the fit is good) | 0.459 | 0.490 | 0.377 | 0.480 | 0.392 | 0.507 | 0.506 | 0.425 |
| Detrending off | 0.460 | 0.404 | 0.365 | 0.449 | 0.435 | 0.582 | 0.428 | 0.467 |
| Detrending always on | 0.478 | 0.436 | 0.365 | 0.519 | 0.459 | 0.525 | 0.518 | 0.430 |

**What each part does (median over days, next 5 days).** On detrended days the line's move (0.0048 in log units) is bigger than the network's own move (0.0029), and the line says "up" on 98.7% of those days, because 2019-2025 was a bull market. So the official forecast says "up" on 96.3% of detrended days, against 61.9% for the network alone. The network itself pulls toward the window average: for each 1 sigma that today sits above the average, it lowers its 5-day forecast by 0.09 to 0.18 sigma. (These are plain least-squares slopes that a few extreme days could drive: read them as direction, not size.)

**RevIN.** Its mean and spread are exactly those of the window the network saw (max difference 1e-6). Because the same two numbers map the network's output back, they cancel in the P(up) ranking (checked to 7e-16). So RevIN cannot add a bias of its own to the ranking.

**In plain words.**

- On the 1,043 days with no detrending, the forecast **is** the network's output, and 2020 and 2022 are already 0.392 and 0.388. So those two years are not caused by the detrending.
- Switching detrending off leaves the pooled AUC unchanged (0.460 vs 0.459). Always on is 0.478 (+0.019, interval -0.008 to +0.047).
- Single years move a lot (2019: 0.404 off, 0.490 official). The small subsets (46 or 60 days) have intervals far wider than the gaps shown.

**Tiny example.** A bull-market year: the line slopes up, so the line part says "up" nearly every day. Since SPY went up on most days, that looks fine on average but cannot rank a good day above a bad one. That is why the line part's AUC is not above 0.5.

Source: [TIMESFM_ROOT_CAUSE.md](TIMESFM_ROOT_CAUSE.md), sections 2.3 and 2.4 (exploratory)

---

### 5.3 Simple non-AI forecasters through the same pipeline

**What was asked.** If a trivial forecaster with no neural network gets the same score, then the score says little about the transformer.

**How it was done.** Seven forecasters, each using only the last 256 log closes. Each forecasts a mean path for 5 steps, adds a normal band from its own past errors, and goes through the identical read-out (quantiles to P(up) to AUC). The AR and ETS models are the team's own small implementations (`statsmodels` is not installed), so band widths are approximations; only ranking matters for AUC.

| Forecaster | What it does |
|---|---|
| Random walk + drift | Continue today's price at the average daily move of the last 256 days |
| Line slope from today's close | Continue at the slope of the 256-day line, anchored at today |
| Whole line extrapolated | Forecast = the line's value at day t+h (a price above the line is expected to come back down) |
| AR(5) on returns | Least-squares AR on daily returns, iterated |
| AR(1) on log-price | Mean-reverts to the window mean |
| Line + AR(1) on the residual | "Detrend, then a simple model on what is left" |
| ETS damped trend | Holt trend with damping on log price |

**Table 5.3. AUC of each forecaster (next 5 days; 95% interval for the pooled value)**

| Forecaster | Pooled | 95% interval | 2020 | 2022 | 2025 |
|---|---|---|---|---|---|
| TimesFM-3 as released | 0.459 | 0.412 to 0.509 | 0.377 | 0.392 | 0.425 |
| Random walk + drift (256 d) | 0.496 | 0.452 to 0.545 | 0.419 | 0.391 | 0.311 |
| Line slope from today's close | 0.490 | 0.445 to 0.540 | 0.431 | 0.441 | 0.353 |
| Whole line extrapolated | 0.505 | 0.454 to 0.554 | 0.523 | 0.529 | 0.485 |
| AR(5) on returns | 0.485 | 0.445 to 0.532 | 0.401 | 0.394 | 0.495 |
| AR(1) on log-price | 0.474 | 0.427 to 0.518 | 0.474 | 0.572 | 0.440 |
| Line + AR(1) on the residual | 0.493 | 0.443 to 0.549 | 0.522 | 0.497 | 0.427 |
| ETS damped trend | 0.505 | 0.477 to 0.534 | 0.497 | 0.475 | 0.502 |

Paired difference to TimesFM-3 as released at 5 days (simple forecaster minus TimesFM-3): random walk +0.037 (-0.016 to +0.092), line slope +0.031, whole line +0.046, AR(5) +0.026, AR(1) +0.015, line + AR(1) +0.034, ETS +0.045. **All intervals include 0.** All pooled intervals include 0.5.

At tomorrow the seven score 0.484 to 0.523 pooled (TimesFM-3 as released 0.482). Two that bet on a return to the fitted line, "whole line extrapolated" (0.523) and "line + AR(1)" (0.513), are significantly *above* TimesFM-3 (+0.041, interval 0.009 to 0.070; and +0.031, 0.004 to 0.059). But neither is significantly above 0.5 itself and neither was chosen in advance, so we do not read more into them.

Plain past-return rules with no model at all behave the same way: at 5 days, the 60-day return as a score gets 0.331 in 2022, and the 255-day return gets 0.354 in 2025.

**In plain words.**

- No simple forecaster does clearly better than TimesFM-3, and none does clearly better than chance.
- Random walk with drift and AR(5) are as low as the network in 2020 and 2022 (0.419 / 0.391 and 0.401 / 0.394).
- The drift-type forecasters are low in 2025 (0.311 to 0.353). ETS damped trend is not low in any year (0.475 to 0.502 in 2020/2022/2025; 0.48 to 0.53 across all years).

**Tiny example.** "Random walk with drift" says "up" whenever SPY rose on average over the past year. In 2022 (a down year after a long rise) that is wrong most of the time, and so is TimesFM-3.

Source: [TIMESFM_ROOT_CAUSE.md](TIMESFM_ROOT_CAUSE.md), section 3 (exploratory)

---

### 5.4 Putting it together: what was found and what was not

| Question | Answer from the tests |
|---|---|
| Is the pooled shortfall caused by the transformer? | Not shown. The network part alone is 0.480 (5 days) and 0.487 (tomorrow); both intervals contain 0.5 and contain the official value. |
| Is it caused by the pre/post-processing (detrending)? | Not shown either. The slope part alone is 0.470. Detrending off gives the same pooled AUC (0.460). |
| Where is the shortfall concentrated? | 2020 and 2022 at 5 days: in the network's output (0.382, 0.405; also 0.392, 0.388 on days with no detrending). In 2025 the line slope is the weaker part (0.380 vs 0.461). |
| Do simple forecasters show the same? | Yes in 2020 and 2022 (random walk with drift 0.419 / 0.391, AR(5) 0.401 / 0.394) and in 2025 for the drift-type ones (0.311 to 0.353). Not for ETS damped trend. Pooled, none is separable from TimesFM-3 or from chance. |
| So is it the transformer? | **Partly**: in 2020 and 2022 the low score is in the network's output rather than the line. **But** a one-line extrapolator gets the same low score in the same years. The evidence points to those years being hard for any forecaster that carries the past move forward, not to a defect of the transformer. |

**Checked.**

- The instrumented run reproduces the official quantiles exactly; the split `official = network + line` holds on every day.
- All pooled AUCs (network part, slope part, all simple forecasters) are between 0.46 and 0.51; all intervals contain 0.5.
- On days without detrending, 2020 and 2022 are already low, so they are not a detrending effect.
- RevIN's mean and spread cancel in the P(up) ranking.

**Not found or not verified.**

- No part is shown to be significantly below 0.5 when pooled. The yearly lows (about 0.38 to 0.40 in 2020 and 2022, about 250 days each with overlapping 5-day labels) were picked after seeing the test and are not corrected for the number of years and variants examined.
- Why the network is low in 2020 and 2022 (attention, layers, pretraining data) was not tested. No ablations were run, and the pretraining data are not known.
- Other context lengths, other input variants or other frozen models were not tested here beyond earlier reports.
- The "line slope is poor in 2023-2025" finding (0.370, 0.352, 0.380) is descriptive only.
- The test is too small to detect AUC differences below about 0.04 to 0.05.

**Note on intervals.** The root-cause study uses its own moving-block bootstrap, so its intervals differ slightly from the team's earlier ones for the same numbers (the source gives one example for the official 5-day result: -0.088 to +0.009 here vs +0.010 before; the quantity it refers to is not spelled out).

**Reading (not tested):** Two pretrained models with opposite habits (TimesFM-3 bets on a turn; Timestral follows the trend, see 5.9) both land at 0.46 to 0.50 and both are low in similar years. That fits "SPY direction is close to unpredictable from past prices, and extrapolators lose in reversal years" better than "one architecture is broken". No experiment separated these two explanations.

Source: [TIMESFM_ROOT_CAUSE.md](TIMESFM_ROOT_CAUSE.md), sections 4 and 5 (exploratory)

---

### 5.5 TimesFM-3 vs Chronos-2: setup differences and head-to-head

**What was asked.** A teammate ran Amazon's Chronos-2 on the same task. Does one of the two models predict direction better?

**How it was done.** Cached predictions only (no model call). Same 1,759 (tomorrow) and 1,755 (next 5 days) test days, identical labels (0 mismatches on 46 checked prediction frames). **Exploratory**: made after both studies had opened the test period. 48 paired-bootstrap comparisons in all (70 with section 5.7), uncorrected for multiplicity, so expect two or three intervals to exclude 0 by chance.

**The two setups differ in many ways at once.**

| Item | TimesFM-3 | Chronos-2 (teammate's branch `origin/chronos`) |
|---|---|---|
| Model | `google/timesfm-3.0-pytorch`, 330,710,976 parameters, 20 layers | `amazon/chronos-2`, 120M parameters |
| Input series | log Close of SPY (price levels) | Return series g = log(Close[t] / Open[t-h+1]); different series per horizon |
| Covariates (extra series shown to the model) | 15 log-price series (QQQ, IWM, sector ETFs, TLT, IEF, GLD, VIX) | Tomorrow: `joint` = returns of SPY, QQQ, IWM, TLT, GLD together + log VIX. Next 5 days: `core` = SPY returns + 23 engineered features |
| Context (past days shown) | 256 | 512 (tomorrow), 256 (next 5 days) |
| Quantiles output | 9 | 21 |
| Reference point for "up" | Today's close | Exact label return (built so it matches) |
| How the config was chosen | Frozen shortlist, `multi` 256 | Fallback choice: no configuration met its own eligibility rule |

The label means "Close[t+h] above Open[t+1]", while TimesFM compares with today's close. They differ on 20.3% of rows at tomorrow and 7.7% at next 5 days. Scoring TimesFM against the plain close-to-close label changes its test AUC by only +0.010 (tomorrow) and +0.015 (5 days), so this does not explain the sub-0.5 AUC.

**Table 5.5a. Test AUC 2019-2025 (difference = TimesFM-3 minus Chronos-2)**

| Horizon | Days | TimesFM-3 (`multi` 256) | Chronos-2 chosen | Difference [95% CI] | Chronos-2 `uni` L256 (no covariates) | Difference [95% CI] |
|---|---|---|---|---|---|---|
| tomorrow | 1,759 | 0.4819 | 0.4765 (`joint` 512) | +0.0053 [-0.0332, +0.0431] | 0.4774 | +0.0045 [-0.0335, +0.0406] |
| next 5 days | 1,755 | 0.4592 | 0.4786 (`core` 256) | -0.0195 [-0.0868, +0.0443] | 0.4808 | -0.0216 [-0.0823, +0.0334] |

Across Chronos-2's own test configurations (11 at tomorrow, 5 at next 5 days; a post-hoc look, no intervals), AUC ranges from 0.464 to 0.488 at tomorrow and 0.479 to 0.499 at next 5 days. TimesFM-3 sits inside that spread at tomorrow and 0.02 to 0.04 below every Chronos-2 configuration at next 5 days, yet the interval for the chosen one still contains 0.

**Table 5.5c. Chronos-2's own test configurations against TimesFM-3 as released (post-test, descriptive, no intervals)**

| Horizon | Chronos-2 AUC range over its 11 (tomorrow) or 5 (next 5 days) test configurations | TimesFM-3 minus each |
|---|---|---|
| tomorrow | 0.464 (`uni` 2048) to 0.488 (`joint` 256) | -0.006 to +0.018 |
| next 5 days | 0.479 (`core` 256) to 0.499 (`uni` 1024) | -0.040 to -0.019 |

**In plain words.**
- At tomorrow, TimesFM-3 sits inside the spread of Chronos-2's own configurations.
- At next 5 days it is below every Chronos-2 configuration that has a test cache, by 0.02 to 0.04. Still, the interval for the chosen configuration (Table 5.5a) includes 0.
- The per-configuration values are in `results/timesfm_vs_chronos_chronos_grid_test.csv`.

Status: exploratory (post-test).

Source: [TIMESFM_VS_CHRONOS.md](TIMESFM_VS_CHRONOS.md), Table 2b

**Table 5.5b. AUC by test year, TimesFM-3 / Chronos-2 chosen**

| Year | Tomorrow TimesFM-3 | Tomorrow Chronos-2 | Difference [95% CI] | 5 days TimesFM-3 | 5 days Chronos-2 | Difference [95% CI] |
|---|---|---|---|---|---|---|
| 2019 | 0.467 | 0.449 | +0.018 [-0.086, +0.134] | 0.490 | 0.451 | +0.040 [-0.180, +0.248] |
| 2020 | 0.466 | 0.516 | -0.051 [-0.178, +0.081] | 0.377 | 0.453 | -0.076 [-0.288, +0.132] |
| 2021 | 0.480 | 0.391 | +0.088 [-0.012, +0.162] | 0.480 | 0.344 | +0.136 [-0.042, +0.277] |
| 2022 | 0.516 | 0.419 | **+0.096 [+0.006, +0.188]** | 0.392 | 0.438 | -0.046 [-0.227, +0.165] |
| 2023 | 0.505 | 0.464 | +0.040 [-0.071, +0.150] | 0.507 | 0.523 | -0.016 [-0.241, +0.189] |
| 2024 | 0.421 | 0.460 | -0.039 [-0.147, +0.038] | 0.506 | 0.429 | +0.078 [-0.019, +0.199] |
| 2025 | 0.512 | 0.482 | +0.031 [-0.098, +0.131] | 0.425 | 0.395 | +0.029 [-0.164, +0.240] |

Leaving one year out of the pooled next-5-days difference: without 2019 -0.019, 2020 -0.013, 2021 -0.042, **2022 +0.014**, 2023 -0.013, 2024 -0.033, 2025 -0.023.

**Like-for-like cut on the 2013-2018 selection folds (descriptive).** These are the folds both studies used to pick settings, so levels are optimistic.

| Horizon | TimesFM-3 `price` 256 | TimesFM-3 `ret` 256 | TimesFM-3 `multi` 256 | Chronos-2 `uni` L256 | Chronos-2 chosen |
|---|---|---|---|---|---|
| tomorrow | 0.496 | 0.459 | 0.497 | 0.487 | 0.509 |
| next 5 days | 0.544 | 0.482 | 0.548 | 0.499 | 0.500 |

On these folds TimesFM-3 on price levels was ahead of Chronos-2 `uni` at 5 days by +0.045 [-0.009, +0.117] (not significant), and level at tomorrow (+0.009 [-0.031, +0.060]). Then on the real test the 5-day order reversed (0.459 vs 0.479). TimesFM-3's `multi` fell from 0.548 to 0.459, a 0.09 drop, while Chronos-2 moved from 0.500 to 0.479.

**In plain words.**

- No real difference in direction skill: +0.005 [-0.033, +0.043] at tomorrow, -0.019 [-0.087, +0.044] at next 5 days. Both models sit at or just below 0.5.
- The sign of the difference flips from year to year. Only 1 of the 14 per-year differences excludes 0 (tomorrow, 2022), about what chance gives over 14 uncorrected intervals.
- TimesFM-3's 5-day weakness is not one bad year: removing 2022 is the only exclusion that turns the gap positive, and removing 2021 (when Chronos-2 was at 0.344) makes it larger.
- With seven differences between the setups, no cause of any gap can be named from these runs.

**Tiny example.** An AUC of 0.482 vs 0.477 means that out of 100 (up-day, down-day) pairs, one model ranks 48.2 correctly and the other 47.7. That is half a point on 1,700 days, far inside the noise.

Source: [TIMESFM_VS_CHRONOS.md](TIMESFM_VS_CHRONOS.md), sections 1 to 3 (exploratory)

---

### 5.6 Do they make the same bets?

**What was asked.** Even if the AUCs match, do the two models rank days the same way? And what does each model's daily score follow?

**How it was done.** Spearman correlation between the two models' daily scores on test days, and between each score and trailing quantities (past returns, past volatility, the model's own forecast width and median). **Exploratory.**

**Table 5.6a. Agreement of the two daily scores (official setups)**

| Horizon | Spearman, all days | Same up/down call | Up-call rate TimesFM-3 / Chronos-2 |
|---|---|---|---|
| tomorrow | -0.003 | 47.6% | 0.49 / 0.68 |
| next 5 days | -0.048 | 50.1% | 0.54 / 0.63 |

By year the correlation is mostly negative: for example 2025 is -0.34 (tomorrow) and -0.42 (next 5 days). Averaging the two models' ranks gives AUC 0.471 (tomorrow) and 0.453 (next 5 days), below either model alone.

**Table 5.6a-2. Agreement of the two daily scores, full detail (Table 4a of the Chronos comparison)**

| Horizon | Spearman, all days | Same up/down call (each model's own base-rate threshold) | Same side of own median | Up-call rate TimesFM-3 / Chronos-2 | Spearman by year 2019 ... 2025 |
|---|---|---|---|---|---|
| tomorrow | -0.003 | 47.6% | 48.2% | 0.49 / 0.68 | -0.24, -0.18, -0.12, +0.07, -0.02, -0.28, -0.34 |
| next 5 days | -0.048 | 50.1% | 50.3% | 0.54 / 0.63 | -0.29, -0.02, -0.38, -0.36, -0.01, +0.03, -0.42 |

**In plain words.**
- Overall the two score series are statistically unrelated, and within single years they are mostly negatively related (2025: -0.34 and -0.42).
- "Same up/down call" is about 50%, which is what two unrelated coin flips would give. "Same side of own median" is the same idea without thresholds.
- Averaging the two ranks gives AUC 0.471 (tomorrow) and 0.453 (next 5 days), below either model alone, as combining two anti-predictive scores would be expected to do.

**Tiny example.** On a given day, knowing that TimesFM-3 says "up" tells you nothing about whether Chronos-2 says "up".

Status: exploratory.

Source: [TIMESFM_VS_CHRONOS.md](TIMESFM_VS_CHRONOS.md), Table 4a

**Table 5.6b. What each score follows (Spearman, all test days)**

| Horizon | Model | Past 1-day return | Past 5-day return | Past 20-day volatility | Own q90-q10 spread | Own median forecast |
|---|---|---|---|---|---|---|
| tomorrow | TimesFM-3 | +0.07 | -0.16 | +0.02 | -0.03 | +0.95 |
| tomorrow | Chronos-2 | -0.06 | +0.11 | -0.61 | -0.72 | +0.84 |
| next 5 days | TimesFM-3 | -0.05 | -0.23 | +0.02 | -0.07 | +0.95 |
| next 5 days | Chronos-2 | +0.28 | +0.60 | -0.36 | -0.59 | +0.94 |

Negative with a past return = a bet on a turn. Positive = a bet on trend. In every year Chronos-2's 5-day link with the past 5-day return is +0.47 to +0.73, and TimesFM-3's is negative (-0.07 to -0.59).

**In plain words.**

- The two scores are statistically unrelated. Knowing that TimesFM-3 says "up" tells you nothing about Chronos-2.
- Chronos-2 at next 5 days is a trend follower and gets less bullish when volatility is high.
- TimesFM-3 is a mild turn bettor that ignores volatility. Its score is almost just its own median forecast.
- Chronos-2's tie to its own forecast width (-0.72 and -0.59) fits the read-out arithmetic: when the forecast widens around a positive median, "chance of being above the threshold" moves toward 0.5. This is arithmetic of the read-out, not a measured cause.

**Tiny example.** After a strong week for SPY, Chronos-2's P(up) is typically in its upper range (+0.60) and TimesFM-3's typically in its lower range (-0.23).

Source: [TIMESFM_VS_CHRONOS.md](TIMESFM_VS_CHRONOS.md), section 4 (exploratory)

---

### 5.7 The controlled swap: same input for both models

**What was asked.** The setups in 5.5 differ in many ways. If both models are given exactly the same series, does the difference in bets (and in AUC) go away? Is it the model or the input?

**How it was done.** A new 2-by-2 design, with the plan written and hash-locked on 2026-11-25 before the first new forecast (design file `timesfm_vs_chronos_ctrl_design.md`). The results are still **exploratory**, because the test period was already known; the swap adds 22 more uncorrected comparisons (70 in all). Context 256 in every cell, and every cell is read the same way from the nine quantiles q10 to q90. Seed 42 (deterministic models). The cells:

- **Model**: TimesFM-3 or Chronos-2.
- **Input** (the series the model is shown):
  - **L** = SPY log price levels (a rising line over time).
  - **G** = growth, the returns series g = log(Close[t] / Open[t-h+1]), the same one Chronos-2 used (a noisy series around 0).

Four cells: TimesFM x L, TimesFM x G, Chronos x L, Chronos x G. The 8 contrasts between them are Holm-adjusted together (a standard correction for many looks).

**Phase 2** gives both models the same 16 log-price series (SPY plus the 15 covariates). It is TimesFM-3's `multi` against Chronos-2 on L plus the 15 covariates ("Chronos x L + 15 cov").

**Table 5.7a. Test AUC per cell**

| Horizon | Cell | Test AUC | vs chance (0.5) [95% CI] | AUC 2013-2018 |
|---|---|---|---|---|
| tomorrow | TimesFM x L | 0.501 | +0.001 [-0.025, +0.025] | 0.496 |
| tomorrow | TimesFM x G | 0.482 | -0.018 [-0.041, +0.006] | 0.472 |
| tomorrow | Chronos x L | 0.496 | -0.004 [-0.029, +0.023] | 0.495 |
| tomorrow | Chronos x G | 0.477 | -0.023 [-0.046, +0.001] | 0.487 |
| next 5 days | TimesFM x L | 0.453 | -0.047 [-0.095, -0.001] | 0.544 |
| next 5 days | TimesFM x G | 0.475 | -0.025 [-0.066, +0.021] | 0.466 |
| next 5 days | Chronos x L | 0.461 | -0.039 [-0.083, +0.005] | 0.500 |
| next 5 days | Chronos x G | 0.481 | -0.019 [-0.061, +0.027] | 0.499 |

**Table 5.7b. The 8 contrasts (A minus B, AUC, test)**

| Horizon | Contrast | A - B [95% CI] | Holm p |
|---|---|---|---|
| tomorrow | model effect within L: TimesFM x L - Chronos x L | +0.004 [-0.027, +0.033] | 1.000 |
| tomorrow | model effect within G: TimesFM x G - Chronos x G | +0.005 [-0.024, +0.031] | 1.000 |
| tomorrow | input effect within TimesFM: L - G | +0.019 [-0.012, +0.047] | 1.000 |
| tomorrow | input effect within Chronos: L - G | +0.019 [-0.017, +0.054] | 1.000 |
| next 5 days | model effect within L | -0.008 [-0.055, +0.039] | 1.000 |
| next 5 days | model effect within G | -0.005 [-0.034, +0.022] | 1.000 |
| next 5 days | input effect within TimesFM: L - G | -0.022 [-0.085, +0.032] | 1.000 |
| next 5 days | input effect within Chronos: L - G | -0.019 [-0.075, +0.030] | 1.000 |

**Table 5.7c. Behaviour: Spearman of each cell's score with the past 5-day return, past 20-day volatility, and its own spread (test days)**

| Horizon | Cell | Past 5-day return | Past 20-day volatility | Own q90-q10 spread |
|---|---|---|---|---|
| tomorrow | TimesFM x L | -0.297 | +0.071 | +0.095 |
| tomorrow | TimesFM x G | +0.032 | -0.201 | -0.288 |
| tomorrow | Chronos x L | -0.185 | -0.028 | -0.100 |
| tomorrow | Chronos x G | +0.262 | -0.609 | -0.771 |
| tomorrow | Chronos x L + 15 cov | -0.423 | +0.224 | +0.270 |
| tomorrow | TimesFM-3 as released (L + 15 cov) | -0.163 | +0.015 | -0.025 |
| tomorrow | Chronos-2 official (G) | +0.106 | -0.607 | -0.721 |
| next 5 days | TimesFM x L | -0.306 | +0.011 | -0.034 |
| next 5 days | TimesFM x G | +0.169 | -0.577 | -0.641 |
| next 5 days | Chronos x L | -0.079 | -0.217 | -0.351 |
| next 5 days | Chronos x G | +0.332 | -0.486 | -0.666 |
| next 5 days | Chronos x L + 15 cov | -0.288 | +0.175 | +0.216 |
| next 5 days | TimesFM-3 as released (L + 15 cov) | -0.232 | +0.019 | -0.075 |
| next 5 days | Chronos-2 official (G) | +0.596 | -0.360 | -0.594 |

The same signs for the 5-day-return column hold in 2013-2018 in all 8 cells.

**Table 5.7c-2. The same behaviour table on 2013-2018 (selection period, descriptive; Spearman of each cell's score with ...)**

| Horizon | Cell | Past 1-day return | Past 5-day return | Past 20-day volatility | Own q90-q10 spread |
|---|---|---|---|---|---|
| tomorrow | TimesFM x L | -0.153 | -0.337 | +0.261 | +0.371 |
| tomorrow | TimesFM x G | +0.293 | +0.210 | -0.149 | -0.239 |
| tomorrow | Chronos x L | -0.108 | -0.146 | -0.130 | +0.066 |
| tomorrow | Chronos x G | +0.089 | +0.253 | -0.397 | -0.671 |
| tomorrow | Chronos x L + 15 cov | -0.258 | -0.493 | +0.270 | +0.338 |
| tomorrow | TimesFM-3 as released (L + 15 cov) | -0.039 | -0.231 | -0.030 | +0.076 |
| tomorrow | Chronos-2 official (G) | -0.059 | +0.188 | -0.298 | -0.485 |
| next 5 days | TimesFM x L | -0.133 | -0.329 | +0.174 | +0.263 |
| next 5 days | TimesFM x G | +0.195 | +0.232 | -0.435 | -0.534 |
| next 5 days | Chronos x L | -0.149 | -0.120 | -0.214 | -0.233 |
| next 5 days | Chronos x G | +0.219 | +0.417 | -0.309 | -0.493 |
| next 5 days | Chronos x L + 15 cov | -0.172 | -0.383 | +0.221 | +0.271 |
| next 5 days | TimesFM-3 as released (L + 15 cov) | -0.115 | -0.350 | +0.078 | +0.141 |
| next 5 days | Chronos-2 official (G) | +0.286 | +0.613 | -0.206 | -0.471 |

**In plain words.**
- L = the model was shown price levels, G = it was shown the return series. The signs of the 5-day-return column match the test: negative for the L cells, positive for the G cells (compare the test values in Table 5.7c for the exceptions).
- The G cells also lean negative against volatility, as in the test.
- This table includes the past 1-day return column, which Table 5.7c leaves out.
- These are the selection years, so levels are only descriptive.

Status: exploratory (descriptive).

Source: [TIMESFM_VS_CHRONOS.md](TIMESFM_VS_CHRONOS.md), Table 7c (2013-2018 part)

**Table 5.7d. Do the cells make the same bets? Spearman between daily scores (test)**

| Pair | Tomorrow | Next 5 days |
|---|---|---|
| Official pair (TimesFM-3 as released vs Chronos-2 official) | -0.003 | -0.048 |
| Same input G, TimesFM vs Chronos | +0.436 | +0.733 |
| Same input L, TimesFM vs Chronos | +0.186 | +0.379 |
| TimesFM, L vs G | +0.178 | +0.120 |
| Chronos, L vs G | +0.092 | +0.417 |

**Table 5.7e. Phase 2: same 16 log-price series for both (test)**

| Horizon | AUC TimesFM-3 `multi` | AUC Chronos x L + 15 cov | Difference [95% CI] | Holm p |
|---|---|---|---|---|
| tomorrow | 0.482 | 0.499 | -0.017 [-0.049, +0.013] | 0.498 |
| next 5 days | 0.459 | 0.478 | -0.019 [-0.067, +0.030] | 0.498 |

Adding the 15 covariates to Chronos x L changed its AUC by +0.003 (tomorrow) and +0.017 (next 5 days), both inside noise (descriptive, not in a Holm family). In phase 2, both models have a negative link with the past 5-day return (next 5 days: TimesFM-3 -0.23, Chronos -0.29; tomorrow: -0.16 and -0.42), and their scores correlate +0.19 (tomorrow) and +0.32 (next 5 days).

**In plain words.**

- **Neither the model nor the input changes AUC in a way we can detect.** All 8 contrasts include 0 and have Holm p = 1.000. Cell AUCs are 0.477 to 0.501 (tomorrow) and 0.453 to 0.481 (next 5 days).
- **The turn-vs-trend lean follows the input, not the model.** With L, both models lean against the past 5 days (next 5 days: TimesFM -0.31, Chronos -0.08; tomorrow: -0.30, -0.19). With G, both lean with it (next 5 days: TimesFM +0.17, Chronos +0.33; tomorrow: +0.03, +0.26). So the official gap at 5 days (TimesFM -0.23, Chronos +0.60) is mostly the L-vs-G choice.
- **But not all of it.** Chronos x G (+0.33) does not reach Chronos official's +0.60. Something else in the official Chronos setup (512 context at tomorrow, covariates, 21 quantiles) adds to it. This run does not say what.
- **Volatility link: sign follows the input, size follows the model.** With G, the score falls with 20-day volatility in both models, both periods, both horizons (8 of 8 values negative). At tomorrow the size is -0.61 for Chronos but -0.20 for TimesFM. With L the sign depends on the model (TimesFM about 0 or positive, Chronos about 0 or negative).
- **Same input, more agreement.** Scores that were unrelated for the official pair correlate +0.44 and +0.73 when both see G.
- **Input effects can flip.** TimesFM's input effect at 5 days is -0.022 on the 2019-2025 test but +0.078 on 2013-2018, so no stable ordering of L and G can be read.

**Tiny example.** At 5 days, after a week in which SPY rose, TimesFM x L tends to lower its P(up) (rho -0.31), while Chronos x G tends to raise it (+0.33). Swap the series each model sees and the signs swap with them.

**Limits.** One seed, one 7-year sample, 22 uncorrected-or-Holm comparisons. "Follows the input" is read from the signs and sizes of Spearman coefficients, not from a significance test, and nothing here tests mechanism. Only one of the 8 cell-vs-chance intervals in the table excludes 0 (TimesFM x L, 5 days: -0.047 [-0.095, -0.001], uncorrected).

Source: [TIMESFM_VS_CHRONOS.md](TIMESFM_VS_CHRONOS.md), section 7 (exploratory, design locked before the new forecasts)

---

### 5.8 Does the drift layer help Chronos-2?

**What was asked.** The team adds a "drift layer" on top of TimesFM-3 (a small correction fitted on 2013-2018 scores; it lifted TimesFM-3 in the drift study). Is that lift a general property of the layer, or specific to TimesFM-3? To test it, the same two layers were applied unchanged to Chronos-2.

**How it was done.** Same code, same first row, purging and thresholds, applied to Chronos-2's cached forecasts. The two layers are:

- **stack-4 (tomorrow).** A fixed logistic regression on the score, the median forecast return and the q90-q10 spread, trained once on 2013-2018.
- **platt-6 offset (next 5 days).** Only shifts the score up or down (slope stays 1), over a 252-day window, refit every 21 days.
- **z only.** A one-feature stack on the score alone (not the chosen layer).

**Table 5.8. Test AUC before and after the layer**

| Horizon | Layer | TimesFM-3 before | TimesFM-3 after (change) | Chronos-2 before | Chronos-2 after (change) | Gain difference, TimesFM minus Chronos [95% CI] |
|---|---|---|---|---|---|---|
| tomorrow | **stack-4** | 0.482 | 0.525 (+0.043 [-0.003, +0.090]) | 0.477 | 0.467 (-0.009 [-0.033, +0.018]) | **+0.052 [+0.003, +0.100]** |
| tomorrow | z only | 0.482 | 0.518 (+0.036 [-0.018, +0.097]) | 0.477 | 0.477 (0.000) | +0.036 [-0.018, +0.097] |
| tomorrow | platt-6 offset | 0.482 | 0.486 (+0.004 [-0.005, +0.013]) | 0.477 | 0.482 (+0.005 [-0.006, +0.016]) | -0.001 [-0.010, +0.008] |
| next 5 days | stack-4 | 0.459 | 0.484 (+0.025 [-0.040, +0.084]) | 0.479 | 0.517 (+0.039 [-0.049, +0.121]) | -0.014 [-0.097, +0.075] |
| next 5 days | z only | 0.459 | 0.459 (0.000) | 0.479 | 0.521 (+0.043 [-0.045, +0.120]) | -0.043 [-0.120, +0.045] |
| next 5 days | **platt-6 offset** | 0.459 | 0.481 (+0.022 [+0.001, +0.046]) | 0.479 | 0.478 (-0.0003 [-0.013, +0.013]) | **+0.022 [+0.007, +0.041]** |

(The two headline layers are in bold.)

**Why the "z only" lifts happen.** The one-feature fit has a negative slope for TimesFM-3 at tomorrow (-0.045) and for Chronos-2 at next 5 days (-0.080). In exactly those two cells the test AUC becomes 1 minus the static AUC (0.518 = 1 - 0.482; 0.521 = 1 - 0.479). With a positive slope (Chronos tomorrow +0.22, TimesFM next 5 days +0.20) the AUC does not change at all. So those lifts are plain sign flips decided by the pre-2019 fit. The offset-only layer cannot flip the ranking; its change comes from level shifts between refits (84 refits).

**Single-feature test AUC (raw, no fitting).**

| Horizon | Model | Score | Median forecast return | q90-q10 spread |
|---|---|---|---|---|
| tomorrow | TimesFM-3 | 0.482 | 0.491 | 0.520 |
| tomorrow | Chronos-2 | 0.477 | 0.469 | 0.506 |
| next 5 days | TimesFM-3 | 0.459 | 0.462 | 0.512 |
| next 5 days | Chronos-2 | 0.479 | 0.488 | 0.518 |

**In plain words.**

- At the two headline layers the gain is TimesFM-3's alone. Chronos-2 does not improve, so the gain is not a general property of the layer.
- The width of the forecast (a volatility gauge, not a direction) is the only one of the three single features at or above 0.5 for both models. In TimesFM-3 it is nearly unrelated to the score (-0.03), so adding it brings something new. In Chronos-2 it is already inside the score (-0.72), so adding it brings little. This is consistent with, but does not prove, why stack-4 helps only TimesFM-3.
- Neither gain is evidence that TimesFM-3's direction call got better: the stack-4 lift comes from the spread, and the platt-6 lift from period-level shifts, mostly 2022 (see the drift study).

**Tiny example.** Tomorrow, stack-4 takes TimesFM-3 from 0.482 to 0.525 and Chronos-2 from 0.477 to 0.467.

Source: [TIMESFM_VS_CHRONOS.md](TIMESFM_VS_CHRONOS.md), section 5 and conclusion (exploratory; 6 bootstrap comparisons uncorrected)

---

### 5.9 Timestral-209M (Mistral): result, the selection surprise, trend-following

**What was asked.** Can a third pretrained model, Mistral's `Timestral-209M`, used as is, predict whether SPY goes up? The study repeats the TimesFM-3 protocol (same data, rows, comparisons and win rule). **Pre-registered**: the plan was hash-locked after validation and before any 2019+ forecast existed. The run was done by Claude in one unattended session on 2026-11-08 with no human review before the test. Section 1.6 of the report (the per-year look) is exploratory.

**How it was done.** A grid of 3 input variants (`price`, `ret` = daily returns, `multi`) x 4 context lengths (256 to 2048), chosen on 2013-2018 by the same rule as TimesFM-3. The rule picked `ret` with context 1024 for tomorrow and `ret` with context 256 for next 5 days. Win rule: Holm p < 0.05 against both the fixed LR and chance, on balanced accuracy (BA) or AUC.

**Table 5.9a. Test 2019-2025**

| Horizon | Model | AUC | BA | Share of days called "up" | Days |
|---|---|---|---|---|---|
| tomorrow | **Timestral** | **0.480** | 0.476 | 0.492 | 1,759 |
| tomorrow | our simple model (fixed LR) | 0.508 | 0.514 | 0.253 | 1,759 |
| tomorrow | chance ("always up") | 0.500 | 0.500 | 1.000 | 1,759 |
| tomorrow | TimesFM-3 | 0.482 | 0.483 | 0.487 | 1,759 |
| next 5 days | **Timestral** | **0.496** | 0.512 | 0.663 | 1,755 |
| next 5 days | our simple model (fixed LR) | 0.536 | 0.536 | 0.483 | 1,755 |
| next 5 days | chance ("always up") | 0.500 | 0.500 | 1.000 | 1,755 |
| next 5 days | TimesFM-3 | 0.459 | 0.467 | 0.543 | 1,755 |

**Table 5.9b. Pre-registered comparisons (Timestral minus counterpart)**

| Horizon | vs | AUC difference [95% CI] | Holm p (AUC) | BA difference [95% CI] | Holm p (BA) |
|---|---|---|---|---|---|
| tomorrow | chance | -0.020 [-0.047, +0.008] | 1.000 | -0.024 [-0.048, +0.001] | 1.000 |
| tomorrow | our simple model | -0.028 [-0.057, +0.008] | 1.000 | -0.037 [-0.067, -0.004] | 1.000 |
| next 5 days | chance | -0.004 [-0.047, +0.043] | 1.000 | +0.012 [-0.023, +0.052] | 0.896 |
| next 5 days | our simple model | -0.039 [-0.084, +0.007] | 1.000 | -0.024 [-0.065, +0.019] | 1.000 |

**Verdict: no win at either horizon.**

**Descriptive comparison with TimesFM-3 (not part of the win rule, not Holm-corrected).** Timestral minus TimesFM-3, AUC: tomorrow -0.002 [-0.042, +0.040]; next 5 days +0.037 [-0.025, +0.105]. On BA at next 5 days it is +0.045 [+0.000, +0.094], one-sided p = 0.025: weak evidence, an extra uncorrected test. Most of that gap is TimesFM-3 being below 0.5 (0.459), not Timestral being above it (0.496).

**The selection surprise.** The rule requires the last selection fold (VAL, 2017-2018) to have AUC above 0.5. Only `ret` cells passed. So the chosen cells have mean 2013-2018 AUC **below** 0.5: 0.470 (tomorrow) and 0.469 (next 5 days). This is a result of the rule as written, not a later choice.

| Horizon | Variant, context | AUC F1 | AUC F2 | AUC VAL | Mean AUC | VAL > 0.5 |
|---|---|---|---|---|---|---|
| next 5 days | `multi`, 512 (best mean) | 0.479 | 0.580 | 0.461 | 0.506 | no |
| next 5 days | `ret`, 256 (**selected**) | 0.444 | 0.422 | 0.540 | 0.469 | yes |
| tomorrow | `ret`, 1024 (**selected**) | 0.438 | 0.448 | 0.523 | 0.470 | yes |

No cell in the grid is clearly above 0.5: the best mean AUC is 0.506, and every other cell is at or below 0.503. The selected `ret` cells look like they flip sign between folds (0.444, 0.422, then 0.540). The report treats that as noise around 0.5.

**Table 5.9c. Exploratory: Timestral vs TimesFM-3 inside each year, next 5 days**

| | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | All |
|---|---|---|---|---|---|---|---|---|
| Timestral AUC | 0.453 | 0.483 | 0.424 | 0.393 | 0.430 | 0.367 | 0.434 | 0.496 |
| TimesFM-3 AUC | 0.490 | 0.377 | 0.480 | 0.392 | 0.507 | 0.506 | 0.425 | 0.459 |
| Corr(score, SPY past 20-day change), Timestral | +0.55 | +0.56 | +0.59 | +0.39 | +0.42 | +0.59 | +0.64 | +0.47 |
| Same, TimesFM-3 | -0.49 | -0.40 | -0.55 | -0.45 | -0.21 | -0.47 | -0.69 | -0.33 |
| AUC of the rule "bet on a turn" (minus past 20-day change) | 0.538 | 0.541 | 0.564 | 0.507 | 0.483 | 0.531 | 0.497 | 0.497 |

**In plain words.**

- Timestral is at the coin-flip line at both horizons (0.480 and 0.496), and does not beat our simple model or chance. The pre-registered win rule is not met.
- It is not clearly different from TimesFM-3 either.
- At next 5 days Timestral's AUC is below 0.5 in **every** year (0.367 to 0.483), yet the pooled value is 0.496. The report shows a partial reason: the yearly mean scores and the yearly up-rates line up (2022 has both the lowest up-rate, 0.458, and the lowest mean score, 0.506). Pooling uses these between-year differences, and inside a year they do not count. No test split the two parts.
- **Trend-following.** In every year Timestral's 5-day score rises with SPY's past 20-day change (+0.39 to +0.64), where TimesFM-3's falls (-0.21 to -0.69). Why was not checked.
- Following the trend did not help: the opposite rule "bet on a turn" is above 0.5 in 5 of 7 years (0.507 to 0.564), while Timestral is below 0.5 in all 7. This is a descriptive pattern in 7 short years, not a finding about why.
- Timestral's Brier score (how well-sized the probabilities are; lower is better) is slightly worse than a constant at both horizons (0.2496 vs 0.2480; 0.2443 vs 0.2380).

**Tiny example.** SPY rose 3% over the last 20 days. Timestral then tends to give a higher P(up) than on an average day. TimesFM-3 gives a lower one.

**Reading (not tested):** Timestral follows the trend, TimesFM-3 bets on a turn, and both end near 0.5. This matches the finding in 5.7 that this lean depends on the input type (Timestral was run on returns, TimesFM-3 on price levels). The Timestral report did not test that link, and Timestral's chosen input (`ret`) is not the same as Chronos-2's G, so this is only a suggestion.


**Table 5.9d. Test years, Timestral and TimesFM-3 (Timestral report, section 1.5)**

Source file: `results/timestral_test_by_year.csv`. There are about 250 days per year, so each number moves by 0.1 or more by luck alone.

| Horizon | Model | Metric | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 |
|---|---|---|---|---|---|---|---|---|---|
| tomorrow | Timestral | AUC | 0.483 | 0.521 | 0.411 | 0.503 | 0.502 | 0.473 | 0.402 |
| tomorrow | TimesFM-3 | AUC | 0.467 | 0.466 | 0.480 | 0.516 | 0.505 | 0.421 | 0.512 |
| next 5 days | Timestral | AUC | 0.453 | 0.483 | 0.424 | 0.393 | 0.430 | 0.367 | 0.434 |
| next 5 days | TimesFM-3 | AUC | 0.490 | 0.377 | 0.480 | 0.392 | 0.507 | 0.506 | 0.425 |
| tomorrow | Timestral | BA | 0.501 | 0.475 | 0.480 | 0.472 | 0.486 | 0.471 | 0.419 |
| next 5 days | Timestral | BA | 0.457 | 0.523 | 0.494 | 0.451 | 0.479 | 0.462 | 0.486 |

**In plain words.**
- No year stands out as good. At next 5 days every Timestral year is below 0.5 in AUC (0.367 to 0.483).
- The worst Timestral tomorrow year is 2025 (AUC 0.402). The other years are within about 0.1 of 0.5. The report did not look into why.
- BA (balanced accuracy) is shown for Timestral only.

**Tiny example.** "2024, next 5 days: AUC 0.367" means: out of 100 (up-window, down-window) pairs in 2024, Timestral put the up-window first in about 37.

Status: pre-registered test results, split by year after the fact (descriptive).

Source: [../timestral/TIMESTRAL_REPORT.md](../timestral/TIMESTRAL_REPORT.md), section 1.5 "Test years"
Source: [../timestral/TIMESTRAL_REPORT.md](../timestral/TIMESTRAL_REPORT.md), short answer, "In short", sections 1 and 3 (test pre-registered; section 1.6 exploratory). The same numbers are summarised in [TIMESFM_ROOT_CAUSE.md](TIMESFM_ROOT_CAUSE.md), section 4.1.

---

## 6. Why TimesFM cannot find the signal

**Short answer.** Our simple model fed only SPY's own closing prices scores 0.497 (tomorrow) and 0.491 (next 5 days), so TimesFM is not missing something that a trained model can find in SPY's price history. The small 5-day edge our simple model has comes from features that compare SPY with other assets, and TimesFM does use its side series, but in a pattern that has no link with what happens next. It also needs a very strong, clean signal before it uses another series well.

**Status.** Everything in this section is exploratory. The 2019-2025 test period was already seen in earlier studies, so nothing here is a confirmed result. The plans were locked and hashed before any number was computed (the rootcause2 plan for 6.1 to 6.4, the behaviour plan for 6.5 to 6.7). Sections 6.1 to 6.4 use only cached forecasts and the team's own code; TimesFM was not run again. Sections 6.5 to 6.7 run TimesFM again with changed inputs. A line that starts with `Reading (not tested):` is an interpretation, not something an experiment measured.

Two terms used below. A **side series** (also called a covariate) is an extra price series handed to TimesFM next to SPY; here there are 15 (VIX, bonds, gold, sector ETFs and others). **AUC** is the chance that the model gives a higher score to a day that went up than to a day that went down; 0.5 is a coin flip.

---

### 6.1 Where is the signal? Our simple model fed one group of features at a time

**What was asked.** If a trained model cannot find a signal in SPY's own prices, then "TimesFM misses something in SPY's history" is not a good explanation. So: how much can our simple model do with each kind of input?

**How.** We re-ran our simple model (logistic regression, C=0.003, 23 core features, trained once on all labels known before 2019: 2,769 rows for tomorrow, 2,765 for next 5 days, starting 2008-01-02). The re-run matches the earlier number exactly: **0.508 / 0.536**. TimesFM-3 as released scores 0.482 / 0.459. Each row below is the same model, same C, trained once on a different set of features. The 11 "SPY closing-price only" features use only closes within about one year, which is the kind of data TimesFM's 256-day window holds.

| Features used (count) | Tomorrow AUC (95% range) | corrected p* | Next 5 days AUC (95% range) | corrected p* |
|---|---|---|---|---|
| (a) all 23 core | 0.508 (0.481 to 0.532) | 1.00 | 0.536 (0.493 to 0.582) | 1.00 |
| (b) SPY closing-price only (11) | 0.497 (0.472 to 0.523) | 1.00 | 0.491 (0.451 to 0.538) | 1.00 |
| (c) all SPY, including opening prices (13) | 0.504 (0.478 to 0.531) | 1.00 | 0.495 (0.456 to 0.539) | 1.00 |
| (d) VIX group (4) | 0.509 (0.483 to 0.537) | 1.00 | 0.511 (0.474 to 0.555) | 1.00 |
| (e) other assets group (6) | 0.491 (0.462 to 0.514) | 1.00 | 0.539 (0.492 to 0.581) | 1.00 |
| (a) minus TimesFM static (paired) | +0.026 (-0.011 to 0.062) | 1.00 | +0.076 (0.020 to 0.137) | 0.12 |

*Test against 0.5 (rows a to e) or against TimesFM (last row). 2,000 moving blocks of max(20, 3h) days, two-sided. Holm correction (a way to raise p-values so that running many tests does not create false hits) over these 12 tests, the main family. Raw p for the last row at 5 days is 0.010; the smallest raw p among the others is 0.097.

**In plain words.**
- Our simple model is itself not clearly above a coin flip: 0.508 and 0.536, and both 95% ranges contain 0.5.
- No feature set is distinguishable from 0.5.
- The gap to TimesFM is +0.026 (range -0.011 to 0.062) for tomorrow and +0.076 (0.020 to 0.137) for next 5 days. After correcting for the 12 tests, neither gap is shown (corrected p = 1.0 and 0.12).
- SPY's own closing prices give the trained model nothing (0.497, 0.491). So the shortfall of TimesFM is not "it misses something in SPY's price history".
- Same C=0.003 was used for every set (not retuned). Fewer features means relatively weaker shrinkage, so these scores are not a tuned ceiling.

**Tiny example.** Take two random days, one up and one down, and give this model SPY's last year of closes. It picks the up day about 49 to 50 times in 100, the same as guessing.

Source: [TIMESFM_ROOT_CAUSE.md](TIMESFM_ROOT_CAUSE.md), section 8.1

---

### 6.2 Where our model's small 5-day edge comes from

**What was asked.** The full model has 0.536 at 5 days. Which group of features carries it?

**How.** Drop one group of features at a time from the full 23, retrain, and compare with the full model (paired, same bootstrap). Positive "full minus without" means the group helps. This is descriptive: 12 extra comparisons, not corrected.

| Group dropped (features left) | Tomorrow AUC | Full minus without (range) | 5 days AUC | Full minus without (range) |
|---|---|---|---|---|
| SPY short-term (19) | 0.507 | 0.000 (-0.001 to 0.002) | 0.538 | -0.002 (-0.007 to 0.002) |
| SPY long-term / trend (18) | 0.506 | +0.001 (-0.001 to 0.004) | 0.542 | -0.007 (-0.021 to 0.007) |
| Volatility (21) | 0.504 | +0.004 (-0.004 to 0.012) | 0.539 | -0.003 (-0.010 to 0.003) |
| VIX (19) | 0.500 | +0.007 (0.000 to 0.017) | 0.532 | +0.003 (-0.008 to 0.019) |
| **Other assets (17)** | 0.516 | -0.008 (-0.035 to 0.015) | **0.502** | **+0.034 (0.001 to 0.066)** |
| Opening-price (21) | 0.503 | +0.005 (-0.005 to 0.013) | 0.534 | +0.001 (-0.002 to 0.005) |

The six "other assets" features are: sector breadth above its 50-day average, sector dispersion over 5 days, SPY-bond correlation over 60 days, bond (TLT) 20-day return, small-caps-minus-SPY 20-day return, and consumer discretionary minus staples 20-day return.

**Weights.** These are the standardised weights of the full model. "Standardised" means features are rescaled first, so the sizes can be compared. All are small because C=0.003 shrinks them hard.

| 5 days: feature | weight | Tomorrow: feature | weight |
|---|---|---|---|
| vix_minus_rv20 | +0.058 | corr_spy_tlt_60d | -0.042 |
| spy_ret_60d | -0.051 | sector_dispersion_5d | -0.039 |
| xly_minus_xlp_ret_20d | +0.047 | vix_z60 | -0.037 |
| spy_vol_20d | -0.041 | spy_vol_ratio_5_60 | +0.036 |
| spy_ret_250d | +0.033 | xly_minus_xlp_ret_20d | +0.035 |
| tlt_ret_20d | +0.032 | vix_minus_rv20 | +0.028 |
| spy_ret_5d | +0.02 | spy_ret_5d | +0.01 |

The largest 5-day weights sit on VIX-minus-realised-volatility, SPY's 60- and 250-day returns, SPY volatility and two other-assets features. The weight on the 5-day return is only +0.02, so the model does not bet on the 5-day reversal that TimesFM bets on.

**Year by year (test AUC).**

| Year | Tomorrow: ours | Tomorrow: TimesFM | 5 days: ours | 5 days: TimesFM |
|---|---|---|---|---|
| 2019 | 0.502 | 0.467 | 0.478 | 0.490 |
| 2020 | 0.515 | 0.466 | 0.519 | 0.377 |
| 2021 | 0.504 | 0.480 | 0.481 | 0.480 |
| 2022 | 0.493 | 0.516 | 0.490 | 0.392 |
| 2023 | 0.463 | 0.505 | 0.540 | 0.507 |
| 2024 | 0.498 | 0.421 | 0.432 | 0.506 |
| 2025 | 0.515 | 0.512 | 0.524 | 0.425 |
| 2019-2025 pooled | 0.508 | 0.482 | 0.536 | 0.459 |

**In plain words.**
- Only one removal matters: without the other-assets group, the 5-day model falls from 0.536 to 0.502. Alone, the six other-assets features score 0.539 at 5 days (table in 6.1, row e). Removing any other group moves the full model by 0.007 or less.
- This is weak evidence by itself (uncorrected p = 0.038).
- The 5-day gap to TimesFM sits mostly in 2020, 2022 and 2025 (TimesFM 0.377, 0.392, 0.425 vs ours 0.519, 0.490, 0.524).
- Our model is also below 0.5 in four of the seven years at 5 days (lowest 0.432 in 2024, where TimesFM is 0.506). The average of its seven yearly AUCs is 0.495 against the pooled 0.536. TimesFM's yearly average is 0.454 against pooled 0.459.
- Reading (not tested): part of our model's pooled 5-day number may come from its score level moving with the market's up-rate across years, rather than from ranking days inside a year.
- Sector ETFs, bonds, small caps and VIX are in TimesFM's input as side series. The source study did not test, at this point, whether TimesFM uses them; 6.5 does.

**Tiny example.** Dropping the VIX features lowers the full model's tomorrow AUC by only 0.007, for instance 0.508 to 0.500. A day when VIX sits well above SPY's recent realised volatility (`vix_minus_rv20` high) pushes the 5-day score up. In 2024, "ours 0.432" means the model picked the up day in 43 of 100 up/down pairs.

Source: [TIMESFM_ROOT_CAUSE.md](TIMESFM_ROOT_CAUSE.md), section 8.2

---

### 6.3 Does TimesFM add anything to our model?

**What was asked.** If we hand TimesFM's outputs to our simple model as three extra features, does it get better?

**How.** Both versions were trained once on 2013-2018 only (the years with a TimesFM score; 1,510 rows tomorrow, 1,506 rows next 5 days), same C=0.003, and tested on 2019-2025. The three TimesFM features are its logit score, its median forecast return and the gap between its 90% and 10% forecasts.

| Horizon | Core only | Core + TimesFM | Difference (range) | Corrected p (2 tests) | TimesFM 3 features alone | Sensitivity, C=0.03: difference (range) |
|---|---|---|---|---|---|---|
| Tomorrow | 0.515 | 0.518 | +0.003 (-0.002 to 0.008) | 0.23 | 0.523 | +0.007 (-0.000 to 0.015) |
| 5 days | 0.523 | 0.514 | -0.009 (-0.016 to -0.003) | 0.008 | 0.470 | 0.000 (-0.013 to 0.014) |

**In plain words.**
- Tomorrow: TimesFM's outputs add 0.003, which is inside noise.
- Next 5 days: they lower the score by 0.009 at the main setting, and the range excludes zero. With a weaker penalty (C=0.03) the change is 0.000. Read it as "no gain, possibly a small loss".
- The core model trained on 2013-2018 only scores 0.515 / 0.523, close to the all-labels version (0.508 / 0.536).
- The three TimesFM features alone score 0.523 for tomorrow and 0.470 for 5 days. The tomorrow value is consistent with the earlier finding that its price-range width acts as a volatility signal (`TIMESFM_DRIFT.md` section 7).

**Tiny example.** At 5 days, adding TimesFM's outputs turns 0.523 into 0.514. That is about one pair in 100 flipping from right to wrong.

Source: [TIMESFM_ROOT_CAUSE.md](TIMESFM_ROOT_CAUSE.md), section 8.3

---

### 6.4 Same bet or opposite?

**What was asked.** Do TimesFM and our simple model place similar bets day by day?

**How.** Rank correlation (Spearman) is a number from -1 to +1 that compares only the ordering of two series, not their size. We computed it between TimesFM's daily score and (i) our model's score, (ii) the core features, with our model's own correlation for comparison. Test 2019-2025; the 2013-2018 value is in brackets (our model is in sample there). "Opposite" means opposite signs and both at least 0.10 in size. The full table with all 23 features is in `results/timesfm_rootcause2_corr.csv`.

| 5 days | TimesFM score vs feature | Our score vs feature |
|---|---|---|
| Our score | +0.11 (+0.17) | |
| spy_ret_5d | -0.23 (-0.35) | -0.06 (-0.28) |
| spy_ret_20d | -0.35 (-0.47) | +0.34 (+0.15) |
| spy_px_vs_sma50 | -0.30 (-0.47) | +0.39 (+0.17) |
| spy_rsi14 | -0.28 (-0.44) | +0.41 (+0.14) |
| xly_minus_xlp_ret_20d | -0.23 (-0.25) | +0.54 (+0.21) |
| sector_breadth_above_sma50 | -0.29 (-0.41) | +0.24 (+0.17) |
| spy_vol_20d | +0.02 (+0.08) | -0.68 (-0.65) |
| vix_z60 | +0.49 (+0.55) | -0.13 (+0.04) |
| spy_ret_250d | +0.40 (+0.17) | +0.46 (+0.38) |

**In plain words.**
- The two daily scores are almost unrelated: -0.02 tomorrow (+0.06 in 2013-2018) and +0.11 at 5 days.
- At 5 days, TimesFM leans against recent gains (-0.35 with SPY's last 20-day return). Our model's score leans with them (+0.34), though its own weight on that feature is about zero, so the lean comes from other features.
- Our 5-day score is mainly "low realised volatility and high VIX-minus-volatility" (-0.68 with 20-day volatility). TimesFM's score ignores that (+0.02).
- TimesFM's 5-day score is mainly "SPY rose a lot over the last year but fell recently, volatility rising" (+0.40 with the 250-day return, -0.35 with the 20-day return, +0.41 with the volatility ratio).
- The 250-day return is the one place they agree.
- Tomorrow, the same kind of features are flagged opposite (TimesFM vs ours: `spy_ret_20d` -0.28 vs +0.22, `spy_rsi14` -0.20 vs +0.20, `vix_z60` +0.36 vs -0.14).
- Caution: these are correlations of scores, not weights. They show where the bets differ, not why.

**Tiny example.** After a month in which SPY rallied 5%, TimesFM at 5 days tends to give a lower score than usual. Our model tends to give a higher one.

Source: [TIMESFM_ROOT_CAUSE.md](TIMESFM_ROOT_CAUSE.md), section 8.4

---

### 6.5 Does TimesFM use its 15 side series?

**What was asked.** Section 6.2 left open whether TimesFM uses the other assets at all. Do its forecasts change when the side series change?

**How.** 800 random test days (a fixed draw from 1,759 available, chosen for runtime). First check: 30 test dates reproduced with our own direct calls matched the stored forecasts exactly (maximum difference between quantiles 0.0, both with and without side series). For each variant TimesFM is run again with a change to the side series and compared with the normal run. "Change" is the average absolute change of its chance of up, in percentage points. "Calls flipped" is the share of days where the up/not-up call (chance above 50%) differs from the normal run. "Scramble timing" means giving each side series a window from a random other date, so the values are real but the timing is wrong.

| What was changed | Next day: change | Next day: calls flipped | 5 days: change | 5 days: calls flipped |
|---|---|---|---|---|
| all side series removed (SPY only) | 5.5 | 25.0% | 6.9 | 19.3% |
| side series from another date, all 15 together | 5.8 | 27.4% | 7.5 | 22.5% |
| side series from another date, each its own date | 5.5 | 25.6% | 7.1 | 21.9% |
| 9 sectors removed | 3.9 | 18.0% | 4.2 | 12.0% |
| VIX removed | 3.3 | 13.3% | 3.6 | 8.8% |
| 2 bonds (TLT, IEF) removed | 2.1 | 7.4% | 2.4 | 6.5% |
| 2 equity (QQQ, IWM) removed | 1.6 | 6.3% | 1.9 | 4.4% |
| gold removed | 1.1 | 4.6% | 1.2 | 2.4% |
| single: XLK / QQQ / XLE / IWM removed | 1.5 / 1.3 / 1.2 / 1.2 | 6.1 / 5.5 / 3.1 / 4.0% | 1.6 / 1.5 / 1.4 / 1.3 | 3.9 / 4.3 / 3.4 / 3.4% |
| single: any other of the 10 (IEF, GLD, XLB, TLT, XLY, XLF, XLP, XLI, XLV, XLU) | 0.8 to 1.1 | 2.8 to 5.1% | 0.9 to 1.2 | 1.5 to 3.5% |

(VIX alone gives the same numbers as the VIX group.)

**In plain words.**
- Yes, TimesFM uses them. Removing all side series changes its up/not-up call on about 25% of days (tomorrow) and 19% (next 5 days).
- It reads the timing, not just the presence. Scrambling the timing changes the forecast about as much as removing everything (5.8 and 5.5 points vs 5.5 tomorrow).
- Its normal chance of up has an average spread of 8.8 points (tomorrow) and 12.4 points (next 5 days) across days. Removing everything moves it by more than half of that.
- The sectors as a group and VIX matter most. Among single series, XLK, QQQ, XLE and IWM matter most, and each matters little.
- Reading (not tested): removing one series leaves the others carrying much of the same information, so a single removal is a weak test.
- Accuracy is secondary here. On these 800 days the normal run has AUC 0.494 (tomorrow) and 0.456 (next 5 days), and the variants range from 0.487 to 0.513 and 0.424 to 0.462. No variant is clearly better.

**Tiny example.** When XLK is removed, the chance of up moves by 1.5 points on average, for instance 56.0% to 57.5% or 54.5%.

Source: [TIMESFM_BEHAVIOUR.md](TIMESFM_BEHAVIOUR.md), sections 0 and 1

---

### 6.6 What it does with them

**What was asked.** In which direction do the side series push TimesFM, and does the push match what happens next?

**How.** For each of the 1,759 test days: effect = chance of up with the side series minus chance of up with SPY only. The effect averages +0.3 points (tomorrow) and +1.0 points (next 5 days), is positive on about 50% of days, and has a typical size (spread) of 7.2 and 9.3 points. The table shows the correlation of the effect with recent returns (an asset minus SPY over 5 or 20 days). Positive means the push is up when the asset did better than SPY; negative means down; 0 means no link. The ranges are block-resampled 95% ranges.

| Recent return (minus SPY) | Next day | 5 days | Reading in words |
|---|---|---|---|
| QQQ, 20 days | +0.22 (0.11 to 0.32) | +0.24 (0.12 to 0.35) | tech did well: chance of up goes up |
| XLK, 20 days | +0.20 (0.10 to 0.30) | +0.18 (0.06 to 0.30) | same |
| TLT 20-day return (feature) | +0.20 (0.08 to 0.31) | +0.28 (0.16 to 0.39) | bonds did well: up |
| XLE, 20 days | -0.18 (-0.28 to -0.07) | -0.23 (-0.35 to -0.11) | energy did well: down |
| XLI, 20 days | -0.15 (-0.24 to -0.05) | -0.18 (-0.29 to -0.05) | industrials did well: down |
| XLF, 20 days | -0.11 | -0.15 (-0.27 to -0.01) | financials did well: down |
| sector_breadth_above_sma50 (feature) | +0.13 (0.02 to 0.25) | +0.05 (range includes 0) | |
| xly_minus_xlp_ret_20d, iwm_minus_spy_ret_20d, corr_spy_tlt_60d, sector_dispersion_5d (features) | range includes 0 in both | | |
| SPY's own 5-day return (added) | +0.12 (0.05 to 0.20) | +0.08 (range includes 0) | |

**Does it help or hurt?** The effect has almost no link with what happened next: -0.04 (tomorrow) and +0.01 (next 5 days). Test AUC with the side series vs SPY only:

| Horizon | With side series | SPY only | Difference (range) |
|---|---|---|---|
| Tomorrow | 0.482 | 0.501 | -0.019 (-0.038 to +0.001) |
| Next 5 days | 0.459 | 0.453 | +0.006 (-0.025 to +0.038) |

**In plain words.**
- The push has a consistent pattern: more up when tech (QQQ, XLK) or bonds (TLT) did well recently, more down when energy, industrials or financials did well.
- The assets that move the effect have almost no link with the outcome themselves (links within -0.06 to +0.12; the biggest is the TLT 20-day return at 5 days, +0.12).
- So the side series neither help nor hurt in a way we can tell.
- Of 38 recent-return numbers, 17 (tomorrow) and 12 (next 5 days) have a range that excludes 0. With 76 numbers, a few such results could be luck.
- Reading (not tested): TimesFM has a consistent "tech and bonds up, cyclicals down" way of using the side series, but that way does not match what predicts SPY in this period.

**Tiny example.** When QQQ beat SPY by a lot over the last 20 days, the side series raise TimesFM's chance of up. When energy beat SPY, they lower it. (An earlier guess in the study, "tech outran SPY, so the push is down", had the wrong direction.)

Source: [TIMESFM_BEHAVIOUR.md](TIMESFM_BEHAVIOUR.md), section 2

---

### 6.7 How strong must a link be before TimesFM uses it?

**What was asked.** If a side series really does predict the target, does TimesFM pick it up? Real data cannot answer this, because we do not know the true strength. So we made data where we do.

**How.** Made-up data: x is a random walk with SPY-like daily moves. y follows x with a one-day delay plus noise (y also keeps SPY-like moves). The target is the next-day direction of y. The strength is set by the **oracle AUC**: the best possible score if you know today's x move. 3,000 windows of 256 days per level, same windows across levels. x is given to TimesFM as a side series; "y only" is the same model without x. **OLS** (ordinary least squares, a plain regression) is fitted inside the same 256 days, using yesterday's x to predict y.

| Oracle AUC (target) | Oracle on the windows | OLS | TimesFM with x | TimesFM y only | With minus without (range) |
|---|---|---|---|---|---|
| 0.50 (no signal) | 0.490 | 0.494 | 0.492 | 0.499 | -0.008 (-0.020 to 0.005) |
| 0.52 | 0.508 | 0.499 | 0.490 | 0.498 | -0.008 (-0.021 to 0.005) |
| 0.55 | 0.542 | 0.537 | 0.498 | 0.500 | -0.002 (-0.015 to 0.011) |
| 0.60 | 0.594 | 0.591 | 0.504 | 0.501 | +0.002 (-0.011 to 0.015) |
| 0.70 | 0.682 | 0.681 | 0.516 | 0.498 | +0.018 (0.005 to 0.031) |
| 0.80 | 0.804 | 0.804 | 0.555 | 0.499 | +0.055 (0.042 to 0.070) |
| 0.90 | 0.898 | 0.898 | 0.621 | 0.498 | +0.122 (0.107 to 0.138) |

Another view: how strongly the change in TimesFM's chance of up (with x minus without x) follows today's x move (1 = perfectly): -0.11 with no signal, -0.09 at 0.52, -0.06 at 0.55, -0.01 at 0.60, +0.12 at 0.70, +0.27 at 0.80, +0.45 at 0.90. For comparison, the OLS score follows today's x move at 0.56 (0.52), 0.91 (0.55), 0.98 (0.60) and more above.

**In plain words.**
- TimesFM begins to pick up a clean signal at about oracle AUC 0.70 (gain 0.018, range excludes 0) and has a clear gain at 0.80.
- Even at 0.80 it gets 0.555, where the oracle and a simple regression get 0.804. At 0.90 it gets 0.621.
- The simple regression already finds a signal of 0.55 (0.537).
- With no signal, TimesFM with x tends to lean against x's last move (-0.11). This is measured for this setup. Reading (not tested here): it is the same kind of reversal habit studied in section 7.
- Limits: one made-up setting (delay of one day, normal moves, next-day target), one random seed. With 3,000 windows a single AUC has a range of about +-0.02.

**Tiny example.** Suppose x really predicts y with oracle AUC 0.80. A regression on the last 256 days gets 0.804, TimesFM gets 0.555. Real cross-asset signals are far weaker than 0.80, so TimesFM would be expected to miss them.

Source: [TIMESFM_BEHAVIOUR.md](TIMESFM_BEHAVIOUR.md), section 3

---

### 6.8 What this says about the root cause, and limits

**Reading (not tested), in four steps.**
1. With the tested protocol, a trained model that sees only SPY's closing prices is at 0.49 to 0.50. So "TimesFM is poor because it misses something in SPY's own price history" is not supported.
2. The only feature group that carries any of our simple model's 5-day edge is the one that compares SPY with other assets. That edge is small (full-model range 0.493 to 0.582), and one group-removal comparison (uncorrected p 0.038) supports it.
3. TimesFM adds nothing to the core features, and its score is nearly unrelated to our model's. The numbers show a difference in bets: a small, uncertain cross-asset signal in our model, and a trend/reversal-type score in TimesFM that is far below 0.5 in 2020, 2022 and 2025. This is not an information gap in SPY's price history. Why TimesFM's bet fails in those years is not tested here.
4. Not shown: that a different input would fix it. TimesFM does use its 15 side series (6.5), but it uses them in a fixed pattern that has no link with outcomes (6.6), and on made-up data it needs a very strong clean signal (oracle AUC about 0.70 to 0.80) before it uses one well (6.7). Reading (not tested): a weak real cross-asset signal is below what TimesFM can pick up.

**Limits and count.**
- Exploratory, one split, one seed. 5-day labels overlap, so the bootstrap uses blocks. The test years were already seen.
- Counted tests in 6.1 to 6.4: 12 (main family, Holm), 12 (drop-one-group, uncorrected, descriptive), 2 (6.3, Holm over 2) = 26. The per-year and correlation tables carry no tests.
- Our simple model is trained on 2008-2018 and TimesFM on its pretraining data. The 2013-2018 check in 6.3 is the like-for-like comparison.
- 6.5 uses 800 of the 1,759 test days. 6.7 is a single made-up setting.
- The reversal lean (why TimesFM leans against recent moves) is studied separately and is not covered here.

Source: [TIMESFM_ROOT_CAUSE.md](TIMESFM_ROOT_CAUSE.md), sections 8.5 and 8.6; [TIMESFM_BEHAVIOUR.md](TIMESFM_BEHAVIOUR.md), sections 1 to 3

---

## 7. TimesFM's habit: after a rise, expect a fall

**Short answer.** TimesFM-3 as released tends to say "down" after SPY has risen and "up" after it has fallen, and SPY's next week does not follow that bet (2019-2025). The habit is partly built into the network and is much stronger on real SPY charts than on random ones. The best lead is that real SPY charts tend to give back their monthly moves and TimesFM leans against a move more when the chart it sees does that. It is only a partial answer: the habit also depends on the older history matching the last 20 days, and the exact trigger is still not named.

Everything in this section is exploratory. It was decided after the 2019-2025 test result was known. The plans for E4 to E8 were locked before any new forecast was made. Section 7.8 (9E) is post-hoc and was not in any plan.

Two terms are used throughout.

- **Lean.** A number from -1 to +1. It is the Spearman correlation (a rank correlation) between SPY's move over the last 20 days and TimesFM's chance of up. 0 means no link. Negative means "after a rise it expects a fall" (it expects a turn). Positive means it expects the move to continue.
- **Random charts.** Made-up 256-day price charts where, by construction, the future has nothing to do with the past.

### 7.1 What the habit is, and why it does not pay on 2019-2025

**What was asked.** Does TimesFM lean against the recent move, and does that lean help it call SPY's direction?

**What we saw.** On the real SPY price input, over the 2019-2025 test days, the correlation between SPY's move over the past 20 days and TimesFM's median forecast of the move over the next 5 days is **-0.64**. The more SPY rose, the lower the forecast. A value near 0 would mean no bet on a turn.

The bet does not pay. Over 2019-2025 the past 20-day move has a correlation of 0.00 with whether SPY rose over the next 5 days. So there is no turn for TimesFM to catch.

TimesFM does not bet on turns everywhere. On clean made-up trends it follows the move. On made-up random walks it does neither. It bets on a turn when it sees real SPY histories, and SPY's next week does not follow that bet. (The later behaviour study measures the lean differently, with the chance of up instead of the median forecast and with the default detrending, and finds a modest lean on random charts too; see 7.3.)

**In plain words.**

- The habit is a property of what TimesFM outputs. It is not a property of the market.
- It is not a rule that "markets mean-revert". On 2019-2025 SPY did not mean-revert at the 20-day scale in a way TimesFM could use.
- Sections 7.2 to 7.9 ask where the habit comes from.

**Tiny example.** SPY rises 5% in 20 days, and TimesFM's 5-day forecast moves down a little. But over 2019-2025, how much SPY rose in the last 20 days tells nothing about whether it rises in the next 5 (correlation 0.00). So leaning against the rise does not help TimesFM call the direction.

Source: [TIMESFM_REPORT.md](TIMESFM_REPORT.md), "What inside TimesFM causes the bet on a turn"

### 7.2 The first cause hunt (2026-10-31 to 11-01): changing what TimesFM sees

**What was asked.** Which part of the input sets off the bet on a turn?

**How it was done.** Instead of guessing, we changed what TimesFM sees and watched how its forecast reacted. Unless stated otherwise: SPY's own price only (the `price` input), 256 days, built-in detrending off, 2019-2025 test days. The measure is the correlation of SPY's past 20-day move with TimesFM's median forecast of the next 5-day move (-0.64 on the real input). Detrending is the model's built-in step that removes a straight line from the window when one fits it well.

**Step 1: the built-in detrending is not the cause.** Here TimesFM sees the official input (SPY plus 15 other tickers).

| setting | next 5 days AUC | correlation of P(up) with the past 20-day move |
|---|---|---|
| detrending as shipped (official run) | 0.459 | -0.33 |
| detrending switched off | 0.460 | -0.27 |

**In plain words.**

- Switching detrending off barely changes anything overall. It only switches itself on when a straight line fits the 256 days well, which happened on 40% of the test days. (Year by year it matters a little and explains part of 2025.)
- With SPY's price alone, switching it off makes the bet on a turn stronger (-0.36 to -0.42). So the neural network does this by itself. Our first guess was wrong.

**Step 2: what the forecast does.** We split the past 255 days into pieces and measured how much of each piece's move the 5-day forecast takes back (one regression of the forecast move on the moves of all pieces).

| SPY's move over ... | share of it the 5-day forecast takes back |
|---|---|
| the last day | 21% |
| days 2-5 back | 20% |
| days 6-10 back | 15% |
| days 11-20 back | 10% |
| days 21-60 back | 1% |
| days 61-255 back | about 0 |

**In plain words.** TimesFM pulls its forecast back toward where SPY was over the last two weeks or so. The newest moves are taken back the most. Moves older than a month have no direct effect.

**Tiny example.** SPY was flat for months, then rose 2% on the last day. TimesFM forecasts the price 5 days later about 0.4% below today's close (21% of 2%). Had the same 2% rise happened 11-20 days ago, the forecast would be about 0.2% below. A 2% rise two months ago would not move it.

How hard it pulls back depends on volatility:

| last 20 days' volatility, compared with the whole 256-day window | share of the 20-day move taken back |
|---|---|
| calmest third of test days | 4% |
| middle third | 4% |
| roughest third | 15% |

**In plain words.**

- The bet on a turn is mostly a high-volatility effect. When the last few weeks are much rougher than the rest of the year, TimesFM takes back almost 4 times as much.
- The 2020, 2022 and 2025 falls were such weeks. On every day of those falls the pull-back alone pointed the forecast "up". The source says that whether this is what cost TimesFM those years is checked further and "mostly, it isn't".

**Step 3: the trigger is the older history, not the last 20 days.** We kept one part of the window real and replaced another part with random noise that has the same average and spread. When the last 20 days are replaced, the noise also keeps their exact total move, so the 20-day rise or fall is unchanged.

| what TimesFM saw | correlation |
|---|---|
| all 256 days real (reference) | -0.64 |
| last 20 days real, the 235 days before them random | +0.03 (about 0) |
| the 235 older days real, last 20 days random with the same total move | -0.56 |
| last 20 days real; days 21-120 back random, older days real | -0.57 |
| last 20 days real; days 21-60 back real, everything older random | -0.01 |
| last 20 days real; days 21-120 back real, everything older random | -0.18 |
| oldest 64 days (192-255 back) random, the rest real | -0.59 |
| oldest 128 days (128-255 back) random, the rest real | -0.27 |

**In plain words.**

- The last 20 days alone do not set it off. Put SPY's real last 20 days after a random history and the bet is gone, although the 20-day move is exactly the same.
- The older history does. Keep the real older history, make the last 20 days random with the same total move, and most of it stays (-0.56).
- The part about 6 to 9 months back matters most (days 128-191 back). Replacing the oldest 128 days removes most of the effect. Replacing only the oldest 64 days, or the 100 days just before the last 20, hardly matters. That slice was not tested on its own.

**Tiny example.** Two windows both end with the same 5% rise over 20 days. If the 235 days before it are SPY's real history, TimesFM forecasts a pullback. If they are random noise with the same average and spread, it does not.

**Step 4: what matters is the order and direction of that history, not its statistics.** The last 20 days stay real. Only the older 235 days are changed. Terms: "shuffled" = the same days in random order; "backwards" = same days in reverse time order; "flipped" = every rise becomes a fall.

| what we did to the older 235 days | correlation |
|---|---|
| nothing (reference) | -0.64 |
| cut into 20-day blocks and shuffled | -0.52 |
| cut into 5-day blocks and shuffled | -0.47 |
| every day shuffled | -0.38 |
| same days, played backwards | 0.00 |
| flipped upside down (every rise becomes a fall) | -0.11 |
| random noise with the same spread and the same total move | -0.16 |
| real smoothed path (21-day average) plus random noise | +0.23 |

**In plain words.**

- Order matters more than content. Shuffling the days weakens the effect but leaves part of it. Playing exactly the same days backwards removes it completely. So it is not about how big the daily moves are, how extreme the worst days are, or how volatile the history was.
- Direction matters, but only relative to the recent stretch. Flipping the older history upside down removes most of it. Flipping the whole window upside down, last 20 days included, keeps it at full strength (-0.66). So TimesFM treats rises and falls alike. What counts is how the older history runs compared with the last 20 days.
- The broad shape is not enough. Keeping the real history's smoothed path and replacing its day-to-day wiggles with noise does not bring the effect back. TimesFM then follows the trend a little (+0.23).
- We could not name the property that sets it off. About 15 simple statistics of the older history were compared (volatility, extreme days, autocorrelation, volatility clustering, where the price sits in its range). Some make the effect stronger or weaker. A calm history makes it stronger, matching step 2. But a calm random history with the same spread gives no effect at all, so none of these statistics is the trigger.

**Also ruled out.**

- Rescaling inside the model. TimesFM normalises the window using its first days. Making the oldest 32 days twice or half as volatile changes nothing (-0.65 and -0.62).
- Volatility alone. Random noise that follows SPY's real day-by-day volatility path gives only -0.10.

**Status.** Exploratory, done after the test result was known. Not part of the E4-E8 locked plans.

Source: [TIMESFM_REPORT.md](TIMESFM_REPORT.md), "What inside TimesFM causes the bet on a turn"

### 7.3 Random charts vs real SPY (E4) and the rule in a picture (E5)

**What was asked (E4).** Is the lean a built-in habit that shows on any chart, or does real SPY make it stronger?

**How it was done.** 4,000 simulated charts per type, 256 days each, with daily drift and size like SPY 2008-2018 (mean 0.028% a day, standard deviation 1.26%). The future is unrelated to the past by construction. Types: iid = random normal days; GARCH = random days with volatile and calm stretches; shuffled real SPY days. The number shown is the lean (0 = no link, negative = after a rise it expects a fall). On random charts about +-0.03 could be luck. Plan locked before the forecasts.

| Where | Last 5 days, 5-day forecast | Last 20 days, 5-day forecast | Price vs 20-day average, 5-day forecast | Last 20 days, next-day forecast |
|---|---|---|---|---|
| random walk (iid) | +0.05 | -0.11 | -0.05 | -0.07 |
| random walk with volatility clusters (GARCH) | -0.09 | -0.16 | -0.17 | -0.11 |
| shuffled real SPY days | -0.15 | -0.20 | -0.23 | -0.19 |
| real SPY, test days 2019-2025 | -0.31 | -0.43 | -0.44 | -0.45 |
| real SPY, all cached days | -0.33 | -0.50 | -0.51 | -0.51 |

Also: price above its 256-day average goes with a higher chance of up (random charts +0.09 to +0.21 at 5 days; real SPY test days +0.23). Mean chance of up on random charts: 50% to 51.5% tomorrow and 51.5% to 53.5% for the next 5 days.

**In plain words.**

- On random charts the lean against the last 20 days is there but modest (-0.11 to -0.20 at 5 days, most with shuffled real days).
- On real SPY it is about 2 to 4 times larger (-0.43 to -0.50).
- So the reversal is not only a built-in habit that appears on any chart. Something in real SPY charts that simulated charts lack makes it much stronger. This experiment does not say what. Candidates, not tested here: long smooth trends, volatility regimes, jumps.
- It also does not show that the model learned the habit "from SPY". It shows only that random charts give a weaker lean.

**Tiny example.** After a 20-day rise, on an iid random chart the chance of up is only a little lower than after a fall.

**What was asked (E5).** What does the rule look like as a picture?

**How it was done.** Take a chart and replace its last 5 days (or last 20 days) with a move of -5, -3, -1, 0, +1, +3 or +5% in total (the day-by-day wiggle is kept). Average TimesFM's chance of up over 1,000 charts. Random-walk charts versus 1,000 real SPY windows from before 2019.

![Chance of up vs last move](figures/timesfm_behaviour_reversal.png)

Chance of up (%), after a move of -5% / 0% / +5%:

| Charts | Move over last | Tomorrow: -5 / 0 / +5 | Next 5 days: -5 / 0 / +5 |
|---|---|---|---|
| random walk | 5 days | 49.5 / 49.7 / 50.8 | 51.2 / 51.4 / 51.4 |
| random walk | 20 days | 51.3 / 49.9 / 48.6 | 53.8 / 51.5 / 48.9 |
| real SPY windows | 5 days | 54.8 / 55.2 / 57.3 | 63.3 / 58.9 / 54.1 |
| real SPY windows | 20 days | 54.3 / 55.7 / 51.4 | 58.0 / 59.5 / 52.8 |

**In plain words.**

- On random-walk charts a 5-day move does almost nothing. A 20-day rise lowers the 5-day chance of up from 53.8% (after -5%) to 48.9% (after +5%), a spread of 4.9 points.
- On real SPY windows a 5-day fall of 5% raises the 5-day chance to 63.3% and a +5% rise lowers it to 54.1% (spread 9.2 points).
- The tomorrow numbers on real windows are flatter and U-shaped (both -5% and +5% give a higher chance than +3%). So the rule is not a clean straight line there.
- Limit: replacing the last days makes a sudden change that real charts rarely have. The older history is unchanged.

**Tiny example.** On a real chart, a 5% fall over the last 5 days makes TimesFM say "up in 5 days" with 63% instead of 59%.

**Status.** Exploratory; plans locked before new forecasts.

Source: [TIMESFM_BEHAVIOUR.md](TIMESFM_BEHAVIOUR.md), sections 4 and 5

### 7.4 Which part of the model produces it (E6)

**What was asked.** Does the lean come from the neural network, or from the built-in trend line?

**How it was done.** For each E4 chart the forecast is split into the network's own forecast and the built-in trend line. The trend line is what the model adds back when the last 256 days are clearly trending (the detrending step, put back after the forecast). Checks hold: the captured final quantiles equal the pipeline output, and the add-back is the same for every quantile (max difference below 1e-6). The line is used on 22% to 23% of the random charts. Numbers are the lean of each part's chance of up (5-day forecast).

| Charts | Part | Last 20 days | Price vs 20-day average | Price vs 256-day average |
|---|---|---|---|---|
| random walk (iid) | whole model | -0.11 | -0.05 | +0.18 |
| | network only | -0.17 | -0.09 | -0.07 |
| | trend line only | +0.06 | +0.03 | +0.60 |
| GARCH | whole model | -0.16 | -0.16 | +0.09 |
| | network only | -0.24 | -0.22 | -0.17 |
| | trend line only | +0.09 | +0.05 | +0.56 |
| shuffled real days | whole model | -0.20 | -0.23 | +0.21 |
| | network only | -0.29 | -0.31 | -0.11 |
| | trend line only | +0.07 | +0.05 | +0.60 |

**In plain words.**

- The lean against recent rises sits in the network part (-0.17 to -0.29).
- The trend line works the other way a little (+0.06 to +0.09). It carries the "price above its 1-year average means up" push (+0.56 to +0.60).
- This split was done on random charts only here. Whether real SPY's stronger lean also comes from the network part was not measured in E6. E7 later did it (section 7.5): on real SPY the network part is -0.51 and the trend line +0.12.

**Tiny example.** On a random chart that is clearly trending up, the trend line pushes the chance of up higher. The network part, which sees the recent rise, pushes it lower. The two partly cancel.

**Status.** Exploratory; plan locked before new forecasts.

Source: [TIMESFM_BEHAVIOUR.md](TIMESFM_BEHAVIOUR.md), section 6

### 7.5 What in real SPY makes it stronger: altered real charts (E7, 9A)

**What was asked.** Which property of real SPY charts amplifies the lean? Is it the volatility level, long trends, the up/down asymmetry, the direction of time, or the order of days?

**How it was done.** 1,500 real SPY windows of 256 days (window ends drawn from 2007 to 2018). Each window is turned into 8 altered versions, one forecast each. All forecasts use SPY only, price-level input, same read-out as before. The plan was locked before any new forecast (design SHA-256 starts `3c913ed4`, locked 2026-11-26 21:18 UTC). Nothing here is a confirmatory test.

"Range" = 95% range from resampling the 12 calendar years of window ends (1,000 resamples), so it allows for windows from the same year being alike.

How each background is made (each keeps the real window's start level):

- **shuffle**: the window's 255 daily returns in random order.
- **iid**: random normal days with the window's own mean and spread.
- **signflip**: the same size of every day's move but a random up/down sign (keeps volatile and calm stretches, drops direction).
- **mirror**: ups and downs swapped.
- **reverse**: days in backwards order.
- **block20**: the window cut into 20-day pieces and the pieces reordered.
- **rescale**: real shape at SPY-like volatility.
- **detrend**: the window's own average drift replaced by the SPY-like drift.

"Slope" = points of chance of up gained per 1 standard deviation (sd) of 20-day move, from a straight-line fit (negative = reversal lean). "Difference" = this background minus real on the same windows. "Share of gap closed" = (background - real) / (shuffle - real): 0 = same as real, 1 = as weak as shuffle.

5-day chance of up:

| Background | Lean with last 20 days [range] | Slope (points per sd) | Difference vs real [range] | Share of gap closed [range] |
|---|---|---|---|---|
| real SPY | -0.38 [-0.49, -0.28] | -4.1 | | |
| shuffle | -0.25 [-0.31, -0.19] | -2.3 | +0.13 [+0.02, +0.24] | 1 (by definition) |
| iid | -0.11 [-0.15, -0.08] | -1.0 | +0.27 [+0.19, +0.36] | 2.05 [1.4, 7.0] |
| signflip | -0.09 [-0.20, +0.02] | -0.8 | +0.30 [+0.21, +0.40] | 2.2 [1.3, 9.4] |
| mirror | -0.37 [-0.53, -0.17] | -6.5 | +0.01 [-0.11, +0.16] | 0.11 [-0.87, 2.7] |
| reverse | -0.37 [-0.57, -0.21] | -5.3 | +0.02 [-0.10, +0.13] | 0.12 [-0.65, 2.3] |
| block20 | -0.33 [-0.42, -0.26] | -4.5 | +0.05 [-0.05, +0.15] | 0.39 [-0.92, 0.95] |
| rescale | -0.35 [-0.46, -0.25] | -4.1 | +0.03 [-0.01, +0.08] | 0.25 [-0.16, 1.1] |
| detrend | -0.48 [-0.61, -0.31] | -7.1 | -0.10 [-0.15, -0.02] | -0.75 [-2.0, -0.22] |

Against the pre-specified labels:

- iid and signflip "remove most of the amplification".
- mirror, reverse and detrend "keep it".
- block20 (0.39) and rescale (0.25) fall in between, and their ranges include 0.
- The shuffle row is the reference, so it does not count as a finding.
- Tomorrow (h = 1) shows the same ordering (real -0.42, shuffle -0.20, iid -0.10, mirror -0.39, reverse -0.37, block20 -0.36, rescale -0.41, detrend -0.47).
- Rescale gives exactly the same chance of up as real (slope identical). So the model's answer does not depend on the volatility level of the chart. The small change in lean is only because the 20-day return is rescaled differently in each window.

**Where the lean sits inside the model** (real SPY, 20-day lean, 5 days): network part -0.51 [-0.64, -0.36], built-in trend line +0.12 [-0.01, +0.28]. As on random charts, the lean is in the network part, and much stronger there on real charts (shuffle -0.28, iid -0.24). The trend-line range includes 0, so a small trend-line effect may be noise.

**Does recent volatility explain the extra lean?** "lvr" = log of (spread of the last 20 daily returns / spread of the earlier 235). 0 = same, positive = recent wiggle bigger. The table shows the coefficient of the 20-day move in a joint straight-line fit with the 5-day move (points per sd); "with lvr" adds lvr as a third input. This is observational ("goes with"), not causal.

| Background | Correlation of 20-day move with lvr | 20-day coefficient without lvr [range] | with lvr [range] |
|---|---|---|---|
| real SPY | -0.48 | -2.95 [-4.72, -1.28] | -1.84 [-3.96, -0.16] |
| shuffle | -0.19 | -2.17 [-2.85, -1.54] | -2.01 [-2.70, -1.34] |
| iid | +0.02 | -1.38 [-1.97, -0.90] | -1.38 [-1.95, -0.88] |
| mirror | +0.46 | -4.73 [-7.89, -1.66] | -2.52 [-5.08, -0.11] |
| block20 | -0.35 | -2.73 [-3.76, -1.80] | -1.56 [-2.85, -0.45] |
| reverse | -0.18 | -3.72 [-6.55, -1.51] | -3.74 [-6.61, -1.56] |

**In plain words.**

- Real SPY has a lean of -0.38. Take away the order of days and it falls to -0.25. Take away fat tails and volatile/calm stretches too and it falls to -0.11.
- Turning every fall into a rise (mirror), running the history backwards, or cutting it into 20-day pieces barely changes it. So it is not that "falls come first", and the long trend in the history does not matter.
- In real SPY a big 20-day fall usually comes with a jump in recent wiggle (correlation -0.48). Once the model's response may also follow the wiggle, the coefficient shrinks about 40% (-2.95 to -1.84), but the ranges overlap a lot.
- The same shrink appears for mirror and block20, where the move and the wiggle are also tied together (in mirror the other way round). It does not appear for iid, shuffle or reverse. Reverse keeps the lean without any such link, so recent volatility is at most one of several routes.

**Tiny example.** With slope -4, a window whose last 20 days are 1 sd above normal gets a chance of up about 4 points lower than a flat window (say 54% instead of 58%). With the iid slope of -1 it would be 57%. If a window fell 5% in 20 days mostly on 3 very big down days, the model may be reacting as much to those big days as to the net fall.

**Status.** Exploratory; plan locked before new forecasts.

Source: [TIMESFM_BEHAVIOUR.md](TIMESFM_BEHAVIOUR.md), section 9 (9A)

### 7.6 Controlled inputs: net move x size of the daily swings (9B)

**What was asked.** If we set the last 20 days ourselves, does real SPY's background respond more strongly to a given net move than random backgrounds do? And how does the size of the daily swings ("wiggle") change the answer?

**How it was done.** For each window the last 20 daily returns are replaced by (their own day-to-day pattern) x v + the same small push every day. The 20-day net move is then c times the window's usual 20-day spread (c = -2 ... +2; for SPY about 5% per spread, so c = +-2 is about +-10%, an unusual chart). v = 0.5, 1 or 2 makes the daily wiggles half, equal or twice as big. The first 235 days are untouched. Backgrounds: real, shuffle, iid. Averages over 1,500 windows, 5-day chance of up.

R(v) = (average chance after c = +2) minus (after c = -2). V(c) = (average at v = 2) minus (average at v = 0.5). Both in points.

Average 5-day chance of up (%), wiggle as in the window (v = 1):

| Background | c = -2 | -1 | 0 | +1 | +2 |
|---|---|---|---|---|---|
| real SPY | 55.2 | 59.1 | 58.9 | 54.4 | 55.4 |
| shuffle | 54.0 | 57.5 | 55.3 | 51.5 | 52.4 |
| iid | 53.2 | 56.9 | 55.1 | 51.4 | 51.3 |

R(v) in points [range]:

| Background | v = 0.5 (calm) | v = 1 | v = 2 (big wiggle) |
|---|---|---|---|
| real SPY | +20.5 [+11.3, +30.0] | +0.3 [-7.1, +7.8] | -13.5 [-18.5, -8.3] |
| shuffle | +12.1 [+9.8, +14.5] | -1.6 [-3.3, +0.1] | -13.6 [-15.0, -12.0] |
| iid | +5.9 [+5.0, +6.7] | -1.9 [-2.8, -1.2] | -13.8 [-14.3, -13.4] |
| real minus shuffle | +8.4 [-0.1, +17.1] | +1.9 [-5.8, +9.7] | +0.1 [-5.2, +5.6] |
| real minus iid | +14.6 [+5.4, +24.0] | +2.1 [-5.5, +10.1] | +0.3 [-4.8, +5.7] |

V(c) in points [range] (volatility response):

| Background | c = -2 | -1 | 0 | +1 | +2 |
|---|---|---|---|---|---|
| real SPY | +22.1 [+19.6, +24.7] | +15.1 [+13.2, +17.2] | +4.6 [+3.0, +6.2] | -3.9 [-7.2, -0.6] | -11.9 [-16.4, -7.6] |
| shuffle | +15.8 [+14.7, +16.8] | +8.1 [+7.2, +9.0] | +1.5 [+0.7, +2.2] | -3.8 [-4.9, -2.8] | -9.9 [-11.1, -8.7] |
| iid | +10.6 [+9.9, +11.2] | +4.4 [+3.8, +5.0] | -0.1 [-0.7, +0.4] | -4.1 [-4.5, -3.7] | -9.2 [-9.6, -8.7] |
| real minus shuffle | +6.3 [+4.1, +8.6] | +7.0 [+5.5, +8.8] | +3.2 [+1.7, +4.4] | -0.1 [-2.9, +2.5] | -2.0 [-5.8, +1.2] |

Tomorrow (h = 1) results have the same signs and shape (for example R(0.5) +21.7 / +13.7 / +7.0 and R(2) -7.9 / -7.5 / -7.6 for real / shuffle / iid). A sanity check holds: for the 749 of the 1,500 real windows whose end date is in the cached SPY-only forecasts (2013 to 2018), the new forecast equals the cached one (largest quantile difference 0.0).

**In plain words.**

- The pre-specified test "R(1) on real is not larger than on shuffle or iid" holds. At normal wiggle the response to the net move is about zero on all three backgrounds (+0.3, -1.6, -1.9). The real-minus-shuffle difference (+1.9 [-5.8, +9.7]) may be noise. So the extra lean is not a stronger response to the net move itself.
- What changes everything is the wiggle. With calm wiggle (v = 0.5) a big rise makes the chance of up higher: a clean trend, it expects more. With big wiggle (v = 2) a big rise makes it lower. This holds on all backgrounds.
- Real SPY backgrounds react more to the wiggle than random ones when the chart is flat or has fallen (V(0) +4.6 vs +1.5 and -0.1; V(-2) +22 vs +16 and +11). They also react more positively to a big rise at calm wiggle (R(0.5) +20.5 vs +5.9 for iid).
- The pre-specified reading ("V(c) on real clearly positive and the coefficient shrinks when lvr is added") is only partly met. V is clearly positive for flat and falling charts, but it turns negative for rising charts (-3.9 at c = +1).
- Caution: the curve at v = 1 is not a straight line (real: 55 at -2, 59 at -1, 59 at 0, 54 at +1, 55 at +2). So R from the two ends hides the reversal between -1 and +1. The spread c = -1 vs +1 is 4.7 points for real, 6.0 for shuffle and 5.5 for iid (no ranges computed, not in the plan), again not larger on real.

Reading (not tested): TimesFM seems to judge the move against the size of the recent wiggle. A move small compared with the wiggle reads as a swing that reverts. A move big compared with calm wiggle reads as a trend. The negative V on rising charts fits a world where falls come with a growing wiggle and the model answers "after a violent fall, a bounce", while a calm rise gets "continues".

**Tiny example.** Take a window whose last 20 days fell about 10% net. With calm daily wiggle (half the normal size) TimesFM gives about 42% chance of up in 5 days. With double the normal wiggle, about 64%. Same net fall.

**Status.** Exploratory; plan locked before new forecasts. Edited charts (c = +-2, v = 0.5 or 2) are unusual. This part shows how the model reacts to such inputs, not how real markets behave. "Makes" is used only here, because here we set the input.

Source: [TIMESFM_BEHAVIOUR.md](TIMESFM_BEHAVIOUR.md), section 9 (9B)

### 7.7 Which real windows respond more strongly (9C)

**What was asked.** Among the real windows, which properties go with a stronger or weaker reversal response?

**How it was done.** Response of a window = (chance of up after c = +2) minus (after c = -2), v = 1, 5 days. It averages 0.3 points with a spread (sd) of 22 points between windows. Positive = after a rise it expects more up (no reversal). Negative = reversal. We took the Spearman correlation of this response with properties of the window's untouched first 235 days. VR(20) is the variance ratio at 20 days: 1 = random walk, below 1 = the chart gives back its 20-day moves. Here it is computed on 11 non-overlapping 20-day sums of days 16 to 235.

| Property of the window | Spearman with response [range] | Typical value (mean) |
|---|---|---|
| volatility level (sd of daily returns) | +0.37 [+0.09, +0.61] | 1.1% |
| max drawdown (deepest fall from a peak, in daily-sd units) | +0.39 [+0.12, +0.61] | 12.6 |
| excess kurtosis (fat tails; 0 = normal) | +0.23 [-0.02, +0.42] | 2.6 |
| skewness (negative = more big falls than big rises) | +0.19 [-0.10, +0.47] | -0.39 |
| drift (mean daily return) | -0.16 [-0.41, +0.14] | 0.03% |
| price at day 236 vs window average (sd units) | -0.16 [-0.45, +0.13] | 6.0 |
| volatility clustering (autocorrelation of absolute returns, lag 1) | +0.09 [-0.17, +0.32] | 0.13 |
| variance ratio VR(20) | +0.06 [-0.02, +0.16] | 0.70 |

**In plain words.**

- Windows with big daily swings and deep drawdowns respond with less reversal (more "continues up after a rise") to the same standardized move. Spearman +0.37 and +0.39, ranges above 0. The two properties overlap, so they are probably one effect.
- The other six ranges include 0, so those links may be noise.
- Whether the window itself mean-reverts (VR) makes no visible difference (+0.06).
- Descriptive only, no causal claim.

Reading (not tested): the same standardized edit may look more like a trend in a choppy window.

**Tiny example.** A window whose days typically move 2% responds with less reversal than one whose days typically move 0.7%, for the same standardized move. We did not measure by how much in points.

**Status.** Exploratory; plan locked before new forecasts. Weakly pinned down.

Source: [TIMESFM_BEHAVIOUR.md](TIMESFM_BEHAVIOUR.md), section 9 (9C)

### 7.8 The chart's own back-and-forth (9E, post-hoc)

**What was asked.** Does how much a chart gives back its own moves explain the lean?

**Status.** Chosen after seeing 9A to 9C, so read it as a lead, not a test. It is not in any plan. No new forecasts: the part-A forecasts (5-day chance of up) are regrouped.

**How it was done.** "Back-and-forth" is measured by the variance ratio VR(20) of the untouched days 16 to 235 of each window. 1 = like a random walk. Below 1 = the chart tends to give back its 20-day moves (at 0.5 the 20-day moves are, in variance, only half as big as a random walk with the same daily moves would give). Above 1 = the chart trends.

**Fact 1.** The altered charts that keep the lean in 7.5 are exactly the ones that keep real SPY's back-and-forth. The ones that lose the lean have none. Typical (median) VR(20): real, mirror, reverse and detrend 0.64 to 0.65, block20 0.67; shuffle 0.92, iid 0.91, signflip 0.93.

**Fact 2.** The lean inside groups of windows with similar back-and-forth [range] (number of windows):

| VR(20) of the window | real SPY | shuffle | iid | signflip |
|---|---|---|---|---|
| below 0.45 (strong back-and-forth) | -0.39 [-0.56, -0.22] (280) | -0.58 [-0.70, -0.42] (103) | -0.42 [-0.59, -0.27] (104) | -0.33 [-0.45, -0.21] (172) |
| 0.45 to 0.65 | -0.36 [-0.47, -0.25] (483) | -0.42 [-0.50, -0.34] (232) | -0.28 [-0.36, -0.22] (262) | -0.17 [-0.33, -0.00] (239) |
| 0.65 to 0.85 | -0.38 [-0.52, -0.23] (342) | -0.32 [-0.44, -0.16] (313) | -0.28 [-0.39, -0.17] (281) | -0.14 [-0.28, +0.01] (241) |
| 0.85 to 1.1 (like a random walk) | -0.42 [-0.55, -0.28] (257) | -0.24 [-0.34, -0.17] (342) | +0.05 [-0.06, +0.15] (332) | -0.06 [-0.16, +0.03] (304) |
| above 1.1 (trending) | -0.35 [-0.49, -0.18] (138) | -0.04 [-0.14, +0.05] (510) | +0.09 [+0.03, +0.16] (521) | +0.07 [-0.07, +0.21] (544) |

Splitting each background at its own median VR(20), lean of the more back-and-forth half minus the other half: shuffle -0.26 [-0.37, -0.13], iid -0.41 [-0.49, -0.31], signflip -0.22 [-0.30, -0.16], real +0.01 [-0.11, +0.11].

**In plain words.**

- On random charts, TimesFM's lean depends on how much that particular chart gives back its moves. A random chart that swings back and forth strongly gets about the same lean as real SPY (about -0.4). A random chart that trends gets none.
- Most real SPY windows do swing back and forth (typical VR 0.64 against about 0.92 for random charts). So this explains a large part of the gap.
- Two things did not fit at the time and stayed open. (1) Real SPY windows that do not swing back and forth at the 20-day scale still got the full lean (-0.35 to -0.42). (2) In 7.6, real backgrounds did not respond more strongly than random ones to a move we imposed. A possible reason, not tested: the imposed straight-line edit does not look like the chart's own swings.
- Section 7.9 re-examines point (1) with a steadier measure.

Reading (not tested): TimesFM looks at how the chart behaved inside its own 256 days and expects more of the same ("this chart gives back its moves, so after a rise expect a fall").

**Tiny example.** Two random charts both rose 5% in the last 20 days. For the one whose history kept giving back its monthly gains, the rise clearly lowers TimesFM's chance of up. For the one whose history kept trending, the rise changes it little.

**Limits.** Chosen after seeing the results. VR(20) from 11 sums per window is noisy. The bin edges were set by the analyst. Ranges come from 1,000 resamples of only 12 years. Windows overlap.

Source: [TIMESFM_BEHAVIOUR.md](TIMESFM_BEHAVIOUR.md), section 9 (9E)

### 7.9 E8: a steadier measure, candidate carriers, and altered backgrounds (10A-10C)

**What was asked.** In real windows that do not give back their moves, what still carries the lean?

**Plan and status.** The plan was locked before any new forecast (design SHA-256 starts `a77830c0`, locked 2026-11-29 07:44 UTC). Exploratory, no multiple-testing correction. Same 1,500 windows, same SPY-only price-level input, same lean, same kind of range as in 7.5. Part A reuses cached E7 forecasts (no new forecasts). Part B has 7 new backgrounds (10,500 forecasts plus 64 sanity forecasts).

**Main findings in one paragraph.** Most of the "something else" left open in 7.8 was the measuring stick. Only 152 of 1,500 real windows (10%) are random-walk-like by a steadier measure, against about 60% of random charts. Those 152 lean about 0. At equal back-and-forth, real SPY and random charts lean about the same. Inside the windows that give back their moves least, no window property meets the pre-set carrier rule. Altering the older 235 days only cuts the lean by about a third.

#### 7.9a A steadier back-and-forth measure (10A)

Measures, on the untouched first 235 days of each chart:

- **VR(k)** = variance of overlapping k-day sums / (k x variance of daily returns), with the Lo-MacKinlay small-sample correction. 1 = random walk. Below 1 = the chart gives back its moves. k = 5, 10, 20, 40, 60.
- **GVR** = geometric mean of VR(10), VR(20), VR(40). A steadier number than 7.8's VR(20).
- **AC1** = lag-1 autocorrelation of daily returns.

Real windows: median GVR 0.66 (5th to 95th percentile 0.54 to 0.91). Shuffle, iid and signflip: median 0.92.

Measurement check: the Spearman of the 7.8 VR(20) with GVR is only +0.33 (the overlapping VR(20) and GVR agree at +0.83). Of the 395 windows with the 7.8 VR(20) at or above 0.85, only 79 have GVR at or above 0.85, and their median GVR is 0.71.

Lean (5-day chance of up vs last 20 days) by GVR bin, each chart grouped by its own GVR [range] (number of windows):

| GVR of the chart | real SPY | shuffle | iid | signflip |
|---|---|---|---|---|
| below 0.45 | 5 windows, too few | 27, too few | 23, too few | 54, too few |
| 0.45 to 0.65 | -0.45 [-0.63, -0.33] (707) | -0.59 [-0.67, -0.51] (197) | -0.44 [-0.54, -0.37] (221) | -0.26 [-0.42, -0.12] (248) |
| 0.65 to 0.85 | -0.38 [-0.55, -0.16] (636) | -0.36 [-0.48, -0.28] (368) | -0.29 [-0.35, -0.23] (387) | -0.22 [-0.34, -0.07] (335) |
| 0.85 to 1.1 (random-walk-like) | -0.03 [-0.32, +0.29] (152) | -0.21 [-0.32, -0.06] (454) | -0.02 [-0.07, +0.03] (418) | -0.03 [-0.18, +0.10] (386) |
| above 1.1 (trending) | none | +0.04 [-0.02, +0.10] (454) | +0.26 [+0.18, +0.33] (451) | +0.15 [-0.01, +0.29] (477) |
| all windows | -0.38 [-0.49, -0.27] | -0.25 [-0.30, -0.19] | -0.11 [-0.15, -0.08] | -0.08 [-0.20, +0.03] |

Same windows, with group membership fixed by the real window's GVR (lean [range]; difference = background minus real, positive = the background leans less). G = the top 40% of real windows by GVR (GVR at or above 0.69; 600 windows; a pre-set fallback because fewer than 200 windows had GVR at or above 0.85). G0 = the 152 windows with GVR at or above 0.85 (a small secondary group). REST = the other 900.

| Group of real windows | real | shuffle | iid | signflip |
|---|---|---|---|---|
| G (600) | -0.28 [-0.47, -0.10] | -0.25 [-0.31, -0.19]; diff +0.02 [-0.16, +0.25] | -0.13 [-0.19, -0.06]; diff +0.14 [-0.05, +0.34] | -0.14 [-0.24, +0.00]; diff +0.14 [+0.03, +0.29] |
| G0 (152) | -0.03 [-0.32, +0.29] | -0.31 [-0.37, -0.20]; diff -0.28 [-0.65, +0.10] | +0.01 [-0.10, +0.27]; diff +0.03 [-0.27, +0.43] | -0.15 [-0.24, +0.01]; diff -0.13 [-0.41, +0.29] |
| REST (900) | -0.44 [-0.58, -0.33] | -0.25 [-0.36, -0.17]; diff +0.19 [+0.07, +0.28] | -0.09 [-0.17, -0.05]; diff +0.35 [+0.27, +0.45] | -0.06 [-0.20, +0.07]; diff +0.38 [+0.25, +0.53] |

The pre-set label for G (5 days) is "partly": the real lean is -0.28 with a range below 0, but the iid-minus-real range includes 0. Tomorrow's results agree (real G -0.32 [-0.50, -0.13], shuffle -0.18, iid -0.11).

**In plain words.**

- By the steadier measure, real SPY windows are much less like a random walk than 7.8 suggested. The few that are do not lean (-0.03), the same as random-normal charts that are random-walk-like.
- Where real and random charts have similar GVR, they lean about the same (bins 0.45 to 0.85: real -0.45 and -0.38, shuffle -0.59 and -0.36, iid -0.44 and -0.29).
- The ranges are wide (one range, [-0.32, +0.29], contains both 0 and -0.3). This does not prove an extra carrier is absent. It only says nothing in these numbers needs one.
- Limit: group G is chosen by the real window's own GVR, which is itself noisy. Shuffle and iid versions of the same windows have a higher GVR in G (median 0.92 to 0.97 against 0.76 for real), so their weaker lean is partly the GVR gap, not only the order of days.

Reading (not tested beyond the 79-of-395 overlap): the "VR about 1 still leans -0.42" of 7.8 may mostly come from the noisy measure putting back-and-forth windows into the random-walk bin.

**Tiny example.** A real window whose 11 non-overlapping sums happen to look flat (7.8 VR(20) = 1.0), while its overlapping sums at 10, 20 and 40 days say 0.6, is a window that gives back its moves. TimesFM leans against its last move like in any back-and-forth chart. The windows that really sit near 1 are the ones with no lean.

#### 7.9b Candidate carriers inside group G (10B)

For each candidate window property: the lean in the high half minus the low half (median split inside G, 600 windows) [range], and the 20-day coefficient of the joint fit with the 5-day move after adding the candidate (points per sd; without any candidate it is -3.22 [-5.59, -1.40]). The shrink is in percent (negative = it grows). A "carrier" needs a range excluding 0 and a 25% shrink. Observational ("goes with"), 5 days.

| Candidate (real window) | Lean high half minus low half [range] | 20-day coefficient with candidate (shrink) | Pre-set label |
|---|---|---|---|
| lvr (log of sd of last 20 days / sd of earlier 235) | -0.56 [-0.68, -0.29] | -2.73 (15%) | goes with the lean |
| lag-1 autocorrelation of daily returns | -0.37 [-0.59, -0.08] | -3.25 (-1%) | goes with the lean |
| excess kurtosis | +0.38 [+0.01, +0.64] | -3.23 (0%) | goes with the lean |
| volatility level (sd of daily returns) | +0.40 [+0.09, +0.63] | -3.33 (-3%) | goes with the lean |
| drawdown at window end (sd units) | -0.29 [-0.65, +0.25] | -2.66 (17%) | no visible link |
| VR(5), short scale | -0.18 [-0.51, +0.20] | -3.28 (-2%) | no visible link |
| efficiency of the last 20 days | -0.08 [-0.25, +0.11] | -3.50 (-9%) | no visible link |
| final price vs mean of first 236 (sd units) | -0.09 [-0.55, +0.43] | -4.10 (-27%) | no visible link |
| skewness | +0.06 [-0.31, +0.42] | -3.24 (-1%) | no visible link |
| volatility clustering (autocorr of absolute returns) | +0.15 [-0.25, +0.50] | -3.20 (1%) | no visible link |

Reference on all 1,500 windows: lvr -0.25 [-0.42, -0.05], with the coefficient shrinking from -2.95 to -1.84 (38%, so "a carrier", as in 7.5). AC1 -0.20 [-0.33, -0.01], efficiency -0.18 [-0.29, -0.04] and volatility level +0.23 [+0.02, +0.44] "go with the lean". The others show no visible link. Tomorrow results inside G have the same signs and labels, except excess kurtosis (+0.38 [-0.02, +0.62], "no visible link").

**In plain words.**

- Inside the windows that give back their moves least, no candidate meets the carrier rule.
- Four go with the lean. Windows whose last 20 days are jumpier than before (lvr), and windows with a more positive lag-1 autocorrelation, lean more. Calmer windows with thinner tails lean more (the last two repeat 7.7: volatile windows respond with less reversal).
- Adding lvr shrinks the 20-day coefficient by only 15% inside G, against 38% on all windows. So the recent-wiggle route is weaker once the back-and-forth is held roughly fixed.

Reading (not tested): lvr and the lag-1 autocorrelation might be partial stand-ins for the same back-and-forth that GVR tries to measure (within G their Spearman with GVR is -0.25 and +0.18).

**Tiny example.** Inside G the median lvr is -0.24 (the last 20 days have 79% of the earlier daily spread). The half of windows above it (last 20 days relatively jumpier) leans -0.51. The half below it (relatively calmer) leans +0.05. A median split only sorts windows and says nothing about why.

#### 7.9c Altering the background (10C)

Seven backgrounds, each built from the real window's own returns, same start level:

- **inblock20 / inblock5**: days shuffled inside 20- or 5-day blocks aligned to the window end (keeps every aligned block sum).
- **iaaft**: a surrogate (IAAFT) that keeps the exact set of daily returns and about the same linear autocorrelation at all lags, and removes volatility clustering and other non-linear order (100 iterations).
- **volnorm**: each return divided by an EWMA volatility estimate (lambda 0.94, using only earlier days), then rescaled to the window's own mean and spread. It keeps signs and order and removes volatile and calm stretches.
- **oldpart_reverse / oldpart_mirror / oldpart_shuffle**: the last 20 days stay real. The older 235 returns are reversed in time / swapped up and down around their own mean / shuffled.

Lean = Spearman of the 5-day chance of up with the background's own last 20-day move. Difference = background minus real on the same windows (positive = leans less). "Share" = difference / (shuffle minus real), with the E7 shuffle as reference. All 1,500 windows: real -0.38 [-0.49, -0.27], shuffle -0.25, gap +0.13 [+0.01, +0.23]. Group G: real -0.28 [-0.47, -0.10], shuffle -0.25, gap +0.02 [-0.16, +0.25].

| Background | ALL: lean [range] | ALL: difference vs real [range] | ALL: share of gap closed (label) | G: lean [range] | G: difference vs real [range] |
|---|---|---|---|---|---|
| inblock20 | -0.34 [-0.44, -0.25] | +0.04 [-0.00, +0.08] | 0.28 (in between) | -0.22 [-0.39, -0.04] | +0.06 [-0.00, +0.12] |
| inblock5 | -0.36 [-0.46, -0.28] | +0.02 [-0.02, +0.06] | 0.12 (keeps it) | -0.23 [-0.40, -0.08] | +0.05 [-0.02, +0.10] |
| iaaft | -0.39 [-0.51, -0.26] | -0.01 [-0.08, +0.05] | -0.04 (keeps it) | -0.45 [-0.55, -0.34] | -0.18 [-0.35, -0.01] |
| volnorm | -0.32 [-0.46, -0.20] | +0.06 [-0.03, +0.14] | 0.44 (in between) | -0.31 [-0.52, -0.11] | -0.04 [-0.17, +0.09] |
| oldpart_reverse | -0.26 [-0.39, -0.13] | +0.12 [+0.04, +0.23] | 0.93 [0.18, 5.8] (removes) | -0.17 [-0.39, +0.11] | +0.11 [-0.01, +0.25] |
| oldpart_mirror | -0.24 [-0.33, -0.15] | +0.14 [+0.06, +0.24] | 1.08 [0.51, 4.5] (removes) | -0.27 [-0.41, -0.09] | +0.01 [-0.11, +0.15] |
| oldpart_shuffle | -0.24 [-0.31, -0.17] | +0.14 [+0.02, +0.27] | 1.06 [0.44, 2.0] (removes) | -0.40 [-0.48, -0.32] | -0.12 [-0.28, +0.02] |

The plan's labels are "removes the residual lean" (range of the difference above 0 and share at least 0.5) and "keeps it" (share at most 0.2). In ALL they apply to the whole amplification over shuffle, since that is what the share measures. In G the reference gap is not clear, so the plan gives no label there (the shares, from -7.5 to +4.5, are meaningless). Tomorrow results in ALL: inblock20 +0.12 [+0.06, +0.17], inblock5 +0.07, iaaft +0.06 [-0.05, +0.13], volnorm +0.08, the three old-part edits +0.18 to +0.20 (ranges above 0).

What each background did to the back-and-forth and volatility measures (median over all 1,500 windows; real: GVR 0.66, AC1 -0.052, |lvr| 0.34, correlation of 20-day move with lvr -0.49):

- inblock20 GVR 0.73; inblock5 0.68.
- iaaft GVR 0.67, AC1 -0.057, |lvr| 0.18, correlation -0.13.
- volnorm GVR 0.75, |lvr| 0.20, correlation -0.50. So volnorm took out volatile and calm stretches but not the link between a fall and a jump in recent volatility (expected from a construction check done before locking).
- oldpart_reverse and oldpart_mirror 0.66, exactly the same GVR as real, since reversing or mirroring does not change any sum's variance.
- oldpart_shuffle 0.94.
- IAAFT, as designed, moves the last 20-day move away from the real one (lean against the real window's own move +0.09 [+0.02, +0.17]), so its lean is measured against its own move.

**Old-style read-out.** This is the Pearson correlation over the 1,500 windows of the median 5-day forecast move with the last 20-day move (not the lean): real -0.47 [-0.69, -0.27]; older part reversed -0.17 [-0.45, +0.05]; mirrored -0.08 [-0.34, +0.08]; shuffled -0.24 [-0.35, -0.15]. For comparison, E7's whole-window shuffle -0.29 [-0.33, -0.24], mirror -0.45 [-0.63, -0.22], reverse -0.36 [-0.62, -0.14].

**In plain words.**

- The lean does not need volatility clustering or the link between falls and jumps in volatility. IAAFT removes most of that link (correlation -0.49 to -0.13) and the lean stays at -0.39. Volnorm gives -0.32, with a difference to real whose range includes 0.
- The order of days inside a week or a month is not needed (inblock5, inblock20 keep -0.36, -0.34).
- What matters is the older history in its real order and direction compared with the last 20 days. With the last 20 days real and the older 235 days reversed or mirrored, the lean falls from -0.38 to -0.26 and -0.24 (range of the difference above 0), although the chart's GVR is exactly unchanged. So the older part's own back-and-forth is not what carries it. It does not go to 0: about a third of the lean is lost, not all of it.
- Shuffling the older part gives -0.24, the same as shuffling the whole window in E7 (-0.25). There the lean is lost together with the back-and-forth (GVR 0.94).
- In group G the same edits move the lean by amounts mostly smaller than their ranges (reverse +0.11, mirror +0.01, shuffle -0.12). IAAFT makes it stronger (-0.45, difference -0.18 [-0.35, -0.01]). With only 600 windows and a weak starting lean (-0.28) this part is not decisive.

Reading (not tested): IAAFT keeps the linear autocorrelation of all lags (GVR 0.76 in G, as for real) while removing volatility clustering. Its stronger lean in G may be because the surrogate's move and wiggle behave like a cleaner back-and-forth chart.

**Reconciliation with the first cause hunt (7.2).** The older hunt altered only the older 235 days and read the correlation of the median 5-day forecast move with the past 20-day move (detrending off, 2019-2025 test days): real -0.64, older part reversed 0.00, mirrored -0.11, shuffled -0.38. With that same read-out on E8's windows (2007-2018, detrending as shipped) real is -0.47, reversed -0.17 [-0.45, +0.05], mirrored -0.08 [-0.34, +0.08], shuffled -0.24 [-0.35, -0.15].

- The two now agree in direction and roughly in size. Reversing or mirroring the older part removes most of that correlation (64% and 83% here; 100% and 83% there). Shuffling removes less (49% here, 41% there).
- The older values for real, reversed and mirrored lie inside the E8 ranges. The older shuffled value (-0.38) is just outside the E8 range (-0.35 to -0.15).
- With E7's own measure (lean of the chance of up) the three edits look alike (-0.24 to -0.26, ranges overlap) and remove about a third, not most, of the lean.
- Why 7.5 saw "reverse and mirror keep the lean": 7.5 altered the whole window, last 20 days too. The lean needs the older history and the last 20 days to match as in a real chart. A whole-window mirror or reverse keeps that match (the older study also found whole-window flipping keeps -0.66). Altering only the older part breaks it.
- This reading is supported by E7's whole-window mirror -0.37 and reverse -0.37 against E8's older-part-only -0.24 and -0.26. But the data period, the detrending setting and a single seed also differ between the two studies and were not separated.

**Tiny example.** Take a window whose last 20 days rose 3%. Replace its older 235 days with the same days played backwards. TimesFM's lean after that rise loses about a third (from -0.38 to about -0.25 on average over windows), although the chart's back-and-forth measure is identical. If we only shuffle the order of days inside each week, the lean stays (-0.36).

**Status.** Exploratory; plan locked before new forecasts.

Source: [TIMESFM_BEHAVIOUR.md](TIMESFM_BEHAVIOUR.md), section 10 (10A-10C)

### 7.10 Counts, limits and deviations

**E7 (9D).**

- Forecasts: part A 9 x 1,500 = 13,500; part B 3 x 15 x 1,500 = 67,500; total 81,000. No multiple-testing correction.
- The 1,500 windows overlap heavily (about half of all 2007-2018 days are window ends), so they are not independent. There are only 12 calendar years as clusters, so ranges are rough. One seed.
- Edited charts (c = +-2, v = 0.5 or 2) are unusual. Part B shows how the model reacts to such inputs, not how markets behave.
- "Goes with" in 7.5 and 7.7 is observational. "Makes" is used only in 7.6, where we set the input.
- Deviations from the plan, all small: VR(20) uses days 16 to 235 (11 non-overlapping sums); "without lvr" and "with lvr" are fits of standardized moves; paired bootstrap differences and a sanity CSV were added; one shared set of 1,000 year resamples is used for every range; the "share of gap closed" range is very wide when the gap is small in a resample, so read it with care.

**E8 (10D).**

- New forecasts: 7 x 1,500 = 10,500, plus 64 sanity forecasts. Part A reuses 4 x 1,500 cached E7 forecasts. For the 64 windows, the new forecast of the unaltered input equals the cached E7 real forecast (largest quantile difference 0.0).
- No multiple-testing correction. Groups G0 and REST and the tomorrow results are secondary.
- Limits: windows overlap and come from 12 years; one seed per random background; GVR from 235 returns is still noisy (a random-walk chart has a 5th to 95th percentile of about 0.5 to 1.6); only 152 real windows have GVR at or above 0.85. Backgrounds that change the order of days also change GVR, so a change in lean cannot be assigned to GVR or to order alone. Shares of the gap are very unstable in G.
- Deviations: the pre-set fallback for the main group applied (G = top 40%). Before locking, the plan was extended with a check of volatility measures for every background. After the first full analysis only the figure layout changed.

**Earlier parts (E1-E6, section 8).**

- Exploratory, no multiple-testing correction. E4 examined 50 numbers (5 sources x 5 measures x 2 horizons), E5 56 averages, E6 90 links.
- E3 and E4 use one seed. The GARCH simulation uses the SPY average daily return as its drift (0.028% instead of 0.076% fitted), to match drift as asked; the other GARCH parameters are fitted.
- All stated links are about what TimesFM outputs, not about markets.

Source: [TIMESFM_BEHAVIOUR.md](TIMESFM_BEHAVIOUR.md), sections 8, 9 (9D) and 10 (10D)

**Putting it together.** What is known: TimesFM-3 as released leans against recent moves, and on 2019-2025 that lean does not match what SPY did next. The lean is not caused by the built-in detrending. It is produced by the network part, with the trend line pushing slightly the other way. It is modest on random charts and about 2 to 4 times stronger on real SPY charts. It does not depend on the volatility level of the chart, on long trends, on up/down asymmetry or on the direction of time. It is mostly gone when every day gets a random up/down sign, and shuffling the days cuts it by about a third. Real SPY charts tend to give back their monthly moves, and TimesFM leans against a move more when the chart it sees does that. Random charts that do this strongly lean about as much as real SPY, and by the steadier GVR measure real and random charts with the same back-and-forth lean about the same. What is still open: no single window property was found that carries the lean inside real windows that give back their moves least. The lean needs the older history and the last 20 days to match as in a real chart. Altering only the older 235 days removes about a third of it, not all, and the exact trigger in that older history is not named. When we set the input ourselves, the answer depends strongly on the size of the daily swings: calm swings read as a trend that continues, big swings as a swing that reverts. The ranges are wide, the windows overlap, and everything here was decided after the test result was known, so these are leads about what TimesFM outputs, not tests and not statements about markets.

---

## 8. What we did not show

- What TimesFM's network reacts to in 2020 and 2022, and why tomorrow's score was low in 2024.
- What TimesFM learned in pretraining. We did not inspect its training data or its attention.
- Whether something other than the chart's own back-and-forth also feeds the habit. E8 (section 7.9) does not need a second cause, but its ranges are wide.
- Whether fine-tuning TimesFM on our data would help. We did not try it. Published studies find that zero-shot TimesFM is no better than a simple baseline for direction. Its good results come after fine-tuning, or on volatility and risk instead of direction ([TIMESFM_REPORT.md](TIMESFM_REPORT.md), "What other studies found").

---

## Map of the files

| File | Question | One-line answer | Status |
|---|---|---|---|
| [TIMESFM_REPORT.md](TIMESFM_REPORT.md) | Can TimesFM-3, as released, call SPY's direction? Plus each year, the first cause hunt and published studies | No. Below a coin flip; worse than our simple model for the next 5 days | Main test pre-registered; the rest exploratory |
| [TIMESFM_OTHER_ASSETS.md](TIMESFM_OTHER_ASSETS.md) | Is it better on QQQ, gold or bonds? | No | Same setup as the main test |
| [TIMESFM_DRIFT.md](TIMESFM_DRIFT.md) | Can a correction layer rescue it? Why did the layer help? | No real rescue. The gain comes from a volatility gauge (tomorrow) and from 2022 (next 5 days) | Pre-registered; section 7 exploratory |
| [TIMESFM_VIX.md](TIMESFM_VIX.md) | Does the VIX help, alone or on top of the drift layer? | No | Pre-registered; follow-up exploratory |
| [TIMESFM_VS_CHRONOS.md](TIMESFM_VS_CHRONOS.md) | Is Chronos-2 better? Why do they bet differently? | Same skill; the input type decides the bet | Exploratory |
| [TIMESFM_ROOT_CAUSE.md](TIMESFM_ROOT_CAUSE.md) | Is the network the problem? What does our model see that TimesFM does not? | No defect found; SPY's own past holds almost no signal | Exploratory (section 8 plan locked) |
| [TIMESFM_BEHAVIOUR.md](TIMESFM_BEHAVIOUR.md) | How does TimesFM use the side series? Where does its turn bet come from? | It reads them, but not usefully; the turn bet follows how much the chart gives back its moves | Exploratory (plans locked before each new forecast) |
| [../timestral/TIMESTRAL_REPORT.md](../timestral/TIMESTRAL_REPORT.md) | Is Mistral's Timestral-209M better? | No; coin flip, follows the trend | Pre-registered |
| [slides/timesfm3_slides.pdf](slides/timesfm3_slides.pdf) | The talk (18 slides) | Every number on it is checked by `slides/check_numbers.py` | |
| [timesfm_eli5.md](timesfm_eli5.md), [timesfm_terms_explained.md](timesfm_terms_explained.md) | Plain-language explainers (Traditional Chinese) | | |
| [README.md](README.md) | Environment and how to re-run the main study | | |

Pre-registration and plan files: [timesfm_preregistration.md](timesfm_preregistration.md), [timesfm_drift_preregistration.md](timesfm_drift_preregistration.md), [timesfm_vix_preregistration.md](timesfm_vix_preregistration.md), [timesfm_vixdrift_preregistration.md](timesfm_vixdrift_preregistration.md), [timesfm_vs_chronos_ctrl_design.md](timesfm_vs_chronos_ctrl_design.md), [timesfm_rootcause2_plan.md](timesfm_rootcause2_plan.md), [timesfm_behaviour_plan.md](timesfm_behaviour_plan.md), [timesfm_behaviour_e7_plan.md](timesfm_behaviour_e7_plan.md), [timesfm_behaviour_e8_plan.md](timesfm_behaviour_e8_plan.md).
