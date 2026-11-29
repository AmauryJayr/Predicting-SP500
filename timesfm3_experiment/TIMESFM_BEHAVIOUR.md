# How TimesFM-3 behaves: side series and the reversal lean (exploratory)

Status: exploratory. The 2019-2025 test period was already seen in earlier studies, so nothing here is a confirmed result. The plan was locked before any new forecast (`timesfm_behaviour_plan.md`, `results/timesfm_behaviour_lock.json`). All numbers come from the saved CSVs in `results/timesfm_behaviour_*.csv`. A sentence that starts with "Reading:" is my interpretation, not something the experiment measured. Numbers of comparisons are in section 8.

## In short

- TimesFM really uses the 15 side series. Removing all of them changes its up/not-up call on about 25% of days (next day) and 19% (5 days). VIX is the most influential single series, then QQQ and XLK (tech), XLE (energy) and IWM (small companies).
- It reads the timing of the side series, not just their presence. When each side series is replaced by a window from a random other date, the forecast changes about as much as when all side series are removed.
- The side series push its chance of up in a pattern: more up when tech (QQQ, XLK) or bonds (TLT) did well recently, more down when energy, industrials or financials did well. But this push has no link with what happened next (link -0.04 and +0.01, where 0 = none), so accuracy does not improve (test AUC 0.482 vs 0.501 without them next day; 0.459 vs 0.453 for 5 days; 0.5 is a coin flip).
- On made-up data, TimesFM needs a very strong clean signal before it uses another series well. When x predicts the next day with AUC 0.70 it gains a little (0.516 vs 0.498); at 0.80 it gains more (0.555) but a simple in-window regression already gets 0.804, and at 0.90 TimesFM gets 0.62. Real cross-asset signals are far weaker than that.
- The reversal lean (after a rise, expect a fall) is only partly built in. On 4,000 random charts per type it is modest: after a 20-day rise the chance of up is lower by about 5 points between a -5% and +5% move. On real SPY history the same move changes it by 5 to 9 points, and across real days the lean is about 2 to 4 times stronger than on random charts.
- Inside the model, the lean toward reversal comes from the network part. The built-in trend line (used on about 22% of the random charts) only adds a "price above its 1-year average means up" push.
- What makes the lean stronger on real SPY (E7, section 9): not the volatility level, not trends longer than about 20 days, not the up/down asymmetry ("falls come with jumpy days") and not the direction of time, because altered real charts that change those keep the lean. It sits in the real order of up and down days within a few weeks: giving every real day a random up/down sign removes it, shuffling the days cuts it by about a third. A check added after the results (9E, not in the plan) points to one ingredient: real SPY charts tend to give back their monthly moves, and TimesFM leans against a move more when the chart it sees does that (random charts that do it strongly lean as much as real SPY). It is not the whole answer: real SPY charts that do not give back their moves still lean as strongly. When we set the input ourselves, a move with calm daily swings is read as a trend that continues and one with big swings as a swing that reverts.

## 0. Setup and check

I reproduced 30 test dates with my own direct calls: SPY plus 15 side series against the stored `multi` forecasts, and SPY only against the stored SPY-only forecasts. Maximum difference between the quantiles: 0.0 in both cases (`results/timesfm_behaviour_repro.csv`). Speed on this CPU: about 0.3 s per forecast with the side series, 0.02 to 0.04 s without. Runtimes: E1 about 95 min of compute (22 variants x 800 days; the machine was suspended for several hours in the middle, which does not change results), E3 22 min, E5 12 min, E4 and E6 6 min together.

All chances are TimesFM's "P(up)" (same read-out as the earlier studies). "Points" means percentage points of that chance.

## 1. E1: which side series does it listen to?

800 random test days (fixed draw, 1,759 available; chosen for runtime). For each variant TimesFM is run again with a change to the side series and compared with the normal run. "Change" = average absolute change of the chance of up, in points. "Calls flipped" = share of days where up/not-up (chance above 50%) differs from the normal run.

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

(VIX alone: same numbers as the VIX group.) Tiny example: when XLK is removed, the chance of up moves on average by 1.5 points, e.g. 56.0% to 57.5% or 54.5%. The normal chance of up has an average spread of 8.8 points (next day) and 12.4 points (5 days) across days, so removing everything moves it by more than half of its usual spread.

Plain reading of the table: the sectors as a group and VIX matter most; single sectors matter little each. Reading: removing one series leaves the others carrying much of the same information, so a single removal is a weak test (not tested here). Dropping the least influential single series still changes the chance by about 0.8 to 1 point; that is the floor of "any one input removed".

Accuracy (secondary, descriptive): on these 800 days the normal run has AUC 0.494 (next day) and 0.456 (5 days). No variant is clearly better: the variants range from 0.487 to 0.513 (next day) and 0.424 to 0.462 (5 days). 0.5 is a coin flip.

## 2. E2: what does it do with the side series?

Per day: effect = chance of up with the side series minus chance of up with SPY only, on all 1,759 test days. The effect averages +0.3 points (next day) and +1.0 points (5 days), is positive on about 50% of days, and has a typical size (spread) of 7.2 and 9.3 points. The table shows how the effect moves with recent returns (an asset minus SPY over 5 or 20 days). "Moves with" = positive number (higher when the asset did better than SPY), "against" = negative; 0 = no link. The range is a block-resampled 95% range, so "range includes 0" could be luck.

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

Tiny example: when QQQ beat SPY by a lot over the last 20 days, the side series raise TimesFM's chance of up; when energy beat SPY, they lower it. (My earlier guess "tech outran SPY, so the push is down" was the wrong direction.) The other assets show smaller links (all in `results/timesfm_behaviour_e2_effect_corr.csv`). Of 38 recent-return numbers, 17 (next day) and 12 (5 days) have a range that excludes 0; with 76 numbers, a few such results could be luck.

Does it help or hurt? The effect has almost no link with what happened next: -0.04 (next day) and +0.01 (5 days). Test AUC with the side series vs SPY only: next day 0.482 vs 0.501 (difference -0.019, range -0.038 to +0.001); 5 days 0.459 vs 0.453 (difference +0.006, range -0.025 to +0.038). So the side series neither help nor hurt in a way we can tell. The assets that move the effect also have almost no link with the outcome themselves (links within -0.06 to +0.12; the biggest is TLT 20-day return at 5 days, +0.12). Reading: TimesFM has a consistent "tech/bonds up, cyclicals down" way of using the side series, but that way does not match what predicts SPY in this period.

## 3. E3: can it use a clean cross-asset signal?

Made-up data: x is a random walk with SPY-like daily moves; y follows x with a one-day delay plus noise (y also keeps SPY-like moves). We want next-day direction of y. The strength is set by the "oracle" AUC: the best possible score if we know today's x move. 3,000 windows of 256 days per level, same windows across levels. x is given to TimesFM as a side series; "y only" is the same model without x. "OLS" is a simple regression of y on yesterday's x inside the same 256 days.

| Oracle AUC (target) | Oracle on the windows | OLS | TimesFM with x | TimesFM y only | With minus without (range) |
|---|---|---|---|---|---|
| 0.50 (no signal) | 0.490 | 0.494 | 0.492 | 0.499 | -0.008 (-0.020 to 0.005) |
| 0.52 | 0.508 | 0.499 | 0.490 | 0.498 | -0.008 (-0.021 to 0.005) |
| 0.55 | 0.542 | 0.537 | 0.498 | 0.500 | -0.002 (-0.015 to 0.011) |
| 0.60 | 0.594 | 0.591 | 0.504 | 0.501 | +0.002 (-0.011 to 0.015) |
| 0.70 | 0.682 | 0.681 | 0.516 | 0.498 | +0.018 (0.005 to 0.031) |
| 0.80 | 0.804 | 0.804 | 0.555 | 0.499 | +0.055 (0.042 to 0.070) |
| 0.90 | 0.898 | 0.898 | 0.621 | 0.498 | +0.122 (0.107 to 0.138) |

Another view: how strongly the change in TimesFM's chance of up (with x minus without x) follows today's x move (1 = perfectly): -0.11 with no signal, -0.09 at 0.52, -0.06 at 0.55, -0.01 at 0.60, +0.12 at 0.70, +0.27 at 0.80, +0.45 at 0.90. For comparison the OLS score follows today's x move at 0.56 (0.52), 0.91 (0.55), 0.98 (0.60) and more above.

Plain reading: TimesFM begins to pick up a clean signal at about oracle AUC 0.70 (gain 0.018, range excludes 0) and reaches a clear gain at 0.80, but even at 0.80 it gets 0.555 where the oracle and a simple regression get 0.804. The regression finds a signal of 0.55 already. With no signal, TimesFM with x tends to lean against x's last move (-0.11); this is a measured fact for this setup, and Reading: it is the same kind of reversal habit as section 5. Limits: one made-up setting (delay of one day, normal moves, next-day target) and one random seed; 3,000 windows give about +-0.02 range on a single AUC.

## 4. E4: reversal on random charts vs real SPY

4,000 simulated charts per type, 256 days each, daily drift and size like SPY 2008-2018 (mean 0.028% a day, standard deviation 1.26%). The future is unrelated to the past by construction. Number shown: how strongly TimesFM's chance of up follows a measure of the recent past (0 = no link, negative = after a rise it expects a fall). Random charts: about +-0.03 could be luck.

| Where | Last 5 days, 5-day forecast | Last 20 days, 5-day forecast | Price vs 20-day average, 5-day forecast | Last 20 days, next-day forecast |
|---|---|---|---|---|
| random walk (iid) | +0.05 | -0.11 | -0.05 | -0.07 |
| random walk with volatility clusters (GARCH) | -0.09 | -0.16 | -0.17 | -0.11 |
| shuffled real SPY days | -0.15 | -0.20 | -0.23 | -0.19 |
| real SPY, test days 2019-2025 | -0.31 | -0.43 | -0.44 | -0.45 |
| real SPY, all cached days | -0.33 | -0.50 | -0.51 | -0.51 |

Also: price above its 256-day average goes with a higher chance of up (random charts +0.09 to +0.21 at 5 days; real SPY test days +0.23). Mean chance of up on random charts: 50% to 51.5% next day and 51.5% to 53.5% for 5 days.

Plain reading: on random charts the lean against the last 20 days is there but modest (-0.11 to -0.20 at 5 days, most with shuffled real days); on real SPY it is about 2 to 4 times larger (-0.43 to -0.50). The reversal is therefore not only a built-in habit that appears on any chart. Something in real SPY charts that simulated charts lack makes it much stronger; this experiment does not say what (candidates, not tested: long smooth trends, volatility regimes, jumps). It also does not show that the model learned it "from SPY": all that is shown is that random charts give a weaker lean. Tiny example: after a 20-day rise, on an iid random chart the chance of up is only a little lower than after a fall. Tested later in section 9.

## 5. E5: the rule in a picture

![Chance of up vs last move](figures/timesfm_behaviour_reversal.png)

Take a chart, replace its last 5 days (or last 20 days) with a move of -5, -3, -1, 0, +1, +3 or +5% in total (the day-by-day wiggle is kept), and average TimesFM's chance of up over 1,000 charts. Solid lines: random-walk charts; dotted lines: 1,000 real SPY windows from before 2019.

Chance of up (%), after a move of -5% / 0% / +5%:

| Charts | Move over last | Next day: -5 / 0 / +5 | In 5 days: -5 / 0 / +5 |
|---|---|---|---|
| random walk | 5 days | 49.5 / 49.7 / 50.8 | 51.2 / 51.4 / 51.4 |
| random walk | 20 days | 51.3 / 49.9 / 48.6 | 53.8 / 51.5 / 48.9 |
| real SPY windows | 5 days | 54.8 / 55.2 / 57.3 | 63.3 / 58.9 / 54.1 |
| real SPY windows | 20 days | 54.3 / 55.7 / 51.4 | 58.0 / 59.5 / 52.8 |

Plain reading: on random-walk charts a 5-day move does almost nothing; a 20-day rise lowers the 5-day chance of up from 53.8% (after -5%) to 48.9% (after +5%), a spread of 4.9 points. On real SPY windows a 5-day fall of 5% raises the 5-day chance to 63.3% and a +5% rise lowers it to 54.1% (spread 9.2 points); the next-day numbers on real windows are flatter and have a U shape (both -5% and +5% give a higher chance than +3%), so the rule is not a clean straight line there. Tiny example: on a real chart, a 5% fall over the last 5 days makes TimesFM say "up in 5 days" with 63% instead of 59%. Limit: replacing the last days makes a sudden change that real charts rarely have; the older history is unchanged.

## 6. E6: which part of the model produces the lean?

For each E4 chart the forecast is split into the network's own forecast and the built-in trend line that the model adds back when the last 256 days are clearly trending (as in `TIMESFM_ROOT_CAUSE.md` section 2). The checks hold: captured final quantiles equal the pipeline output, and the add-back is the same for every quantile (max difference below 1e-6). The line is used on 22% to 23% of the random charts. Numbers: how strongly each part's chance of up follows the measure (5-day forecast).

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

Plain reading: the lean against recent rises is in the network part (-0.17 to -0.29); the trend line works the other way a little (+0.06 to +0.09) and carries the "above the 1-year average means up" push (+0.56 to +0.60). Next-day numbers are in `results/timesfm_behaviour_e6.csv`. This split was done on random charts only; the earlier real-SPY split is in the root-cause study. Whether real SPY's stronger lean also comes from the network part was not measured here.

## 7. What this does and does not tell us

- Fact: it uses the side series, with a stable pattern (QQQ/XLK/TLT up, energy/industrials/financials down) that has no tie to what SPY did next.
- Fact: on a clean made-up signal it needs AUC about 0.70 or more before it gains at all. Reading: real cross-asset signals (the team's simple model gets AUC about 0.54 from all features) are far below that, which is consistent with TimesFM not gaining from them; this is not shown by a real-data test.
- Fact: random charts give a modest reversal lean, real SPY a larger one (2 to 4 times). Not shown: why. Section 9 tests this.

## 8. Counts, limits, deviations

- Exploratory, no multiple-testing correction. Numbers examined: E1 22 variants x 2 horizons x 4 measures = 176; E2 about 80 links + 2 outcome links + 4 AUCs; E3 7 levels x about 6 numbers; E4 5 sources x 5 measures x 2 horizons = 50; E5 56 averages; E6 90 links.
- E1 uses 800 of 1,759 test days (seed fixed in the plan). Timing-scrambled windows come from before 2019, rescaled to end at the true last value.
- Deviations from the plan: (1) the GARCH simulation uses the SPY average daily return as its drift instead of the fitted drift (0.028% instead of 0.076%), to match drift as asked; the other GARCH parameters are fitted (`results/timesfm_behaviour_world.csv`). (2) E2 has 2 extra numbers (SPY's own 5- and 20-day return). (3) E3 and E4 use one seed. (4) The E3 oracle AUCs on the actual 3,000 windows differ from the targets by up to about 0.01 (noise of a single next-day outcome).
- All stated links are about what TimesFM outputs, not about markets.

## 9. E7: what in real SPY makes the reversal lean stronger?

Plan: `timesfm_behaviour_e7_plan.md`, locked before any new forecast (`results/timesfm_behaviour_e7_lock.json`, design SHA-256 starts `3c913ed4`, locked 2026-11-26 21:18 UTC). Exploratory, nothing here is a confirmatory test. Files: `results/timesfm_behaviour_e7_{natural,mediation,controlled,props,sanity}.csv`, figure `figures/timesfm_behaviour_e7.png`.

**Plain answer.** In real SPY the stronger lean goes with how the 20-day move and the recent size of the daily ups and downs ("wiggle") come together, and with keeping real days in their real order. It does not look like a stronger reaction to the net move itself. Shuffling the real days cuts the lean by about a third (-0.38 to -0.25) and random-normal days by about three quarters (to -0.11), but flipping up and down, running time backwards, or reordering 20-day blocks keeps most of it (-0.33 to -0.37). When we impose the move ourselves, real-SPY backgrounds do not respond more than random ones at normal wiggle size, but the answer depends strongly on the wiggle: with calm wiggle a big move is read as a trend that continues, with big wiggle as a swing that reverts, and real SPY backgrounds react most to the wiggle size. Which windows respond more strongly (part C) is only weakly pinned down: volatile windows and windows with deep drawdowns respond less like a reversal. A check added after the results (9E, not in the plan) suggests one ingredient: real SPY charts tend to give back their monthly moves, and TimesFM leans against a move more when the chart it sees does that; this explains a large part of the gap to random charts but not all of it.

How it was done: 1,500 real SPY windows of 256 days (window ends drawn from 2007 to 2018, seed in the plan). Each real window is also turned into 8 altered versions (part A, one forecast each), and for 3 of the 9 backgrounds (real, shuffled real days, random normal days) the last 20 days are edited in 15 ways (part B). All forecasts are SPY only, price-level input, same read-out as the earlier sections. "Spearman" below = a number from -1 to +1 that says how well the ranking of the chance of up follows the ranking of the 20-day return: 0 = no link, negative = after a rise it expects a fall. "Range" = 95% range from resampling the 12 calendar years of window ends (1,000 resamples), so it allows for windows of the same year being alike.

### 9A. Natural backgrounds (5-day chance of up, h = 5)

How each background is made (each keeps the real window's start level): shuffle = the window's 255 daily returns in random order; iid = random normal days with the window's own mean and spread; signflip = the same size of every day's move but a random up/down sign (keeps volatile and calm stretches, drops direction); mirror = ups and downs swapped; reverse = days in backwards order; block20 = the window cut into 20-day pieces and the pieces reordered; rescale = real shape at SPY-like volatility; detrend = window's own average drift replaced by the SPY-like drift.

"Slope" = points of chance of up gained per 1 standard deviation (sd) of 20-day move, measured with a straight-line fit (negative = reversal lean). "Difference" = this background minus real, same windows; "share of gap closed" = (background - real) / (shuffle - real), so 0 = same as real, 1 = as weak as shuffle.

| Background | Spearman with last 20 days [range] | Slope (points per sd) | Difference vs real [range] | Share of gap closed [range] |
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

Against the pre-specified labels: iid and signflip "remove most of the amplification" (share at least 0.5, range of the difference above 0); mirror, reverse and detrend "keep it" (share at or below 0.2); block20 (0.39) and rescale (0.25) fall in between, and their ranges include 0. The shuffle row is the reference, so it does not count as a finding. One-day results (h = 1) show the same ordering (real -0.42, shuffle -0.20, iid -0.10, mirror -0.39, reverse -0.37, block20 -0.36, rescale -0.41, detrend -0.47). Rescale gives exactly the same chance of up as real (slope identical), so the model's answer does not depend on the volatility level of the chart; the small Spearman change is only because the 20-day return is rescaled differently in each window.

Plain reading: real SPY has a reversal lean of -0.38. Take away the order of days and it falls to -0.25; take away the fat tails and volatile/calm stretches too and it falls to -0.11. But turning every fall into a rise (mirror), running the history backwards, or cutting it into 20-day pieces barely changes it, so it is not that "falls come first" or that the long trend in the history matters. Tiny example: with slope -4, a window whose last 20 days are 1 sd above normal gets a chance of up about 4 points lower than a flat window (say 54% instead of 58%); with the iid slope of -1 it would be 57%.

Where the lean sits inside the model (real SPY, 20-day Spearman, h = 5): network part -0.51 [-0.64, -0.36], built-in trend line +0.12 [-0.01, +0.28]. So as on random charts (section 6) the lean is in the network part, and it is much stronger there on real charts (shuffle -0.28, iid -0.24). The trend-line range includes 0, so a small trend-line effect may be noise.

Does recent volatility explain the extra lean? "lvr" = log of (spread of the last 20 daily returns / spread of the earlier 235), 0 = same, positive = recent wiggle bigger. Table: the coefficient of the 20-day move in a joint straight-line fit with the 5-day move (points per sd; "with lvr" adds lvr as a third input). This is observational ("goes with"), not causal.

| Background | Correlation of 20-day move with lvr | 20-day coefficient without lvr [range] | with lvr [range] |
|---|---|---|---|
| real SPY | -0.48 | -2.95 [-4.72, -1.28] | -1.84 [-3.96, -0.16] |
| shuffle | -0.19 | -2.17 [-2.85, -1.54] | -2.01 [-2.70, -1.34] |
| iid | +0.02 | -1.38 [-1.97, -0.90] | -1.38 [-1.95, -0.88] |
| mirror | +0.46 | -4.73 [-7.89, -1.66] | -2.52 [-5.08, -0.11] |
| block20 | -0.35 | -2.73 [-3.76, -1.80] | -1.56 [-2.85, -0.45] |
| reverse | -0.18 | -3.72 [-6.55, -1.51] | -3.74 [-6.61, -1.56] |

Plain reading: in real SPY a big 20-day fall usually comes with a jump in recent wiggle (correlation -0.48), and once the model's response is also allowed to follow the wiggle the coefficient of the 20-day move shrinks by about 40% (-2.95 to -1.84), but the ranges overlap a lot. The same shrink appears for mirror and block20, where the move and the wiggle are also tied together (in mirror the other way round), and not for iid, shuffle or reverse, where they are not (or little) tied. Reverse keeps the lean without any such link, so recent volatility is at most one of several routes. Tiny example: if a window fell 5% in 20 days mostly on 3 very big down days, the model may be reacting as much to those big days as to the net fall.

### 9B. Controlled inputs: net move x size of the recent wiggle

For each window the last 20 daily returns are replaced by (their own day-to-day pattern) x v + the same small push every day, so that the 20-day net move is c x the window's usual 20-day spread (c = -2 ... +2; for SPY about 5% per spread, so c = +-2 is about +-10%, an unusual chart). v = 0.5, 1 or 2 makes the daily wiggles half, equal or twice as big. The first 235 days are untouched. Backgrounds: real, shuffle, iid (same ones as in A). Chance of up in 5 days, average over 1,500 windows (points). R(v) = (average chance after c = +2) - (after c = -2); V(c) = (average at v = 2) - (average at v = 0.5). Ranges as above.

Average 5-day chance of up (%), wiggle as in the window (v = 1):

| Background | c = -2 | -1 | 0 | +1 | +2 |
|---|---|---|---|---|---|
| real SPY | 55.2 | 59.1 | 58.9 | 54.4 | 55.4 |
| shuffle | 54.0 | 57.5 | 55.3 | 51.5 | 52.4 |
| iid | 53.2 | 56.9 | 55.1 | 51.4 | 51.3 |

R(v) in points, [range]:

| Background | v = 0.5 (calm) | v = 1 | v = 2 (big wiggle) |
|---|---|---|---|
| real SPY | +20.5 [+11.3, +30.0] | +0.3 [-7.1, +7.8] | -13.5 [-18.5, -8.3] |
| shuffle | +12.1 [+9.8, +14.5] | -1.6 [-3.3, +0.1] | -13.6 [-15.0, -12.0] |
| iid | +5.9 [+5.0, +6.7] | -1.9 [-2.8, -1.2] | -13.8 [-14.3, -13.4] |
| real minus shuffle | +8.4 [-0.1, +17.1] | +1.9 [-5.8, +9.7] | +0.1 [-5.2, +5.6] |
| real minus iid | +14.6 [+5.4, +24.0] | +2.1 [-5.5, +10.1] | +0.3 [-4.8, +5.7] |

V(c) in points, [range] (volatility response):

| Background | c = -2 | -1 | 0 | +1 | +2 |
|---|---|---|---|---|---|
| real SPY | +22.1 [+19.6, +24.7] | +15.1 [+13.2, +17.2] | +4.6 [+3.0, +6.2] | -3.9 [-7.2, -0.6] | -11.9 [-16.4, -7.6] |
| shuffle | +15.8 [+14.7, +16.8] | +8.1 [+7.2, +9.0] | +1.5 [+0.7, +2.2] | -3.8 [-4.9, -2.8] | -9.9 [-11.1, -8.7] |
| iid | +10.6 [+9.9, +11.2] | +4.4 [+3.8, +5.0] | -0.1 [-0.7, +0.4] | -4.1 [-4.5, -3.7] | -9.2 [-9.6, -8.7] |
| real minus shuffle | +6.3 [+4.1, +8.6] | +7.0 [+5.5, +8.8] | +3.2 [+1.7, +4.4] | -0.1 [-2.9, +2.5] | -2.0 [-5.8, +1.2] |

One-day (h = 1) results have the same signs and shape (for example R(0.5) +21.7 / +13.7 / +7.0 and R(2) -7.9 / -7.5 / -7.6 for real / shuffle / iid; V(0) +3.6 / +1.6 / +0.7). The sanity check holds: for the 749 of the 1,500 real windows whose end date is in the cached SPY-only forecasts (`price_ctx256`, 2013 to 2018), my natural forecast equals the cached one (largest quantile difference 0.0), and the check that the split into network part and trend line adds back to the official forecast held in every chunk of part A.

Plain reading: against the pre-specified test, "R(1) on real is not larger than on shuffle or iid" holds: at normal wiggle the response to the net move is about zero on all three backgrounds (+0.3, -1.6, -1.9), and the difference real minus shuffle (+1.9 [-5.8, +9.7]) may be noise. So the extra lean is not a stronger response to the net move itself. What changes everything is the wiggle: with calm wiggle (v = 0.5) a big rise makes the chance of up higher (a clean trend, it expects more), with big wiggle (v = 2) a big rise makes it lower, on all backgrounds. Reading: TimesFM seems to judge the move against the size of the recent wiggle, a move small compared with the wiggle reads as a swing that reverts. Real SPY backgrounds react more to the wiggle than random ones when the chart is flat or has fallen (V(0) +4.6 vs +1.5 and -0.1; V(-2) +22 vs +16 and +11), and react more positively to a big rise at calm wiggle (R(0.5) +20.5 vs +5.9 for iid). The pre-specified reading ("V(c) on real clearly positive and the coefficient shrinks when lvr is added") is therefore only partly met: V is clearly positive for flat and falling charts (and the coefficient shrinks about 40% in 9A), but it turns negative for rising charts (-3.9 at c = +1). Reading: that fits a world where falls come with a growing wiggle and the model answers "after a violent fall, a bounce", while a calm rise gets "continues". Tiny example: take a window whose last 20 days fell about 10% net. With calm daily wiggle (half the normal size) TimesFM gives about 42% chance of up in 5 days; with double the normal wiggle, about 64%, same net fall.

Caution: the curve at v = 1 is not a straight line (real: 55 at -2, 59 at -1, 59 at 0, 54 at +1, 55 at +2), so R from the two ends hides the reversal between -1 and +1. From the same table, the spread c = -1 vs +1 is 4.7 points for real, 6.0 for shuffle and 5.5 for iid (no ranges computed, not in the plan), again not larger on real.

### 9C. Which real windows respond more strongly? (real windows only)

Response of a window = (chance of up after c = +2) - (after c = -2), v = 1, 5 days. Average 0.3 points, spread (sd) 22 points between windows; positive = after a rise it expects more up (no reversal), negative = reversal. Spearman of this response with properties of the untouched first 235 days of the window (VR(20) is computed on 11 non-overlapping 20-day sums of days 16 to 235).

| Property of the window | Spearman with response [range] | Typical value (mean) |
|---|---|---|
| volatility level (sd of daily returns) | +0.37 [+0.09, +0.61] | 1.1% |
| max drawdown (deepest fall from a peak, in daily-sd units) | +0.39 [+0.12, +0.61] | 12.6 |
| excess kurtosis (fat tails; 0 = normal) | +0.23 [-0.02, +0.42] | 2.6 |
| skewness (negative = more big falls than big rises) | +0.19 [-0.10, +0.47] | -0.39 |
| drift (mean daily return) | -0.16 [-0.41, +0.14] | 0.03% |
| price at day 236 vs window average (sd units) | -0.16 [-0.45, +0.13] | 6.0 |
| volatility clustering (autocorrelation of absolute returns, lag 1) | +0.09 [-0.17, +0.32] | 0.13 |
| variance ratio VR(20) (below 1 = window itself mean-reverts) | +0.06 [-0.02, +0.16] | 0.70 |

Plain reading: windows with big daily swings and deep drawdowns respond with less reversal, more "continues up after a rise" to the same standardized move (+0.37 and +0.39, ranges above 0; the two properties overlap, so they are probably one effect). The other six ranges include 0, so those links may be noise. Whether the window itself mean-reverts (VR) makes no visible difference (+0.06). Tiny example: a window whose days typically move 2% responds with less reversal than one whose days typically move 0.7%, for the same standardized move (we did not measure by how much in points). Reading: this may be because the same standardized edit looks more like a trend in a choppy window; not tested. Descriptive only, no causal claim.

### 9D. Counts, limits, deviations

- Forecasts: A 9 x 1,500 = 13,500; B 3 x 15 x 1,500 = 67,500; total 81,000. Numbers examined: A 9 backgrounds x 2 horizons x 8 measures plus paired differences and shares, mediation 9 x 2, B 3 x 15 x 2 means plus R(v), V(c) and their real-minus-other differences, C 8. No multiple-testing correction.
- Runtime: A about 11 min and B about 32 min wall time, as two processes with 8 threads each, 0.02 to 0.06 s per forecast.
- Limits: the 1,500 windows overlap heavily (about half of all 2007-2018 days are window ends), so they are not independent; only 12 calendar years as clusters, so ranges are rough; one seed; edited charts (c = +-2, v = 0.5 or 2) are unusual charts the model rarely sees, so part B shows how it reacts to such inputs, not how real markets behave; "goes with" in 9A and 9C is observational, "makes" is used only for 9B where we set the input. The conclusions are about what TimesFM outputs, not about markets.
- Deviations from the plan, all small: (1) VR(20) uses days 16 to 235 (11 non-overlapping sums) because 235 is not a multiple of 20; (2) "without lvr" is the joint fit of the standardized 20-day and 5-day moves, "with lvr" adds lvr (standardized over the 1,500 windows once); (3) I added paired bootstrap differences real minus shuffle / iid for R(v) and V(c), network-only and trend-line-only values for the 5-day move too, and a sanity CSV; (4) one shared set of 1,000 year resamples (seed `[SEED_BEH, 7, 5]`) is used for every range so differences are paired; (5) shuffle and iid backgrounds in part B are the same draws as in part A; (6) sd uses n-1; (7) for the share of gap closed the range is the percentile range of the ratio per resample; it is very wide when the real-minus-shuffle gap is small in a resample, so read it with care; (8) the two parts were run as parallel processes (no effect on the numbers).

### 9E. Check added after the results (not in the plan): does the chart's own back-and-forth explain it?

Chosen after seeing 9A to 9C, so read it as a lead, not a test. No new forecasts: the part-A forecasts (5-day chance of up) are regrouped. Script `timesfm_behaviour_e7_posthoc.py`, output `results/timesfm_behaviour_e7_posthoc_vr.csv`. "Back-and-forth" is measured by the variance ratio VR(20) of the untouched days 16 to 235 of each window: 1 = like a random walk; below 1 = the chart tends to give back its 20-day moves (at 0.5 the 20-day moves are, in variance, only half as big as a random walk with the same daily moves would give); above 1 = the chart trends.

Fact 1: the altered charts that keep the lean in 9A are exactly the ones that keep real SPY's back-and-forth, and the ones that lose the lean have none. Typical (median) VR(20): real, mirror, reverse and detrend 0.64 to 0.65, block20 0.67; shuffle 0.92, iid 0.91, signflip 0.93.

Fact 2: the lean (Spearman of the chance of up with the last 20 days) inside groups of windows with similar back-and-forth [range from resampling the 12 years] (number of windows):

| VR(20) of the window | real SPY | shuffle | iid | signflip |
|---|---|---|---|---|
| below 0.45 (strong back-and-forth) | -0.39 [-0.56, -0.22] (280) | -0.58 [-0.70, -0.42] (103) | -0.42 [-0.59, -0.27] (104) | -0.33 [-0.45, -0.21] (172) |
| 0.45 to 0.65 | -0.36 [-0.47, -0.25] (483) | -0.42 [-0.50, -0.34] (232) | -0.28 [-0.36, -0.22] (262) | -0.17 [-0.33, -0.00] (239) |
| 0.65 to 0.85 | -0.38 [-0.52, -0.23] (342) | -0.32 [-0.44, -0.16] (313) | -0.28 [-0.39, -0.17] (281) | -0.14 [-0.28, +0.01] (241) |
| 0.85 to 1.1 (like a random walk) | -0.42 [-0.55, -0.28] (257) | -0.24 [-0.34, -0.17] (342) | +0.05 [-0.06, +0.15] (332) | -0.06 [-0.16, +0.03] (304) |
| above 1.1 (trending) | -0.35 [-0.49, -0.18] (138) | -0.04 [-0.14, +0.05] (510) | +0.09 [+0.03, +0.16] (521) | +0.07 [-0.07, +0.21] (544) |

Splitting each background at its own median VR(20), lean of the more back-and-forth half minus the other half: shuffle -0.26 [-0.37, -0.13], iid -0.41 [-0.49, -0.31], signflip -0.22 [-0.30, -0.16], real +0.01 [-0.11, +0.11].

Plain reading: on random charts, TimesFM's reversal lean depends on how much that particular chart gives back its moves. A random chart that swings back and forth strongly gets about the same lean as real SPY (about -0.4); a random chart that trends gets none. Most real SPY windows do swing back and forth (typical VR 0.64 against about 0.92 for random charts), so this explains a large part of the gap. Reading: TimesFM seems to look at how the chart behaved inside its own 256 days and expect more of the same ("this chart gives back its moves, so after a rise expect a fall"). Two things do not fit and stay open: (1) real SPY windows that do not swing back and forth at the 20-day scale still get the full lean (-0.35 to -0.42), so something else in real charts also carries it, and it was not found; (2) in 9B, real backgrounds (which swing back and forth) did not respond more strongly than random ones to a move we imposed; one possible reason, not tested, is that the imposed straight-line edit does not look like the chart's own swings. Tiny example: two random charts both rose 5% in the last 20 days. For the one whose history kept giving back its monthly gains, the rise clearly lowers TimesFM's chance of up; for the one whose history kept trending, the rise changes it little.

Limits: chosen after seeing the results; VR(20) from 11 sums per window is noisy; the bin edges were set by me; ranges from 1,000 resamples of only 12 years; overlapping windows.

## Reproduce

`python timesfm_behaviour_run.py repro|e1 0/1|e4|e5|e3` then `python timesfm_behaviour_analyze.py e1|e2|e3|e4|e5|e6` (from `timesfm3_experiment/`, env `timesfm`). Files: `timesfm_behaviour_{run,analyze,sim}.py`, `results/timesfm_behaviour_*.csv`, caches in `results/timesfm_behaviour_cache/` (git-ignored), figure `figures/timesfm_behaviour_reversal.png`. E7 (section 9): `python timesfm_behaviour_e7.py run A` and `run B` (about 11 and 32 min; may run in parallel, `BEH_THREADS=8`), then `python timesfm_behaviour_e7.py analyze`; writes `results/timesfm_behaviour_e7_*.csv` and `figures/timesfm_behaviour_e7.png`; caches `results/timesfm_behaviour_cache/e7_*`. Section 9E (after part A): `python timesfm_behaviour_e7_posthoc.py` writes `results/timesfm_behaviour_e7_posthoc_vr.csv`.
