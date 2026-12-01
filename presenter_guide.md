# Presenter guide: Drift-Aware Machine Learning for Stock Market Prediction

One section per slide: what is on it, what to say, the background you need, and the questions you are likely to get. The same text is in each slide's speaker notes.

Numbers are balanced accuracy unless marked: 0.50 = no skill, and "always up" scores exactly 0.50.

---

## 1. Drift-Aware Machine Learning for Stock Market Prediction (15 s)

**On the slide**

[Team member names]  ·  UT 381K  ·  [Date]

**Say**

Our project combines two of the course's suggested topics, concept drift and time-series foundation models, and applies them to predicting the stock market.

**Background**

- Concept drift = the relationship a model learned changes over time, so the model quietly goes stale.
- Time-series foundation models = large neural networks pretrained by Amazon, Google and Mistral on huge collections of time series. They forecast new series without any training on them ("zero-shot").

---

## 2. The problem and our three questions (50 s)

**On the slide**

- Relationships in the market shift over time (concept drift)
- Task: will SPY be up tomorrow? In 5 days?
- Q1. Does adapting beat the same model kept fixed?
- Q2. Do foundation models beat task-specific models, and handle drift without retraining?
- Q3. Do related markets and macro data add value beyond SPY's own history?

**Say**

Short-term returns are noisy, and the link between indicators and future prices changes over time. A model trained on the past can quietly lose accuracy. We predict whether SPY, the S&P 500 ETF, goes up over the next day and the next week, and our proposal asked three questions. We'll answer each one directly.

**Background**

- The 1-day label: is tomorrow's close above tomorrow's open? The 5-day label: is the close 5 trading days later above tomorrow's open?
- Predictions are made at today's close. The label starts at tomorrow's open because that is the first price you could actually trade at.
- The 5-day model is trained directly on its own label. It is not the 1-day model run five times.
- Every model outputs a probability of "up"; it calls "up" when that probability is above the share of up days in the training data (about 0.54 daily, 0.59 weekly).

**Likely questions**

- **Why predict direction instead of the price?**
  Direction is what a buy-or-stay-out decision needs, and it can be scored fairly against a simple baseline. Predicting the exact return is even harder and is judged by error size, which hides whether the sign was right.
- **Why SPY?**
  It is the most traded fund in the world and tracks the S&P 500. If drift adaptation helps anywhere in markets, it should be testable here, and the data is clean and free.
- **Why start at tomorrow's open instead of today's close?**
  We decide after today's close, so today's close is not a price we can trade at. Starting at tomorrow's open keeps the label honest.

---

## 3. Data and evaluation (60 s)

**On the slide**

- 4,500 trading days (2008–2025) · Yahoo Finance + FRED · up to 209 features
- Train 2008–16 · tune 2017–18 · test 2019–25, once
- Baseline: always predict "up" (SPY rises on 54% of days, 59% of weeks)
- Leakage test · walk-forward · block-bootstrap confidence intervals

**Say**

We built our own dataset: SPY, related ETFs, bonds, gold, the VIX, and Federal Reserve macro data lagged to the dates it was actually published. An automated test checks that no feature uses future information. Every setting was tuned on 2017 to 2018; we locked our choices and ran the 2019 to 2025 test once. The baseline is "always up". It is hard to beat on accuracy, so we use balanced accuracy, where it scores exactly 0.50.

**Background**

- Sources: Yahoo Finance via yfinance (SPY, QQQ, IWM, 9 sector ETFs, TLT, IEF, GLD, VIX and 15 extended series) and FRED (credit spreads, yield curves, financial stress, jobless claims, policy uncertainty).
- Rows are trading sessions only; weekends and holidays don't exist in the data. Weekend news shows up in Monday's overnight gap.
- Leakage test: recompute every feature on data that stops at a random date. An honest feature only uses the past, so its value on that date can't change. It caught one real bug (an options-expiration flag that looked ahead), which we fixed.
- Walk-forward with purging: at each date a model only learns from outcomes already known. With 5-day labels, the last 5 days' outcomes aren't known yet, so they are left out.
- Balanced accuracy = average of the hit rate on up periods and on down periods. Always-up gets 61% plain accuracy on 5-day test data but exactly 0.50 balanced accuracy.
- Block bootstrap: resample the test period in chunks of 20+ consecutive days thousands of times to get confidence intervals. Chunks keep the day-to-day dependence that single-day resampling would destroy.
- Pre-registration: for the later studies, the chosen settings were written to a file whose SHA-256 hash was recorded before the test. The test script refuses to run if the file changed.

**Likely questions**

- **Why not shuffle the data for cross-validation?**
  Neighbouring days are nearly identical, so shuffling lets the model see the future through its neighbours. Splitting by time is the only honest option for time series.
- **Why balanced accuracy and not accuracy?**
  SPY rose in about 61% of test weeks, so always saying "up" gets 61% accuracy with zero skill. Balanced accuracy gives up and down periods equal weight, so any rule that never says "down" scores 0.50.
- **What is the Brier score you also report?**
  The average of (predicted probability − outcome)², where outcome is 1 or 0. It checks whether the probabilities are honest: lower is better, and always saying the base rate scores about 0.24.
- **How do you know there's no look-ahead bias?**
  The automated truncation test on every feature, purging in every training step, and an adversarial audit that corrupted all data after a cutoff date and confirmed predictions before it were bit-identical.
- **Isn't 2019–2025 a strange test period?**
  It is the most recent data and includes very different regimes: the COVID crash, the 2021 rally, the 2022 bear market and the 2025 tariff shock. That makes it a hard, realistic test.

---

## 4. What we compared (50 s)

**On the slide**

- Classical ML: logistic regression, boosted trees (+ ARMAX, the econometrics standard)
- Drift adaptation: retraining, recent-data weighting, drift detectors (ADWIN), VIX-triggered retraining
- Foundation models, zero-shot: Chronos-2, TimesFM-3 (+ Timestral)
- Fallback targets: volatility and the stock–bond correlation

**Say**

This is the plan from our proposal, plus three additions: ARMAX, the industry-standard econometric baseline; the VIX as a retraining signal, which our professor suggested; and a third foundation model, Mistral's Timestral. The foundation models never train on our data. They adapt by reading recent history, which makes them a natural test of the drift question.

**Background**

- Logistic regression: regularized, on standardized features. Boosted trees: scikit-learn HistGradientBoosting, hyperparameters tuned on validation.
- ARMAX: a regression for returns with outside inputs (X), plus terms for persistence (AR) and lingering shocks (MA). We added GARCH volatility and a calibration step, one decision at a time.
- Retraining schemes: fixed (train once), expanding (refit every 21 or 63 days on all history), rolling (refit on only the last 1–6 years).
- ADWIN watches the model's recent errors and retrains when they change significantly. Page–Hinkley does the same with a running sum.
- VIX trigger: retrain whenever the VIX crosses its 90th percentile for the past year, in either direction. The VIX is known immediately, so this trigger doesn't wait for delayed labels.
- Foundation models read the last 256–2048 days of prices and output a range of future prices (quantiles); the share of that range above today's level becomes P(up).

**Likely questions**

- **What is a foundation model for time series?**
  A large transformer pretrained on billions of points from many kinds of series (energy, weather, web traffic, synthetic data). Like a language model predicts the next word, it predicts the next values of a series it has never seen.
- **What does zero-shot mean here?**
  We never trained or fine-tuned them on our data. The only thing that changes from day to day is the recent history we show them.
- **Why include ARMAX?**
  Our professor asked for a baseline that industry and research actually use. ARMAX with GARCH is the classic econometric model for returns.
- **Why the VIX?**
  Our professor suggested using it as a drift indicator. It measures the market's expected volatility from option prices and spikes when conditions change, and it is available instantly, unlike the outcomes a drift detector waits for.

---

## 5. First: is there drift? Yes (40 s)

**On the slide**

- A classifier tells 2008–16 data apart from 2019–25 data with AUC 0.73
- Share of up weeks: 42% (2008) → 70% (2017) → 46% (2022)
- Stocks and bonds stopped moving in opposite directions in 2022

**Say**

Before testing adaptation, we checked that drift actually exists. It clearly does: the inputs, the base rate and the relationships all change. So if adaptation can ever help, this is a fair place to test it.

**Background**

- Covariate drift (the inputs change): we trained a classifier to tell training-period rows from test-period rows using only the features. With no drift it couldn't beat 0.5; it reached 0.73. Folds held out whole years, so it couldn't cheat by matching neighbouring days.
- Population Stability Index: 6 of 122 features shifted a lot (PSI above 0.25). The biggest was the 60-day stock–bond correlation (PSI 2.5).
- Prior drift (the base rate changes): share of up weeks by year ranges from 42% to 70%.
- Concept drift (the relationship changes): rolling one-year correlations between features and next week's return flip sign dozens of times. Caveat: a feature with essentially zero true correlation also flips sign by chance, so this alone can't separate drift from no signal.

**Likely questions**

- **How do you measure drift?**
  Three ways: a classifier that tries to tell old from new data (AUC 0.73), the Population Stability Index for each feature, and the base rate by year. Each measures a different kind of drift.
- **What is AUC?**
  Pick one up period and one down period at random. AUC is how often the model gives the up period the higher score. 0.5 is a coin flip, 1.0 is perfect.
- **What's the difference between covariate drift and concept drift?**
  Covariate drift is a change in the inputs, like the VIX being higher. Concept drift is a change in how the inputs relate to the outcome. Only concept drift really requires re-learning.

---

## 6. Q1: Does adapting help? No (60 s)

**On the slide**

- Every model and retraining scheme: balanced accuracy 0.44–0.51
- 206 drift-method settings · 12 pre-registered · none beat the fixed model
- VIX-triggered retraining: no better than retraining on a calendar
- Any gain from adapting is smaller than about 3 points

**Say**

We compared each model with adaptive versions of itself: rolling and expanding retraining, weighting recent data more, drift detectors, and retraining when the VIX spiked. None beat the same model kept fixed. Our confidence intervals rule out a gain bigger than about three points of balanced accuracy.

**Background**

- Main notebooks: logistic regression and boosted trees, each fixed, expanding and rolling, at both horizons. Balanced accuracy ranged from 0.44 to 0.51; no model beat always-up significantly and no adaptive scheme beat its fixed version.
- Extended search: 206 configurations from 8 families (decay weights, trailing normalization, recalibration, ADWIN and Page–Hinkley detectors, Hedge ensembles, online learning, volatility-regime models).
- Of these, 12 were pre-registered for the test. Confirmed wins: 0 of 12. Several were significantly worse than the fixed model at 5 days.
- We ran the research as two adversarial passes: an optimist trying to find a win, then a pessimist auditor trying to break it. The auditor found real bugs in both directions.
- VIX study: retraining when the VIX regime flipped (20 times in 7 years) scored the same as retraining every 63 days, and both were slightly below never retraining (not significant).

**Likely questions**

- **Isn't trying 206 configurations p-hacking?**
  That's exactly why we pre-registered 12 finalists, locked them with a hash before the test, ran the test once and corrected for multiple comparisons with the Holm method. None survived.
- **How do you know the drift detectors were working?**
  On synthetic data with a planted reversal, the same detectors fired right at the change and the adaptive models gained a lot. We show that on slide 10.
- **Why would retraining ever hurt?**
  Retraining on recent data means learning from fewer, noisier examples. When the signal is weak, the model mostly re-learns noise, so it gets worse rather than better.
- **What does 'smaller than 3 points' mean?**
  The 95% confidence intervals for the gain from adapting end at about +0.03 balanced accuracy. Even in the best case, adapting would be worth less than that.
- **What exactly does the VIX trigger do?**
  When the VIX's one-year percentile rank crosses 90% in either direction, at least 21 days after the last refit, the model is retrained on all data known at that moment.

---

## 7. Q2: Do foundation models do better? No (70 s)

**On the slide**

| Model | 1-day | 5-day |
|---|---:|---:|
| Chronos-2 (Amazon) | 0.48 | 0.50 |
| TimesFM-3 (Google) | 0.48 | 0.47 |
| Timestral (Mistral) | 0.48 | 0.51 |
| Logistic regression, trained once | 0.51 | 0.54 |
| Always up | 0.50 | 0.50 |

Balanced accuracy, 2019–2025. On the 2022 stock–bond flip, Chronos dropped the old bias without retraining; a monthly refit was still better.

**Say**

Three foundation models from Amazon, Google and Mistral all scored at or below a coin flip. A simple logistic regression did slightly better, though not significantly. On drift, Chronos partly delivered: after stocks and bonds flipped in 2022, just re-reading recent data removed most of its bias, matching a model refit every month. But the refit model was still more accurate overall. As promised, we checked whether their pretraining data overlaps our test years. We can't rule it out, but overlap would have helped them, and they still failed.

**Background**

- Chronos-2: 120M parameters. 12 settings per horizon (3 input sets × 4 history lengths); none passed validation. Test AUC 0.477 / 0.479, slightly below chance; its probabilities were worse than the base rate (Brier).
- TimesFM-3: 331M parameters, released August 2026. Test AUC 0.482 / 0.459, clearly worse than the simple model at 5 days. Four drift-correction layers and five uses of the VIX on top of it did not rescue it after correction for multiple tests.
- Timestral-209M: pre-registered repeat of the TimesFM study. Coin flip at both horizons.
- The logistic regression here uses the 23 'core' features defined before any results, the comparator both foundation-model studies used. Its 0.54 at 5 days has a confidence interval that includes 0.50, and it was noticed after the main test, so it is a lead, not a result. The all-features version from the main notebook scored 0.50 / 0.51.
- Stock–bond correlation forecast bias, 2019–2025: HAR trained once −0.155, Chronos −0.089, HAR refit monthly −0.087 (closer to 0 is better). MSE: Chronos 0.112, HAR trained once 0.119, HAR refit monthly 0.102.
- Pretraining overlap: none of the three publishes a data cutoff. Chronos-2's paper names no stock data; TimesFM-3's corpus includes Wikipedia pageviews to 2023 and Google Trends to 2022. Overlap would flatter the models, and the 2019–2023 stretch was actually their weakest.

**Likely questions**

- **Did you fine-tune the foundation models?**
  No, we tested them zero-shot, as planned in the proposal. Fine-tuning is possible and is our main next step, but for direction it would likely learn noise. It is most promising for volatility and correlation, where there is signal.
- **How does a price forecast become a probability of up?**
  The model outputs a range of possible future prices as quantiles. We read off how much of that range lies above today's level; that share is P(up).
- **Could the models have seen 2019–2025 during pretraining?**
  We can't rule it out, since none publishes a cutoff. But memorizing the test period would make them look better, and they scored at or below chance, with their weakest stretch in 2019–2023.
- **Why did they do slightly worse than a coin flip?**
  TimesFM in particular has a habit of expecting a fall after a rise. That bet doesn't pay on SPY, especially in sharp drop-and-rebound years like 2020, 2022 and 2025.
- **Isn't 0.54 good?**
  It's the best number we have, but its 95% confidence interval includes 0.50, so we can't claim it beats a coin flip. We present it as a lead to test on new data.

---

## 8. Q3: Do related markets and macro data help? Barely (50 s)

**On the slide**

- Other markets added to SPY's own history: about +0.01, not significant
- Federal Reserve macro data: about +0.01, not significant
- 66 more features × 18 selection methods: the validation winner fell to chance on test

**Say**

Related markets and macro data added about one point, never significantly. Choosing among many features overfit: the best method on validation fell back to chance on the test. But this is where the little signal that exists lives, and the next slide shows why that matters.

**Background**

- Ablation in the main notebooks: logistic regression with all features vs SPY-only features gained +0.006 (1-day) and +0.010 (5-day) balanced accuracy, not significant. For boosted trees at 5 days, adding other markets made results slightly worse.
- FRED study: 21 macro features (credit spreads, yield curves, financial stress, jobless claims, policy uncertainty), each lagged to its real publication date. About +0.01 AUC in 10 of 12 comparisons; none significant.
- Feature study: 66 extra Yahoo-based features and 18 selection methods, 648 validation runs. Mutual-information selection won on validation (AUC 0.55) and dropped to 0.51 on test.
- Most interesting lead: a drift-aware 'sign-stability' selector that keeps only features whose link with returns had the same sign year after year. It reached 0.532 balanced accuracy at 5 days (p = 0.30) and kept choosing long-term momentum features.

**Likely questions**

- **Why didn't macro data help?**
  Markets price in public news quickly, often before the official data is even published. By the time a jobless-claims number is released, prices already reflect it.
- **What is feature-selection overfitting?**
  If you try many ways to pick features and keep the one that looks best on validation, part of its success is luck. That luck doesn't repeat on new data, which is exactly what happened to the winner.
- **Did you use point-in-time macro data?**
  We lagged each series to its real publication date, so the model only sees what was public. FRED serves today's revised values, not first releases, which is a small remaining limitation.

---

## 9. Why? 1. There is almost no signal (60 s)

**On the slide**

- A model fed only SPY's own past prices scores a coin flip
- That is exactly what the foundation models read
- The small signal that exists is in links to other markets, and it is weak

**Say**

We fed our simple model only SPY's own price history, the same input the foundation models get, and it scored a coin flip too. So the foundation models weren't missing something: there's nothing in SPY's own chart to find. What little signal exists comes from comparing SPY with other markets, which answers Q3: it helps a little, but not enough to measure.

**Background**

- TimesFM root-cause study: the same logistic regression trained once on different feature groups. SPY closing prices only: AUC 0.497 (1-day) and 0.491 (5-day). Other-asset features at 5 days: 0.539. All 23 core features: 0.508 / 0.536. None significant after correction.
- Daily SPY returns have almost no autocorrelation (about −0.10 one day apart), so past returns say very little about the next one.
- This matches decades of finance research: index returns are close to unpredictable at short horizons (Welch & Goyal 2008), and what predictability exists is small and unstable.

**Likely questions**

- **If there's no signal, how do hedge funds make money?**
  Mostly not by predicting the index's direction. Quant funds predict which stocks beat others across thousands of stocks, where market-wide noise cancels and tiny edges add up over many independent bets. Many also profit from speed, market making or risk premia.
- **Couldn't a better model find the signal?**
  We tried models from linear regression up to 331-million-parameter transformers, and all landed in the same place. When every tool fails the same way, the limit is the data.
- **Is this the efficient market hypothesis?**
  It's consistent with it. SPY is the most-watched asset in the world, so easy patterns in its own price get traded away quickly.

---

## 10. Why? 2. The drift that matters is even smaller (60 s)

**On the slide**

- The market drifts a lot, but the part that predicts direction is tiny
- Fake data with a planted reversal, same code:
- Strong signal: adapting gains +0.22
- SPY-sized signal: adapting gains +0.02, too small to detect

**Say**

Adapting only helps if the relationship you're predicting changes, and for SPY that relationship is tiny. A change in something tiny is tiny. We proved our methods work with fake data where we planted a complete reversal. With a strong signal, adapting gained 0.22. With a signal as weak as SPY's, it gained 0.02, smaller than seven years of data can detect.

**Background**

- Synthetic generator (experiments/audit_synth.py): 6 random features with mild day-to-day memory on SPY's calendar, the same 5-day label delay, and a label = 1 if a known formula of the features plus noise is positive. In 2021 the main feature's effect flips sign.
- Signal strength is a dial. Strong setting: a perfect model reaches AUC about 0.75. SPY-like setting: about 0.54, close to our real models.
- With the strong signal, the best adaptive method gained +0.22 AUC and the drift detectors fired right at the flip. With no drift, adaptation gained nothing.
- Gain numbers are in AUC (best method over the test period).
- Retraining on a schedule needs no detector at all, and it still couldn't gain more than about +0.02 with an SPY-sized signal. So even perfect drift detection wouldn't rescue SPY.

**Likely questions**

- **Where does the fake data come from?**
  We generated it ourselves with a known formula, so we know exactly when and how the relationship changes. That lets us check whether the methods can find a change that we know is there.
- **Why not use a standard drift benchmark like SEA or the rotating hyperplane?**
  Those assume instant labels, independent samples and strong signals. We built a variant of the rotating hyperplane with SPY's label delay, mild day-to-day memory and an adjustable signal strength. One gap: our fake labels don't overlap the way SPY's 5-day labels do.
- **Isn't drift 'large' in your data, though?**
  The inputs and the base rate drift a lot. What's tiny is the drift in the relationship between inputs and direction, because that relationship is tiny to begin with.

---

## 11. Why? 3. Our tools assume things SPY doesn't have (50 s)

**On the slide**

- Drift detectors assume instant answers. SPY: a week's prediction is graded a week later.
- They assume independent days. SPY: calm and turbulent stretches last months.
- Foundation models learned from data with clear trends and cycles. SPY: almost pure noise.

**Say**

Drift-detection tools expect to learn the right answer right away and to see independent data points; SPY gives neither. The foundation models were pretrained on weather, energy and sales series with strong patterns, and they're trained to get the spread of outcomes right, not whether a tiny average is above zero. With nothing real to find, TimesFM fell back on a habit, after a rise expect a fall, which doesn't pay on SPY.

**Background**

- Delayed labels: with 5-day labels, a detector learns about a change at least a week late. Overlapping labels (neighbouring windows share 4 of 5 days) also make the error stream look like more evidence than it is.
- Dependence: the size of today's move correlates 0.32 with tomorrow's, and still 0.23 twenty days apart. Standard drift benchmarks assume zero.
- Foundation-model training loss rewards getting the width of the forecast right (about ±1% a day), not whether its tiny centre (about +0.05%) is above zero, which is what direction depends on.
- TimesFM's habit: the correlation between SPY's past 20-day move and TimesFM's forecast is −0.64 (after a rise, it expects a fall). The past 20-day move's actual correlation with the next 5 days was 0.00, so the bet doesn't pay.

**Likely questions**

- **Couldn't you fix the delayed-label problem?**
  We handled what we could: purging so models only learn from known outcomes, and the VIX trigger, which doesn't need labels at all. Neither helped, because the deeper problem is the weak signal.
- **Why would a model trained on weather data work on stocks at all?**
  Many series share patterns like trends, seasonality and mean reversion, which is why these models do well on volatility. Stock direction has almost none of those regularities.
- **Where does TimesFM's 'after a rise, expect a fall' habit come from?**
  Our exploratory tests found it's much stronger on real SPY charts than on random ones, and it follows how much the chart tends to give back its recent moves. We haven't pinned down the exact trigger.

---

## 12. Where drift adaptation works, and our answer (60 s)

**On the slide**

- Volatility is predictable: every model beats a naive guess
- Adapting helps when a target really shifts: refitting cut stock–bond correlation error by 15%
- Our answer: drift is real, but SPY's direction has almost no signal to adapt to
- A well-supported negative result
- Thank you. Questions?

**Say**

As planned, we tested targets with clearer regime shifts. Volatility is predictable, and when the stock–bond correlation flipped in 2022, adapting helped. So drift adaptation works where there's a real signal that shifts. For SPY's direction there isn't one. Our proposal said a well-supported negative result would still be a meaningful answer, and that's what we have.

**Background**

- Volatility: Chronos-2 beat a naive 'same as last month' forecast by 32% in error (MSE), but a simple HAR regression trained once was 3–7% better still. No adaptive version beat HAR trained once, because lagged volatility and the VIX already track regimes.
- Stock–bond correlation: refitting monthly cut MSE from 0.119 to 0.102 (−15%), robust across settings (p = 0.02 within that study, about 0.08 after study-wide correction). About 94% of the gain is removing the stale bias. Caveat: it does not beat a simple rule, 'next month equals the last 63 days' (MSE 0.109).
- Limitations to say out loud: the 2019–2025 test years were reused across studies; the foundation models were zero-shot, never fine-tuned; FRED data is revised, not first releases; parts of the code were written with an AI assistant (Claude), as declared in the proposal.
- Next steps: fine-tune Chronos and TimesFM on volatility and correlation; test the momentum lead and the simple model on untouched 2026 data.

**Likely questions**

- **So what was your best model?**
  For direction, a logistic regression trained once. It was not significantly better than always predicting up, and that is the finding. For probability quality, a calibrated ARMAX had the best Brier score at 1 day.
- **Is a negative result useful?**
  Yes. It tells practitioners not to spend effort on drift adaptation for index direction, explains why with evidence, and shows where adaptation does pay off.
- **Could this make money?**
  Not from direction. As a side analysis, holding less SPY when recent volatility was high raised the Sharpe ratio from 0.95 to 1.10 and cut the worst loss from −32% to −22%, but seven years is too short to make that significant.
- **What would you do with more time?**
  Fine-tune the foundation models on volatility and correlation, where there is signal; and test our best leads once on 2026 data that nobody has looked at.

---

## 13. Backup slides

Not presented. Use only if a question needs them.

---

## 14. Backup: VIX for risk, not direction

**On the slide**

- Hold more SPY when volatility is low, less when it is high (Moreira & Muir 2017)
- Sharpe ratio 1.10 vs 0.95 for buy-and-hold · worst loss −22% vs −32%
- Not significant: Sharpe gain +0.15, 95% CI [−0.29, +0.67]
- The VIX version did worse than 20-day realized volatility (Sharpe 0.98)

**Say**

Use only if asked about trading or the VIX. Volatility tells you how much risk you're taking, not where the market goes.

**Background**

- Weight = min(cap, c / estimated variance), with c chosen on earlier data so the strategy matches buy-and-hold's volatility. Validation picked 20-day realized variance with a cap of 2. Costs: 5 basis points per unit of turnover.
- Sharpe ratio = average return divided by its volatility, annualized. About 0.4 is typical for the S&P 500 over the long run; 2019–2025 was unusually strong at 0.95.

---

## 15. Backup: the ARMAX ladder

**On the slide**

- Textbook ARMAX: worse than always-up (probabilities far too low)
- + calibration for skewed returns: fixes the probabilities (significant)
- + intraday/overnight split · + GARCH volatility · + inputs and retraining chosen on validation
- Best: 1-day balanced accuracy 0.523, not significant

**Say**

Use if asked about industry baselines. Each step fixed a property of this data, but none added direction skill.

**Background**

- Validation chose no outside inputs at both horizons, because the inputs made forecasts worse on unseen data.
- The final ARMAX had a significantly better Brier score than the logistic regression at 1 day: its probabilities were honest, but they never said anything useful about direction.

---

## 16. Backup: TimesFM-3 year by year (5-day AUC)

**On the slide**

- Calm years (2019, 2021, 2023, 2024): about 0.48–0.51
- 2020 (COVID crash): 0.38 · 2022 (bear market): 0.39 · 2025 (tariff shock): 0.43
- It fails most in sharp drop-and-rebound years

**Say**

Use if asked where the foundation models failed. In calm years they look like a coin flip; in crash-and-rebound years their 'expect a reversal' habit backfires.

**Background**

- Source: TIMESFM_OVERVIEW.md, section 3 (timesfm-3 branch).
