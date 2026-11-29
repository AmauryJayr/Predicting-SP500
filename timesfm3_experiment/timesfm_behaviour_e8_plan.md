# TimesFM-3 behaviour E8: in real SPY windows that do not give back their monthly moves, what else carries the reversal lean? (plan, locked before any new forecast)

Exploratory follow-up to E7 and its post-hoc check 9E (`timesfm_behaviour_e7_plan.md`, `timesfm_behaviour_e7_posthoc.py`). Same model, same `predict_batch` flags via `timesfm_behaviour_sim.fc`, univariate SPY-only, price-level input, context 256, default settings, `torch.manual_seed` before each call (inside `fc`), P(up) read-out `timesfm_behaviour_sim.p_up_levels`, h = 5 primary and h = 1 secondary. Nothing here is a confirmatory test; readings in the write-up are marked as readings; no multiple-testing correction.

Background facts (no forecast outputs used; computed from the cached E7 window levels only, before this plan was written):
- 9E found real SPY windows with VR(20) of 0.85 to 1.1 or above still lean -0.35 to -0.42, but VR(20) from 11 non-overlapping sums is very noisy (sampling sd roughly 0.4).
- With the overlapping-sum combined index defined in A1 below (GVR), the real windows have percentiles 5/25/50/75/95 of 0.54/0.60/0.66/0.73/0.91, and only 152 of 1,500 windows have GVR >= 0.85. Shuffle, iid and signflip backgrounds have median GVR 0.92 (5th to 95th percentile about 0.5 to 1.6). Because 152 < 200 the pre-specified fallback below applies for the main group.

Constants: `SEED_BEH = 20261125`; E8 random draws use `default_rng([SEED_BEH, 8, k])` with k = 1 inblock20, 2 inblock5, 3 iaaft start, 4 oldpart_shuffle, 5 the year-cluster resamples (a new component, different from E7's `[SEED_BEH, 7, 5]`). Windows: exactly the E7 windows (`results/timesfm_behaviour_cache/e7_ends.npy`, `e7_A_real_levels.npy`; 1,500 windows of 256 log prices, ends 2007 to 2018). r = the window's 255 daily log returns; "untouched part" = r[:235] (first 235 returns, days 1 to 236). Ranges: 95% percentile ranges from 1,000 resamples of the 12 calendar years of the window end dates (clusters), one shared set of resamples for every range, so differences are paired. Lean = Spearman of P(up) (points) with the last 20-day log move of the same chart (`L[-1] - L[-21]`), as in E7.

## Part A (no new forecasts: cached E7 part-A forecasts `e7_A_{real,shuffle,iid,signflip}.npz`)

### A1. Better back-and-forth measures, regrouping
Measures on r[:235] of each chart (for random backgrounds: the background's own first 235 returns):
- VR(k) = Lo-MacKinlay overlapping variance ratio with the small-sample correction: n = 235, mu = mean(r), s1 = sum((r - mu)^2)/(n - 1), sums = all n - k + 1 overlapping k-day sums, m = k (n - k + 1)(1 - k/n), sk = sum((sums - k mu)^2)/m, VR(k) = sk / s1. For k = 5, 10, 20, 40, 60.
- Combined index GVR = exp(mean(log VR(10), log VR(20), log VR(40))). 1 = random walk, below 1 = gives back moves.
- AC1 = lag-1 autocorrelation of r[:235].
- VR20_9E = the 9E measure (11 non-overlapping sums of days 16 to 235), only to show how it relates to GVR (Spearman and a cross-count of windows with VR20_9E >= 0.85 and GVR >= 0.85).
Regrouping (real, shuffle, iid, signflip; each by its own GVR): bins [0, 0.45), [0.45, 0.65), [0.65, 0.85), [0.85, 1.1), [1.1, inf) (the 9E edges). Per bin: n, median GVR, lean with range (bins with fewer than 60 windows: n only, no range; a resample needs at least 30 windows in the bin). Also lean(low-GVR half) minus lean(high-GVR half), halves split at the background's own median GVR (recomputed inside each resample), and the same median-split difference for VR(5), VR(10), VR(20), VR(40), VR(60) and AC1 (AC1: low-AC1 half minus high-AC1 half).
Same-window comparison: groups defined by the REAL window's GVR (below). In each group the lean of real, shuffle, iid, signflip on the same windows, and (background minus real) with range.
Main group G ("not back-and-forth by the better measure"): real windows with GVR >= 0.85; if fewer than 200 windows, instead the top 40% of real windows by GVR (600 windows). Because of the background fact above, G = the top 40% (GVR at or above the 60th percentile of the real windows). Secondary groups: G0 = real windows with GVR >= 0.85 (152 windows, small), REST = real windows not in G, ALL.
Pre-specified label for the key result (h = 5, group G, real windows): "the residual lean persists" if the real lean in G is <= -0.25 with the range's upper end below 0 AND (iid minus real on the same windows) has a range above 0; "the residual lean is weak" if the real lean in G is above -0.15 or its range includes 0; otherwise "partly".

### A2. Candidate carriers inside G (observational, real windows only)
Candidates (computed per real window): 
1. lvr = log(sd(r[235:], ddof=1) / sd(r[:235], ddof=1)).
2. AC1 of r[:235].
3. VR(5) (overlapping, as above) on r[:235].
4. eff20 = |sum(r[235:])| / sum(|r[235:]|) (efficiency of the last 20 days).
5. pos = (L[255] - mean(L[:236])) / sd(r[:235]) (final log price vs the mean of the first 236 log prices, in daily-sd units).
6. dd = (max(L[0:256]) - L[255]) / sd(r[:235]) (drawdown at the window end, daily-sd units).
7. skewness of r[:235]; 8. excess kurtosis of r[:235] (scipy, Fisher).
9. vclust = lag-1 autocorrelation of |r[:235]|.
10. vol = sd(r[:235]) (added because 9C found a link of volatility level to the response).
Per candidate and per group (G, and ALL for reference), h = 5 and h = 1: (a) lean in the high half minus lean in the low half (median split within the group, median recomputed inside each resample), with range; (b) the coefficient of the 20-day move in the joint OLS of P(up) (points) on standardized z20 and z5 (z = move / (sd(r[:235]) sqrt(k)), then standardized within the group once), without and with the candidate added as a third standardized input; range from the same resamples. Reading rule written down in advance: a candidate is called "a carrier" only if its median-split difference has a range excluding 0 AND the 20-day coefficient shrinks by at least 25% when it is added; "goes with the lean" if only the first holds; otherwise "no visible link". Also the Spearman of each candidate with GVR in G (to see overlap).

## Part B (new forecasts, SPY-only, price-level input, 1,500 per background)
Each altered background keeps the window's start level `L[0]` and is built from the real window's 255 daily returns r, levels = `L[0]` + cumsum (as E7 `levels_from`):
- B1 `inblock20`: shuffle the days inside blocks of 20 returns aligned to the window END (blocks [235:255], [215:235], ..., [15:35]; the leftover first 15 returns [0:15] are one block). Keeps every aligned 20-day sum.
- B2 `inblock5`: shuffle within 5-return blocks aligned to the END (51 blocks [0:5], ..., [250:255]). Keeps every aligned 5-day sum.
- B3 `iaaft`: IAAFT surrogate of the 255 returns: start from a random permutation (draws from RNG k = 3, window by window), then up to 100 iterations of (set the Fourier amplitudes to those of the real returns keeping the current phases; rank-remap to the sorted real values); stop early if the series no longer changes. The output is the rank-remapped series, so the set of returns is exactly the real set.
- B4 `volnorm`: s2 starts as mean(r[:20]^2); for t = 0..254: z_t = r_t / sqrt(s2), then s2 = 0.94 s2 + 0.06 r_t^2 (the volatility estimate uses only earlier days); then z is rescaled to the window's own mean and sd: (z - mean(z)) / sd(z) * sd(r) + mean(r) (sd with ddof 1, over all 255 returns).
- B5 `oldpart_reverse`: r[:235] reversed in time; r[235:] real.
- B6 `oldpart_mirror`: r[:235] replaced by 2 mean(r[:235]) - r[:235] (ups and downs swapped around the older part's own mean); r[235:] real.
- B7 `oldpart_shuffle`: r[:235] randomly permuted (RNG k = 4, window by window); r[235:] real.
Sanity check (new forecasts of an unaltered input, 64 windows spaced over the sorted windows, `np.linspace(0, 1499, 64)` rounded): the quantiles must equal the cached E7 real forecasts; report the largest absolute quantile difference.

Measures per B background, h = 5 primary and h = 1, for sets ALL, G, G0, REST (membership fixed by the REAL window's GVR):
- lean with range (move = the background's own last 20-day move; secondary: lean against the real window's last 20-day move);
- difference (background lean minus real lean on the same windows) with range;
- share of the real-to-shuffle gap closed = (background - real) / (shuffle - real), with shuffle the E7 `shuffle` background lean on the same windows; percentile range of the ratio over resamples with a finite ratio (unstable when the gap is small);
- median GVR and median AC1 of the background (first 235 returns), and for every background the median |lvr| and the correlation of the last 20-day move with lvr (checks whether B4 removed the volatility level shifts and the move-volatility link; before locking, on the construction only, B4 had median |lvr| 0.20 against 0.34 for real and kept the move-lvr correlation (-0.50 against -0.49 for real), so it is expected to remove volatile and calm stretches but not that link);
- "old-style" read-out for comparison with `TIMESFM_REPORT.md` ("What inside TimesFM causes the bet on a turn", step 4): Pearson correlation over windows of (median 5-day forecast, quantile index 4 at step 5, minus the last level) with the last 20-day move, for real, B5, B6, B7 and the E7 whole-window shuffle/mirror/reverse backgrounds. Different from the old run in: 1,500 windows from 2007 to 2018 instead of the 2019 to 2025 test days, detrending as shipped (default) instead of switched off, one seed.
Pre-specified labels (h = 5, set G primary; the same rule is reported for ALL): first, the reference gap (shuffle minus real) in that set must have a range excluding 0, otherwise the share is not interpreted ("reference gap not clear"). Then "removes the residual lean" if the range of the difference is above 0 and share >= 0.5; "keeps it" if share <= 0.2; otherwise "in between". Backgrounds whose difference range includes 0 are additionally described as "no detectable change".

## Counts and outputs
New forecasts: 7 x 1,500 = 10,500 plus 64 sanity = 10,564. Numbers examined (rough): A1 4 backgrounds x (5 bins + 7 median splits) x 2 horizons plus same-window groups 4 groups x 4 backgrounds x 2; A2 10 candidates x 2 groups x 2 horizons x 4 numbers; B 7 backgrounds x 4 sets x 2 horizons x about 4 numbers plus the old-style read-out 7 numbers. Exploratory, no multiple-testing correction.
Files: `timesfm_behaviour_e8.py` (subcommands run / analyze), caches `results/timesfm_behaviour_cache/e8_*` (git-ignored), `results/timesfm_behaviour_e8_*.csv`, optionally `figures/timesfm_behaviour_e8.png`, a new section 10 in `TIMESFM_BEHAVIOUR.md`, lock `results/timesfm_behaviour_e8_lock.json`.
