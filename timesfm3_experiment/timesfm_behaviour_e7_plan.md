# TimesFM-3 behaviour E7: what in real SPY makes the reversal lean stronger? (plan, locked before any new forecast)

Exploratory follow-up to E4/E5 of `timesfm_behaviour_plan.md` (same model, same `predict_batch` flags via `timesfm_behaviour_sim.fc`, univariate SPY-only, price-level input, context 256, `torch.manual_seed(42)` before each call, P(up) read-out `timesfm_behaviour_sim.p_up_levels`). Nothing here is a confirmatory test. Readings in the write-up are marked as readings.

Background facts (already known before this plan, from cached E4 forecasts, no new forecasts):
- E4: Spearman of 5-day P(up) with the trailing 20-day return is -0.11 (iid), -0.16 (GARCH), -0.20 (shuffled real days), -0.50 (real SPY 2013-2018 cached days).
- On those cached real windows the trailing 20-day move goes with a rise in recent volatility (correlation of the 20-day z-move with log(sd of last 20 daily returns / sd of the earlier 235) = -0.47; about 0 on random charts), and adding that volatility ratio to a regression of P(up) roughly halves the 20-day coefficient (-4.6 to -2.5 points per standard deviation). This is observational; E7 tests it with controlled inputs.
- E5: imposing a -5% vs +5% 20-day move gives a similar spread on real and random backgrounds (5.2 vs 4.9 points at 5 days), so the gap may be in what comes with natural moves, not in the response to the net move itself.

Constants: `SEED_BEH = 20261125`; E7 random draws use `default_rng([SEED_BEH, 7, k])` with a distinct k per use. Windows: N = 1,500 real SPY 256-point log-close windows, end positions drawn without replacement, uniform over [255, last pre-2019 position], sorted. For each window: r = its 255 daily log returns, m_w = mean(r), sd_w = sd(r[:235]) (the first 235 returns, which interventions never touch), sigma20_w = sd_w * sqrt(20). SPY-like constants mu, sigma as `World()` (SPY 2008-2018).

## A. Natural backgrounds (one forecast per window per background; capture network part and trend line as E6)
Built from the same 1,500 real windows; each keeps the start level of the real window:
1. `real`: unchanged.
2. `shuffle`: the 255 returns permuted (kills all ordering; keeps the window's own return distribution and drift).
3. `iid`: m_w + sd(r) * N(0,1) (window's own mean and sd; kills fat tails as well).
4. `signflip`: m_w + s_t (r_t - m_w), s_t iid +-1 (keeps the size-of-move path, i.e. volatility clusters and regimes; kills skew, the "falls come with rising volatility" link, and autocorrelation).
5. `mirror`: m_w - (r_t - m_w) (keeps everything except direction: falls become rises, so "falls with rising volatility" becomes "rises with rising volatility").
6. `reverse`: r in reverse order.
7. `block20`: r cut into consecutive blocks [0:15], [15:35], ..., [235:255] and the block order permuted (keeps structure within 20 days, kills longer trends and regimes).
8. `rescale`: r * sigma / sd(r) (same shape, SPY-like volatility level; scale check).
9. `detrend`: r - m_w + mu (window drift replaced by the SPY-like drift).

Measures per background, h = 5 (primary) and h = 1:
- Spearman of P(up) with the trailing 20-day log return (as E4), and with 5-day.
- Slope: OLS of P(up) (points) on z20 = trailing 20-day return / sigma20 (sigma from the background's own first 235 returns).
- Joint OLS of P(up) on standardized z20, z5, and lvr = log(sd of last 20 returns / sd of the first 235); report the z20 coefficient with and without lvr (observational mediation check).
- Network-only and trend-line-only P(up), same Spearman (as E6), for every background (fills the gap noted in E6: real SPY was not split).
- Paired comparison with `real` (same windows): difference of the 20-day Spearman and of the slope, 95% range by cluster bootstrap over calendar years of the window end date (1,000 resamples, percentile).
- Share of the gap closed: (Spearman_bg - Spearman_real) / (Spearman_shuffle - Spearman_real).
Pre-specified reading: a background whose share of gap closed is >= 0.5 with the range of the difference excluding 0 "removes most of the amplification"; one whose share is <= 0.2 "keeps it".

## B. Controlled inputs: net move x recent volatility
Backgrounds: `real`, `shuffle`, `iid` (as in A). For each window the last 20 returns t = r[235:] are replaced by (t - mean(t)) * v + M / 20, with net 20-day move M = c * sigma20_w, c in {-2, -1, 0, +1, +2}, and volatility multiplier v in {0.5, 1, 2} (15 combinations; the first 235 returns are untouched; v changes only the size of the last 20 daily wiggles).
Measures (h = 5 primary, h = 1):
- Move response R(v) = mean P(up | c = +2) - mean P(up | c = -2), points, per background and v; also the full 5-point curve at v = 1.
- Volatility response V(c) = mean P(up | v = 2) - mean P(up | v = 0.5), points, per background and c.
- Ranges: paired percentile bootstrap over windows clustered by calendar year (1,000 resamples).
Pre-specified reading: if V(c) on `real` is clearly positive (range excludes 0) and the joint OLS in A shows the z20 coefficient shrinking when lvr is added, then "falls come with rising volatility and TimesFM raises P(up) after a volatility rise" is supported as one amplifier. If R(1) on `real` is not larger than on `shuffle`/`iid`, the amplification is not a stronger response to the net move itself.

## C. Which window properties go with a stronger response? (real only, no new forecasts beyond B)
Per window, response r_w = P(up | c = +2, v = 1) - P(up | c = -2, v = 1) (h = 5). Spearman of r_w with properties of the untouched first 235 returns: sd (volatility level), mean (drift), variance ratio VR(20) = var(non-overlapping 20-day sums)/(20 var(daily)) (below 1 = the window itself mean-reverts), skewness, excess kurtosis, autocorrelation of |r| at lag 1 (volatility clustering), max drawdown in sd units, position of the 236th log price vs the mean of the first 236 (in sd units). Year-cluster bootstrap ranges. Descriptive.

## Counts and outputs
Forecasts: A 9 x 1,500 = 13,500; B 3 x 15 x 1,500 = 67,500. Numbers examined: A about 9 backgrounds x 2 h x 8 measures; B 3 x 3 x 2 + 3 x 5 x 2 + curves; C 8 x 1. Exploratory, no multiple-testing correction.
Files: `timesfm_behaviour_e7.py` (subcommands run / analyze), caches `results/timesfm_behaviour_cache/e7_*.npz` (git-ignored), `results/timesfm_behaviour_e7_*.csv`, `figures/timesfm_behaviour_e7.png`, a new section in `TIMESFM_BEHAVIOUR.md`, lock `results/timesfm_behaviour_e7_lock.json`.
