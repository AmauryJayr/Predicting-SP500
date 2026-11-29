"""TimesFM-3 behaviour study, E8: in real SPY windows that do not give back their monthly moves, what else carries the lean?
Design (locked before any new forecast): timesfm_behaviour_e8_plan.md, lock results/timesfm_behaviour_e8_lock.json.
  python timesfm_behaviour_e8.py run [names,comma-separated | sanity | all]   new forecasts (resumable; cache results/timesfm_behaviour_cache/e8_*)
  python timesfm_behaviour_e8.py analyze                                      writes results/timesfm_behaviour_e8_*.csv and figures/timesfm_behaviour_e8.png
Part A reuses the cached E7 part-A forecasts (no new forecasts). Threads: env BEH_THREADS (default 8)."""
import sys

import numpy as np
import pandas as pd
from scipy.stats import skew, kurtosis

import timesfm_behaviour_sim as S
import timesfm_behaviour_e7 as E7
import timesfm_behaviour_e7_posthoc as PH
from tf_paths import RES_DIR

N_WIN, K_SEED, NBOOT, HS = E7.N_WIN, 8, E7.NBOOT, (5, 1)
RNG = lambda k: np.random.default_rng([S.SEED_BEH, K_SEED, k])
OUT = lambda n: RES_DIR / f"timesfm_behaviour_e8_{n}.csv"
B_BGS = ["inblock20", "inblock5", "iaaft", "volnorm", "oldpart_reverse", "oldpart_mirror", "oldpart_shuffle"]
A_BGS = ["real", "shuffle", "iid", "signflip"]
EDGES = [0.45, 0.65, 0.85, 1.1]                      # the 9E bin edges
BIN_NAMES = ["<0.45", "0.45-0.65", "0.65-0.85", "0.85-1.1", ">1.1"]
KS = (5, 10, 20, 40, 60)
LAMBDA, IAAFT_ITERS = 0.94, 100


# ------------------------------------------------------------------------------------------ measures
def lm_vr(r, k):
    """Lo-MacKinlay overlapping variance ratio with the small-sample correction; r (N, n)."""
    N, n = r.shape
    mu = r.mean(1, keepdims=True)
    s1 = ((r - mu) ** 2).sum(1) / (n - 1)
    cs = np.concatenate([np.zeros((N, 1)), np.cumsum(r, 1)], 1)
    sums = cs[:, k:] - cs[:, :-k]
    m = k * (n - k + 1) * (1 - k / n)
    return ((sums - k * mu) ** 2).sum(1) / m / s1


def ac(x, lag=1):
    a, b = x[:, :-lag], x[:, lag:]
    a, b = a - a.mean(1, keepdims=True), b - b.mean(1, keepdims=True)
    return (a * b).sum(1) / np.sqrt((a ** 2).sum(1) * (b ** 2).sum(1))


def feats(L):
    """Back-and-forth measures of the untouched first 235 returns of each chart."""
    r = np.diff(L, axis=1)[:, :235]
    d = {f"VR{k}": lm_vr(r, k) for k in KS}
    d["GVR"] = np.exp(np.mean([np.log(d[f"VR{k}"]) for k in (10, 20, 40)], axis=0))
    d["AC1"] = ac(r)
    d["VR20_9E"] = PH.vr20(np.diff(L, axis=1))
    return d


def candidates(L):
    """A2 candidates of real windows (see plan)."""
    r = np.diff(L, axis=1)
    o, last = r[:, :235], r[:, 235:]
    sd = o.std(1, ddof=1)
    lvr = np.log(last.std(1, ddof=1) / sd)
    eff = np.abs(last.sum(1)) / np.abs(last).sum(1)
    pos = (L[:, -1] - L[:, :236].mean(1)) / sd
    dd = (L.max(1) - L[:, -1]) / sd
    return {"lvr (log sd last 20 / sd earlier 235)": lvr, "lag-1 autocorrelation of daily returns": ac(o),
            "VR(5), short scale": lm_vr(o, 5), "efficiency of last 20 days": eff,
            "final price vs mean of first 236 (sd units)": pos, "drawdown at window end (sd units)": dd,
            "skewness": skew(o, axis=1), "excess kurtosis": kurtosis(o, axis=1),
            "volatility clustering (autocorr of |r|, lag 1)": ac(np.abs(o)), "volatility level (sd of daily returns)": sd}


# ------------------------------------------------------------------------------------------ backgrounds
def iaaft(x, rng):
    n = len(x)
    s, amp = np.sort(x), np.abs(np.fft.rfft(x))
    y = rng.permutation(x)
    for _ in range(IAAFT_ITERS):
        y2 = np.fft.irfft(amp * np.exp(1j * np.angle(np.fft.rfft(y))), n=n)
        new = s[np.argsort(np.argsort(y2))]
        if np.array_equal(new, y):
            break
        y = new
    return y


def block_edges(first, step, n=255):
    """block edges aligned to the END: blocks [n-step, n), [n-2step, n-step), ...; leftover first returns form their own block."""
    e = list(range(n, 0, -step))[::-1]
    return ([0] if e[0] != 0 else []) + e


def inblock(r, g, step):
    e = block_edges(0, step)
    out = r.copy()
    for i in range(len(r)):
        for a, b in zip(e[:-1], e[1:]):
            out[i, a:b] = g.permutation(r[i, a:b])
    return out


def volnorm(r):
    N, n = r.shape
    s2 = (r[:, :20] ** 2).mean(1)
    z = np.empty_like(r)
    for t in range(n):
        z[:, t] = r[:, t] / np.sqrt(s2)
        s2 = LAMBDA * s2 + (1 - LAMBDA) * r[:, t] ** 2
    zs = (z - z.mean(1, keepdims=True)) / z.std(1, ddof=1, keepdims=True)
    return zs * r.std(1, ddof=1, keepdims=True) + r.mean(1, keepdims=True)


def backgrounds(lv):
    r = np.diff(lv, axis=1)
    out = {}
    out["inblock20"] = inblock(r, RNG(1), 20)
    out["inblock5"] = inblock(r, RNG(2), 5)
    g3 = RNG(3)
    out["iaaft"] = np.stack([iaaft(x, g3) for x in r])
    out["volnorm"] = volnorm(r)
    rv = r.copy()
    rv[:, :235] = r[:, :235][:, ::-1]
    out["oldpart_reverse"] = rv
    mr = r.copy()
    mr[:, :235] = 2 * r[:, :235].mean(1, keepdims=True) - r[:, :235]
    out["oldpart_mirror"] = mr
    g4 = RNG(4)
    sh = r.copy()
    sh[:, :235] = np.stack([g4.permutation(x) for x in r[:, :235]])
    out["oldpart_shuffle"] = sh
    return out


# ------------------------------------------------------------------------------------------ run
def cmd_run(which="all"):
    import timesfm_behaviour_run as R
    lv = np.load(S.CACHE / "e7_A_real_levels.npy")
    x0 = lv[:, 0]
    assert lv.shape == (N_WIN, 256)
    bgs = backgrounds(lv)
    names = (["sanity"] + B_BGS) if which == "all" else which.split(",")
    m = R.model()
    for nm in names:
        if nm == "sanity":
            idx = np.round(np.linspace(0, N_WIN - 1, 64)).astype(int)
            q = S.fc(m, list(lv[idx]))
            ref = np.load(S.CACHE / "e7_A_real.npz")["q"][idx]
            d = float(np.abs(q - ref).max())
            pd.Series({"n_windows_checked": 64, "max_abs_quantile_diff": d}).to_csv(OUT("sanity"), header=["value"])
            print("SANITY max |dq| vs cached E7 real forecasts:", d, flush=True)
            continue
        L = E7.levels_from(x0, bgs[nm])
        np.save(S.CACHE / f"e8_{nm}_levels.npy", L)

        def make(a, b, L=L):
            return dict(q=S.fc(m, list(L[a:b])))
        S.run_cached(S.CACHE / f"e8_{nm}.npz", N_WIN, make, chunk=250)


# ------------------------------------------------------------------------------------------ analysis helpers
def boots_e8(dates):
    yrs = pd.DatetimeIndex(dates).year.to_numpy()
    uy = np.unique(yrs)
    groups = [np.where(yrs == y)[0] for y in uy]
    rng = RNG(5)
    return [np.concatenate([groups[j] for j in rng.integers(0, len(uy), len(uy))]) for _ in range(NBOOT)]


def rng_(b):
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def lean_boot(y, x, boots, mask=None, minn=30):
    """point lean and per-resample leans (NaN when fewer than minn windows) within mask."""
    m = np.ones(len(y), bool) if mask is None else mask
    pt = E7.spear(y[m], x[m])
    bs = []
    for ix in boots:
        s = ix[m[ix]]
        bs.append(E7.spear(y[s], x[s]) if len(s) >= minn else np.nan)
    return pt, np.array(bs)


def split_diff(y, x, v, boots, low_minus_high=True, mask=None):
    """lean(low-v half) - lean(high-v half), medians within the (resampled) group."""
    def f(ix):
        s = ix if mask is None else ix[mask[ix]]
        lo = v[s] < np.median(v[s])
        return E7.spear(y[s][lo], x[s][lo]) - E7.spear(y[s][~lo], x[s][~lo])
    base = np.arange(len(y))
    pt = f(base)
    return pt, np.array([f(ix) for ix in boots])


def ld(b):
    b = b[np.isfinite(b)]
    return rng_(b) if len(b) else (np.nan, np.nan)


# ------------------------------------------------------------------------------------------ analyze
def cmd_analyze():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ends = np.load(S.CACHE / "e7_ends.npy")
    dates = pd.DatetimeIndex(E7.tl.panel()["dates"][ends])
    boots = boots_e8(dates)
    Lr = np.load(S.CACHE / "e7_A_real_levels.npy")
    fr = feats(Lr)
    gv = fr["GVR"]
    # ---- groups by the REAL window's GVR
    n_ge = int((gv >= 0.85).sum())
    G0 = gv >= 0.85
    if n_ge >= 200:
        G = G0.copy()
    else:
        G = gv >= np.quantile(gv, 0.60)
    sets = {"G": G, "G0": G0, "REST": ~G, "ALL": np.ones(N_WIN, bool)}
    print("GVR>=0.85:", n_ge, "| G size:", int(G.sum()), "| G threshold (min GVR in G): %.3f" % gv[G].min(), flush=True)

    A = {}
    for bg in A_BGS:
        L = np.load(S.CACHE / f"e7_A_{bg}_levels.npy")
        z = np.load(S.CACHE / f"e7_A_{bg}.npz")
        A[bg] = dict(L=L, q=z["q"], x20=E7.trail(L, 20), f=feats(L), y={h: E7.pts(z["q"], L, h) for h in HS})
    # ================= A1
    rows = []
    # (i) how noisy was the 9E measure
    from scipy.stats import spearmanr
    c9 = float(spearmanr(fr["VR20_9E"], gv)[0])
    cross = dict(spearman_9E_VR20_vs_GVR=c9, n_9E_ge_0p85=int((fr["VR20_9E"] >= 0.85).sum()), n_GVR_ge_0p85=n_ge,
                 n_both=int(((fr["VR20_9E"] >= 0.85) & (gv >= 0.85)).sum()),
                 median_GVR_among_9E_ge_0p85=float(np.median(gv[fr["VR20_9E"] >= 0.85])),
                 median_9E_VR20=float(np.median(fr["VR20_9E"])), median_GVR=float(np.median(gv)),
                 spearman_GVR_vs_VR20_overlapping=float(spearmanr(gv, fr["VR20"])[0]),
                 G_size=int(G.sum()), G_min_GVR=float(gv[G].min()), G_median_GVR=float(np.median(gv[G])))
    pd.Series(cross).to_csv(OUT("a1_measure_check"), header=["value"], float_format="%.4f")
    print("A1 measure check:", {k: round(v, 3) for k, v in cross.items()}, flush=True)
    # (ii) own-measure bins
    for bg in A_BGS:
        g = A[bg]["f"]["GVR"]
        b = np.digitize(g, EDGES)
        for h in HS:
            y, x = A[bg]["y"][h], A[bg]["x20"]
            pt, bs = lean_boot(y, x, boots)
            rows.append(dict(kind="all", bg=bg, h=h, bin="all", n=N_WIN, median_GVR=float(np.median(g)), lean=pt, lo=rng_(bs)[0], hi=rng_(bs)[1]))
            for k in range(5):
                m = b == k
                if m.sum() < 1:
                    continue
                pk, bk = lean_boot(y, x, boots, m)
                big = m.sum() >= 60
                rows.append(dict(kind="own-GVR bin", bg=bg, h=h, bin=BIN_NAMES[k], n=int(m.sum()), median_GVR=float(np.median(g[m])),
                                 lean=pk if big else np.nan, lo=ld(bk)[0] if big else np.nan, hi=ld(bk)[1] if big else np.nan))
            for nm in [f"VR{k}" for k in KS] + ["GVR", "AC1"]:
                v = A[bg]["f"][nm]
                p_, b_ = split_diff(y, x, v, boots)
                rows.append(dict(kind="median split (low-measure half minus high-measure half)", bg=bg, h=h, bin=nm, n=N_WIN,
                                 median_GVR=float(np.median(v)), lean=p_, lo=rng_(b_)[0], hi=rng_(b_)[1]))
    pd.DataFrame(rows).to_csv(OUT("a1_own_measure"), index=False, float_format="%.4f")
    # (iii) same windows (membership from the real window's GVR)
    rows = []
    for sn, m in sets.items():
        for h in HS:
            real_pt, real_bs = lean_boot(A["real"]["y"][h], A["real"]["x20"], boots, m)
            for bg in A_BGS:
                pt, bs = lean_boot(A[bg]["y"][h], A[bg]["x20"], boots, m)
                row = dict(set=sn, n=int(m.sum()), bg=bg, h=h, lean=pt, lo=ld(bs)[0], hi=ld(bs)[1])
                if bg != "real":
                    row.update(diff_vs_real=pt - real_pt, diff_lo=ld(bs - real_bs)[0], diff_hi=ld(bs - real_bs)[1])
                rows.append(row)
    same = pd.DataFrame(rows)
    same.to_csv(OUT("a1_same_windows"), index=False, float_format="%.4f")
    print(same[same.h == 5].round(3).to_string(index=False), flush=True)
    r5 = same[(same.h == 5) & (same.set == "G") & (same.bg == "real")].iloc[0]
    i5 = same[(same.h == 5) & (same.set == "G") & (same.bg == "iid")].iloc[0]
    if r5.lean <= -0.25 and r5.hi < 0 and i5.diff_lo > 0:
        lab = "the residual lean persists"
    elif r5.lean > -0.15 or (r5.lo < 0 < r5.hi):
        lab = "the residual lean is weak"
    else:
        lab = "partly"
    print("A1 LABEL (G, h=5):", lab, flush=True)

    # ================= A2
    cand = candidates(Lr)
    r = np.diff(Lr, axis=1)
    sd = r[:, :235].std(1, ddof=1)
    z20, z5 = E7.trail(Lr, 20) / (sd * np.sqrt(20)), E7.trail(Lr, 5) / (sd * np.sqrt(5))
    rows = []
    for sn in ("G", "ALL"):
        m = sets[sn]
        idx = np.flatnonzero(m)
        st = lambda a: (a - a[idx].mean()) / a[idx].std()
        for h in HS:
            y, x = A["real"]["y"][h], A["real"]["x20"]
            X2 = np.column_stack([st(z20), st(z5)])
            c_wo = E7.ols_coef(X2[idx], y[idx], 0)
            bs_wo = np.array([E7.ols_coef(X2[ix[m[ix]]], y[ix[m[ix]]], 0) for ix in boots])
            for nm, v in cand.items():
                X3 = np.column_stack([X2, st(v)])
                c_w = E7.ols_coef(X3[idx], y[idx], 0)
                bs_w = np.array([E7.ols_coef(X3[ix[m[ix]]], y[ix[m[ix]]], 0) for ix in boots])
                p_, b_ = split_diff(y, x, v, boots, mask=m)
                shrink = 1 - c_w / c_wo
                rows.append(dict(set=sn, h=h, candidate=nm, n=int(m.sum()), split_high_minus_low=-p_, split_lo=-rng_(b_)[1], split_hi=-rng_(b_)[0],
                                 coef_z20_without=c_wo, wo_lo=rng_(bs_wo)[0], wo_hi=rng_(bs_wo)[1],
                                 coef_z20_with=c_w, w_lo=rng_(bs_w)[0], w_hi=rng_(bs_w)[1], shrink=shrink,
                                 spearman_with_GVR_in_set=float(spearmanr(v[idx], gv[idx])[0]),
                                 mean_candidate=float(v[idx].mean()), sd_candidate=float(v[idx].std())))
    a2 = pd.DataFrame(rows)

    def tag(r_):
        excl = (r_.split_lo > 0) or (r_.split_hi < 0)
        if excl and r_["shrink"] >= 0.25:
            return "a carrier"
        return "goes with the lean" if excl else "no visible link"
    a2["label"] = a2.apply(tag, axis=1)
    a2.to_csv(OUT("a2_candidates"), index=False, float_format="%.4f")
    print(a2[(a2.h == 5)][["set", "candidate", "split_high_minus_low", "split_lo", "split_hi", "coef_z20_without", "coef_z20_with", "shrink", "label"]].round(3).to_string(index=False), flush=True)

    # ================= B
    Bd = {}
    for bg in B_BGS:
        L = np.load(S.CACHE / f"e8_{bg}_levels.npy")
        z = np.load(S.CACHE / f"e8_{bg}.npz")
        Bd[bg] = dict(L=L, q=z["q"], x20=E7.trail(L, 20), f=feats(L), y={h: E7.pts(z["q"], L, h) for h in HS})
    ref = {"real": A["real"], "shuffle": A["shuffle"]}
    x20_real = A["real"]["x20"]
    lvr_ = lambda L: np.log(np.diff(L, axis=1)[:, 235:].std(1, ddof=1) / np.diff(L, axis=1)[:, :235].std(1, ddof=1))
    rows = []
    for sn, m in sets.items():
        for h in HS:
            rp, rb = lean_boot(ref["real"]["y"][h], x20_real, boots, m)
            sp, sb = lean_boot(ref["shuffle"]["y"][h], ref["shuffle"]["x20"], boots, m)
            gap_lo, gap_hi = ld(sb - rb)
            for bg in B_BGS:
                d = Bd[bg]
                pt, bs = lean_boot(d["y"][h], d["x20"], boots, m)
                pt2, bs2 = lean_boot(d["y"][h], x20_real, boots, m)
                dd, db = pt - rp, bs - rb
                den, dbs = sp - rp, sb - rb
                shb = db / np.where(np.abs(dbs) < 1e-9, np.nan, dbs)
                share = dd / den
                shb = shb[np.isfinite(shb)]
                gap_ok = (gap_lo > 0) or (gap_hi < 0)
                if not gap_ok:
                    label = "reference gap not clear (share not interpreted)"
                elif ld(db)[0] > 0 and share >= 0.5:
                    label = "removes the residual lean"
                elif share <= 0.2:
                    label = "keeps it"
                else:
                    label = "in between"
                ndc = "no detectable change" if (ld(db)[0] < 0 < ld(db)[1]) else ""
                rows.append(dict(set=sn, n=int(m.sum()), h=h, bg=bg, lean=pt, lo=ld(bs)[0], hi=ld(bs)[1],
                                 lean_vs_real_move=pt2, lo2=ld(bs2)[0], hi2=ld(bs2)[1],
                                 diff_vs_real=dd, diff_lo=ld(db)[0], diff_hi=ld(db)[1],
                                 share_gap_closed=share, share_lo=rng_(shb)[0] if len(shb) else np.nan, share_hi=rng_(shb)[1] if len(shb) else np.nan,
                                 real_lean=rp, shuffle_lean=sp, gap_shuffle_minus_real=den, gap_lo=gap_lo, gap_hi=gap_hi,
                                 label=label, no_change=ndc,
                                 median_GVR=float(np.median(d["f"]["GVR"][m])), median_AC1=float(np.median(d["f"]["AC1"][m])),
                                 median_abs_lvr=float(np.median(np.abs(lvr_(d["L"])[m]))),
                                 corr_move_lvr=float(np.corrcoef(d["x20"][m], lvr_(d["L"])[m])[0, 1]),
                                 real_corr_move_lvr=float(np.corrcoef(x20_real[m], lvr_(Lr)[m])[0, 1]),
                                 real_median_GVR=float(np.median(fr["GVR"][m])), real_median_AC1=float(np.median(fr["AC1"][m])),
                                 real_median_abs_lvr=float(np.median(np.abs(lvr_(Lr)[m])))))
    B = pd.DataFrame(rows)
    B.to_csv(OUT("b_backgrounds"), index=False, float_format="%.4f")
    cols = ["set", "bg", "lean", "lo", "hi", "diff_vs_real", "diff_lo", "diff_hi", "share_gap_closed", "real_lean", "shuffle_lean", "label", "median_GVR", "median_AC1"]
    print(B[B.h == 5][cols].round(3).to_string(index=False), flush=True)

    # ---- old-style read-out (Pearson of median 5-day forecast move with last 20-day move), whole 1,500 windows
    rows = []
    items = {"real": A["real"], "oldpart_reverse": Bd["oldpart_reverse"], "oldpart_mirror": Bd["oldpart_mirror"], "oldpart_shuffle": Bd["oldpart_shuffle"],
             "E7 whole-window shuffle": A["shuffle"]}
    for e7bg in ("mirror", "reverse"):
        L = np.load(S.CACHE / f"e7_A_{e7bg}_levels.npy")
        items[f"E7 whole-window {e7bg}"] = dict(L=L, q=np.load(S.CACHE / f"e7_A_{e7bg}.npz")["q"], x20=E7.trail(L, 20))
    for nm, d in items.items():
        mv = d["q"][:, 4, 4] - d["L"][:, -1]
        pt = float(np.corrcoef(mv, d["x20"])[0, 1])
        bs = np.array([np.corrcoef(mv[ix], d["x20"][ix])[0, 1] for ix in boots])
        for sn in ("ALL",):
            rows.append(dict(background=nm, pearson_median_move_vs_20d=pt, lo=rng_(bs)[0], hi=rng_(bs)[1]))
    old = pd.DataFrame(rows)
    old.to_csv(OUT("oldstyle"), index=False, float_format="%.4f")
    print(old.round(3).to_string(index=False), flush=True)

    # ---- figure
    plt.rcParams.update({"font.size": 12})
    fig, ax = plt.subplots(1, 2, figsize=(15, 6.2))
    own = pd.read_csv(OUT("a1_own_measure"))
    col = {"real": "#d1495b", "shuffle": "#4c78a8", "iid": "#59a14f", "signflip": "#b07aa1"}
    for j, bg in enumerate(A_BGS):
        s_ = own[(own.kind == "own-GVR bin") & (own.bg == bg) & (own.h == 5) & own.lean.notna()]
        xs = np.array([BIN_NAMES.index(b_) for b_ in s_.bin]) + (j - 1.5) * 0.12
        ax[0].errorbar(xs, s_.lean, yerr=[s_.lean - s_.lo, s_.hi - s_.lean], fmt="o-", color=col[bg], capsize=3, label=bg)
    ax[0].set_xticks(range(5))
    ax[0].set_xticklabels(BIN_NAMES)
    ax[0].axhline(0, color="grey", lw=1)
    ax[0].set_xlabel("combined back-and-forth index (below 1 = gives back moves)")
    ax[0].set_ylabel("lean (Spearman, 5-day chance of up vs last 20 days)")
    ax[0].set_title("A1: lean by better back-and-forth index (each chart by its own index)")
    ax[0].legend(fontsize=9)
    ax[0].grid(alpha=.3)
    bb = B[(B.h == 5) & B.set.isin(["ALL", "G"])]
    ypos = {bg: i for i, bg in enumerate(B_BGS)}
    for sn, c_, off in (("ALL", "#4c78a8", -0.12), ("G", "#d1495b", 0.12)):
        s_ = bb[bb.set == sn].set_index("bg").loc[B_BGS]
        ax[1].errorbar(s_.lean, [ypos[b_] + off for b_ in B_BGS], xerr=[s_.lean - s_.lo, s_.hi - s_.lean], fmt="o", color=c_, capsize=3,
                       label="all 1,500 windows" if sn == "ALL" else "G: real windows least back-and-forth (top 40%)")
        rl = s_.real_lean.iloc[0]
        ax[1].axvline(rl, color=c_, ls="--", lw=1)
    ax[1].set_yticks(range(len(B_BGS)))
    ax[1].set_yticklabels(B_BGS)
    ax[1].set_xlabel("lean (dashed = real windows' own lean in that set)")
    ax[1].set_title("B: lean after altering a background (5-day)")
    ax[1].legend(fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
    ax[1].grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(RES_DIR.parent / "figures" / "timesfm_behaviour_e8.png", dpi=130)


if __name__ == "__main__":
    {"run": cmd_run, "analyze": cmd_analyze}[sys.argv[1]](*sys.argv[2:])
