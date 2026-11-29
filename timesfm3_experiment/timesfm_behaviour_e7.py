"""TimesFM-3 behaviour study, E7: what in real SPY makes the reversal lean stronger?
Design (locked before any forecast): timesfm_behaviour_e7_plan.md, lock results/timesfm_behaviour_e7_lock.json.
  python timesfm_behaviour_e7.py run [A|B]     generate forecasts (resumable; caches results/timesfm_behaviour_cache/e7_*)
  python timesfm_behaviour_e7.py analyze       write results/timesfm_behaviour_e7_*.csv and figures/timesfm_behaviour_e7.png
Threads: env BEH_THREADS (default 8)."""
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata, skew, kurtosis

import timesfm_lib as tl
import timesfm_behaviour_sim as S
from tf_paths import RES_DIR

N_WIN, K_SEED = 1500, 7
BGS = ["real", "shuffle", "iid", "signflip", "mirror", "reverse", "block20", "rescale", "detrend"]
B_BGS = ["real", "shuffle", "iid"]
CS = [-2, -1, 0, 1, 2]
VS = [0.5, 1, 2]
HS = (1, 5)
NBOOT = 1000
OUT = lambda n: RES_DIR / f"timesfm_behaviour_e7_{n}.csv"
RNG = lambda k: np.random.default_rng([S.SEED_BEH, K_SEED, k])


# ------------------------------------------------------------------------------------------ inputs
def windows():
    """End positions (sorted), real log-price windows (N,256), their dates."""
    p = tl.panel()
    last_pre = int((p["dates"] < pd.Timestamp("2019-01-01")).sum() - 1)
    ends = np.sort(RNG(0).choice(np.arange(255, last_pre + 1), size=N_WIN, replace=False))
    lv = np.stack([p["spy"][k - 255:k + 1] for k in ends])
    return ends, lv, p["dates"][ends]


def levels_from(x0, ret):
    return S.to_levels(ret, 0.0) + x0[:, None]


def backgrounds(world, lv):
    """dict name -> (N,255) returns, built from the real windows (draw order: window by window)."""
    r = np.diff(lv, axis=1)
    m, sd = r.mean(1), r.std(1, ddof=1)
    out = {"real": r}
    g1, g2, g3, g4 = RNG(1), RNG(2), RNG(3), RNG(4)
    out["shuffle"] = np.stack([g1.permutation(x) for x in r])
    out["iid"] = m[:, None] + sd[:, None] * g2.standard_normal(r.shape)
    sg = g3.choice([-1.0, 1.0], size=r.shape)
    out["signflip"] = m[:, None] + sg * (r - m[:, None])
    out["mirror"] = m[:, None] - (r - m[:, None])
    out["reverse"] = r[:, ::-1].copy()
    edges = [0, 15] + list(range(35, 256, 20))            # blocks [0:15],[15:35],...,[235:255]
    blocks = [(edges[i], edges[i + 1]) for i in range(len(edges) - 1)]
    assert len(blocks) == 13 and blocks[-1] == (235, 255)
    bl = []
    for x in r:
        perm = g4.permutation(len(blocks))
        bl.append(np.concatenate([x[blocks[j][0]:blocks[j][1]] for j in perm]))
    out["block20"] = np.stack(bl)
    out["rescale"] = r * (world.sigma / sd)[:, None]
    out["detrend"] = r - m[:, None] + world.mu
    return out


def b_input(base, c, v, sig20):
    r = base.copy()
    t = r[:, 235:]
    r[:, 235:] = (t - t.mean(1, keepdims=True)) * v + (c * sig20 / 20.0)[:, None]
    return r


# ------------------------------------------------------------------------------------------ run
def cmd_run(which="AB"):
    import timesfm_behaviour_run as R
    world = S.World()
    ends, lv, dates = windows()
    bgs = backgrounds(world, lv)
    np.save(S.CACHE / "e7_ends.npy", ends)
    x0 = lv[:, 0]
    sig20 = bgs["real"][:, :235].std(1, ddof=1) * np.sqrt(20)
    m = R.model()
    if "A" in which:
        for bg in BGS:
            L = lv if bg == "real" else levels_from(x0, bgs[bg])
            np.save(S.CACHE / f"e7_A_{bg}_levels.npy", L)

            def make(a, b, L=L):
                with S.Capture(m) as c:
                    q = S.fc(m, list(L[a:b]))
                    t = c.take()
                assert np.abs(np.sort(t["Q"], -1) - q).max() < 1e-4, np.abs(np.sort(t["Q"], -1) - q).max()
                return dict(q=q, N=t["N"], Q=t["Q"])
            S.run_cached(S.CACHE / f"e7_A_{bg}.npz", N_WIN, make, chunk=250)
        print("Capture assert held for all A chunks", flush=True)
    if "B" in which:
        for bg in B_BGS:
            for c in CS:
                for v in VS:
                    L = levels_from(x0, b_input(bgs[bg], c, v, sig20))
                    tag = f"e7_B_{bg}_c{c:+d}_v{v}"
                    np.save(S.CACHE / f"{tag}_levels.npy", L)

                    def make(a, b, L=L):
                        return dict(q=S.fc(m, list(L[a:b])))
                    S.run_cached(S.CACHE / f"{tag}.npz", N_WIN, make, chunk=250)


# ------------------------------------------------------------------------------------------ analysis helpers
def pts(q, L, h):
    return 100 * S.p_up_levels(q, L[:, -1], h)


def trail(L, k):
    return L[:, -1] - L[:, -1 - k]


def spear(x, y):
    a, b = rankdata(x), rankdata(y)
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


def ols_slope(x, y):
    x = x - x.mean()
    return float((x * (y - y.mean())).sum() / (x * x).sum())


def ols_coef(X, y, j=0):
    A = np.column_stack([np.ones(len(y)), X])
    return float(np.linalg.lstsq(A, y, rcond=None)[0][1 + j])


def split_parts(z, L, h):
    """E6 math (timesfm_behaviour_analyze.e6): network-only and trend-line-only P(up) at step h, in points."""
    N, Q = np.sort(z["N"], -1), np.sort(z["Q"], -1)
    a = L[:, -1]
    T = (Q - N).mean(-1)
    app = np.abs(T[:, 0]) > 1e-9
    s = T[:, 1] - T[:, 0]
    c = T[:, 0] - s
    r_t = a - app * c
    k = h - 1
    offs = a + app * s * h
    net = np.array([1 - np.interp(r_t[i], N[i, k], tl.QLEVELS, left=0.05, right=0.95) for i in range(len(a))])
    line = np.array([1 - np.interp(a[i], N[i, k] - N[i, k, 4] + offs[i], tl.QLEVELS, left=0.05, right=0.95) for i in range(len(a))])
    return 100 * net, 100 * line, app.mean()


def pct(x, lo=2.5, hi=97.5):
    return float(np.percentile(x, lo)), float(np.percentile(x, hi))


def make_boot(dates):
    yrs = pd.DatetimeIndex(dates).year.to_numpy()
    uy = np.unique(yrs)
    groups = [np.where(yrs == y)[0] for y in uy]
    rng = RNG(5)
    return [np.concatenate([groups[j] for j in rng.integers(0, len(uy), len(uy))]) for _ in range(NBOOT)], len(uy)


def props(L):
    """Properties of the untouched first 235 returns / first 236 log prices, per window."""
    r = np.diff(L, axis=1)[:, :235]
    sd = r.std(1, ddof=1)
    sums = r[:, 15:235].reshape(len(r), 11, 20).sum(2)
    vr = sums.var(1, ddof=1) / (20 * r.var(1, ddof=1))
    ar = np.abs(r)
    a0, a1 = ar[:, :-1] - ar[:, :-1].mean(1, keepdims=True), ar[:, 1:] - ar[:, 1:].mean(1, keepdims=True)
    ac = (a0 * a1).sum(1) / np.sqrt((a0 ** 2).sum(1) * (a1 ** 2).sum(1))
    p = L[:, :236]
    dd = (np.maximum.accumulate(p, axis=1) - p).max(1) / sd
    pos = (p[:, -1] - p.mean(1)) / sd
    return {"volatility level (sd of daily returns)": sd, "drift (mean daily return)": r.mean(1),
            "variance ratio VR(20) (below 1 = window mean-reverts)": vr, "skewness": skew(r, axis=1),
            "excess kurtosis (fat tails)": kurtosis(r, axis=1), "volatility clustering (autocorr of |return|, lag 1)": ac,
            "max drawdown (in daily-sd units)": dd, "price vs average of window (in sd units)": pos}


# ------------------------------------------------------------------------------------------ analyze
def cmd_analyze():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ends, lv, dates = windows()
    boots, ncl = make_boot(dates)
    print("year clusters:", ncl, "windows:", len(ends), flush=True)

    # ---- sanity: real natural forecasts vs cached SPY-only price_ctx256
    zr = np.load(S.CACHE / "e7_A_real.npz")
    c = np.load(RES_DIR / "timesfm_cache/price_ctx256.npz")
    ci = pd.DatetimeIndex(c["dates"]).get_indexer(pd.DatetimeIndex(dates))
    ok = ci >= 0
    diff = np.abs(zr["q"][ok] - c["q"][ci[ok]]).max() if ok.any() else float("nan")
    print(f"SANITY real vs cached price_ctx256: {ok.sum()} windows match a cached date, max |dq| = {diff:.3g}")
    pd.Series({"n_matching_dates": int(ok.sum()), "max_abs_quantile_diff": float(diff)}).to_csv(
        OUT("sanity"), header=["value"])

    # ---- A
    data = {}
    for bg in BGS:
        L = np.load(S.CACHE / f"e7_A_{bg}_levels.npy")
        z = np.load(S.CACHE / f"e7_A_{bg}.npz")
        r = np.diff(L, axis=1)
        s20 = r[:, :235].std(1, ddof=1) * np.sqrt(20)
        z20, z5 = trail(L, 20) / s20, trail(L, 5) / (r[:, :235].std(1, ddof=1) * np.sqrt(5))
        lvr = np.log(r[:, 235:].std(1, ddof=1) / r[:, :235].std(1, ddof=1))
        st = lambda x: (x - x.mean()) / x.std()
        d = dict(L=L, t20=trail(L, 20), t5=trail(L, 5), z20=z20, X2=np.column_stack([st(z20), st(z5)]),
                 X3=np.column_stack([st(z20), st(z5), st(lvr)]), lvr=lvr, app=None)
        for h in HS:
            d[("off", h)] = pts(z["q"], L, h)
            net, line, app = split_parts(z, L, h)
            d[("net", h)], d[("line", h)], d["app"] = net, line, app
        data[bg] = d

    def stats(bg, h, idx):
        d = data[bg]
        y = d[("off", h)][idx]
        o = dict(sp20=spear(y, d["t20"][idx]), sp5=spear(y, d["t5"][idx]), slope=ols_slope(d["z20"][idx], y),
                 coef_wo=ols_coef(d["X2"][idx], y, 0), coef_w=ols_coef(d["X3"][idx], y, 0),
                 net20=spear(d[("net", h)][idx], d["t20"][idx]), line20=spear(d[("line", h)][idx], d["t20"][idx]),
                 net5=spear(d[("net", h)][idx], d["t5"][idx]), line5=spear(d[("line", h)][idx], d["t5"][idx]),
                 mean_pup=float(y.mean()))
        return o
    allidx = np.arange(N_WIN)
    pt, bt = {}, {}
    for bg in BGS:
        for h in HS:
            pt[(bg, h)] = stats(bg, h, allidx)
            res = [stats(bg, h, ix) for ix in boots]
            bt[(bg, h)] = {k: np.array([r_[k] for r_ in res]) for k in res[0]}
        print("A done", bg, flush=True)
    rows, med = [], []
    names = {"sp20": "Spearman, last 20-day return", "sp5": "Spearman, last 5-day return",
             "slope": "slope, points per 1 sd of 20-day move", "net20": "network-only Spearman, 20-day",
             "line20": "trend-line-only Spearman, 20-day", "net5": "network-only Spearman, 5-day",
             "line5": "trend-line-only Spearman, 5-day", "mean_pup": "mean P(up), points"}
    for h in HS:
        for bg in BGS:
            for k, nm in names.items():
                v, b = pt[(bg, h)][k], bt[(bg, h)][k]
                row = dict(background=bg, h=h, measure=nm, value=v, lo=pct(b)[0], hi=pct(b)[1])
                if bg != "real" and k in ("sp20", "slope", "sp5"):
                    dd = pt[(bg, h)][k] - pt[("real", h)][k]
                    db = bt[(bg, h)][k] - bt[("real", h)][k]
                    row.update(diff_vs_real=dd, diff_lo=pct(db)[0], diff_hi=pct(db)[1])
                    if k in ("sp20", "slope"):
                        den = pt[("shuffle", h)][k] - pt[("real", h)][k]
                        dbs = bt[("shuffle", h)][k] - bt[("real", h)][k]
                        sh = dd / den
                        shb = db / np.where(np.abs(dbs) < 1e-9, np.nan, dbs)
                        row.update(share_gap_closed=sh, share_lo=pct(shb[np.isfinite(shb)])[0], share_hi=pct(shb[np.isfinite(shb)])[1])
                rows.append(row)
            med.append(dict(background=bg, h=h, coef_z20_without_lvr=pt[(bg, h)]["coef_wo"],
                            wo_lo=pct(bt[(bg, h)]["coef_wo"])[0], wo_hi=pct(bt[(bg, h)]["coef_wo"])[1],
                            coef_z20_with_lvr=pt[(bg, h)]["coef_w"], w_lo=pct(bt[(bg, h)]["coef_w"])[0],
                            w_hi=pct(bt[(bg, h)]["coef_w"])[1],
                            corr_z20_lvr=float(np.corrcoef(data[bg]["z20"], data[bg]["lvr"])[0, 1]),
                            share_trend_line_applied=data[bg]["app"]))
    natural = pd.DataFrame(rows)
    natural.to_csv(OUT("natural"), index=False, float_format="%.4f")
    pd.DataFrame(med).to_csv(OUT("mediation"), index=False, float_format="%.4f")

    # ---- B
    P = {}                                   # (bg,c,v,h) -> per-window points
    for bg in B_BGS:
        for c_ in CS:
            for v in VS:
                tag = f"e7_B_{bg}_c{c_:+d}_v{v}"
                L, z = np.load(S.CACHE / f"{tag}_levels.npy"), np.load(S.CACHE / f"{tag}.npz")
                for h in HS:
                    P[(bg, c_, v, h)] = pts(z["q"], L, h)
    brow = []

    def R_(bg, v, h, idx):
        return P[(bg, 2, v, h)][idx].mean() - P[(bg, -2, v, h)][idx].mean()

    def V_(bg, c_, h, idx):
        return P[(bg, c_, 2, h)][idx].mean() - P[(bg, c_, 0.5, h)][idx].mean()
    for h in HS:
        for bg in B_BGS:
            for c_ in CS:
                for v in VS:
                    mb = np.array([P[(bg, c_, v, h)][ix].mean() for ix in boots])
                    brow.append(dict(kind="mean P(up)", background=bg, h=h, c=c_, v=v, value=P[(bg, c_, v, h)].mean(),
                                     lo=pct(mb)[0], hi=pct(mb)[1]))
            for v in VS:
                b = np.array([R_(bg, v, h, ix) for ix in boots])
                brow.append(dict(kind="R(v) = P(c=+2) - P(c=-2)", background=bg, h=h, v=v, value=R_(bg, v, h, allidx),
                                 lo=pct(b)[0], hi=pct(b)[1]))
                if bg != "real":
                    dd = np.array([R_("real", v, h, ix) - R_(bg, v, h, ix) for ix in boots])
                    brow.append(dict(kind="R(v) real minus this background", background=bg, h=h, v=v,
                                     value=R_("real", v, h, allidx) - R_(bg, v, h, allidx), lo=pct(dd)[0], hi=pct(dd)[1]))
            for c_ in CS:
                b = np.array([V_(bg, c_, h, ix) for ix in boots])
                brow.append(dict(kind="V(c) = P(v=2) - P(v=0.5)", background=bg, h=h, c=c_, value=V_(bg, c_, h, allidx),
                                 lo=pct(b)[0], hi=pct(b)[1]))
                if bg != "real":
                    dd = np.array([V_("real", c_, h, ix) - V_(bg, c_, h, ix) for ix in boots])
                    brow.append(dict(kind="V(c) real minus this background", background=bg, h=h, c=c_,
                                     value=V_("real", c_, h, allidx) - V_(bg, c_, h, allidx), lo=pct(dd)[0], hi=pct(dd)[1]))
    ctl = pd.DataFrame(brow)
    ctl.to_csv(OUT("controlled"), index=False, float_format="%.4f")

    # ---- C
    pr = props(np.load(S.CACHE / "e7_A_real_levels.npy"))
    rw = P[("real", 2, 1, 5)] - P[("real", -2, 1, 5)]
    crow = []
    for nm, x in pr.items():
        b = np.array([spear(x[ix], rw[ix]) for ix in boots])
        crow.append(dict(property=nm, spearman_with_response=spear(x, rw), lo=pct(b)[0], hi=pct(b)[1],
                         mean_property=float(x.mean()), sd_property=float(x.std())))
    pd.DataFrame(crow).to_csv(OUT("props"), index=False, float_format="%.4f")
    print("mean response r_w (c=+2 minus c=-2, v=1, h=5):", rw.mean(), "sd", rw.std())

    # ---- print compact
    nat = natural[(natural.h == 5)]
    print(nat.pivot_table(index="background", columns="measure", values="value", sort=False).round(3).to_string())
    print(natural[(natural.h == 5) & natural.measure.isin([names["sp20"], names["slope"]])].round(3).to_string())
    print(pd.DataFrame(med).round(3).to_string())
    print(ctl[(ctl.h == 5) & ctl.kind.str.startswith(("R(", "V("))].round(2).to_string())
    print(pd.DataFrame(crow).round(3).to_string())

    # ---- figure
    plt.rcParams.update({"font.size": 13})
    fig, ax = plt.subplots(1, 2, figsize=(15, 7.2))
    lab = {"real": "real SPY", "shuffle": "real days, shuffled", "iid": "random normal days", "signflip": "random up/down signs",
           "mirror": "mirrored (up <-> down)", "reverse": "time reversed", "block20": "20-day blocks reordered",
           "rescale": "real, SPY-like volatility", "detrend": "real, SPY-like drift"}
    sub = natural[(natural.h == 5) & (natural.measure == names["sp20"])].set_index("background").loc[BGS]
    order = sub.sort_values("value").index
    for i, bg in enumerate(order):
        r_ = sub.loc[bg]
        col = "#d1495b" if bg == "real" else "#4c78a8"
        ax[0].errorbar(r_.value, i, xerr=[[r_.value - r_.lo], [r_.hi - r_.value]], fmt="o", color=col, ms=9 if bg == "real" else 7,
                       capsize=4, lw=2.5 if bg == "real" else 1.6)
    ax[0].set_yticks(range(len(order)))
    ax[0].set_yticklabels([lab[b] for b in order])
    ax[0].axvline(0, color="grey", lw=1)
    ax[0].set_xlabel("Spearman of 5-day chance of up with last 20-day return\n(more negative = stronger 'after a rise, expects a fall')")
    ax[0].set_title("Natural charts: how strong is the reversal lean?")
    ax[0].grid(axis="x", alpha=.3)
    cols = {"real": "#d1495b", "shuffle": "#4c78a8", "iid": "#59a14f"}
    sty = {0.5: (":", 1.6), 1: ("-", 3.2), 2: ("--", 1.6)}
    for bg in B_BGS:
        for v in VS:
            ys = [P[(bg, c_, v, 5)].mean() for c_ in CS]
            ax[1].plot(CS, ys, ls=sty[v][0], lw=sty[v][1], color=cols[bg], marker="o", ms=4 if v != 1 else 6,
                       label=f"{lab[bg]}, wiggle x{v}")
    ax[1].set_xlabel("imposed 20-day move (in 20-day standard deviations)")
    ax[1].set_ylabel("average chance of up in 5 days (%)")
    ax[1].set_title("Controlled edit: move size and recent wiggle size")
    ax[1].grid(alpha=.3)
    ax[1].legend(fontsize=9, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.17))
    fig.tight_layout()
    fig.savefig(tl.RES_DIR.parent / "figures" / "timesfm_behaviour_e7.png", dpi=130)


if __name__ == "__main__":
    {"run": cmd_run, "analyze": cmd_analyze}[sys.argv[1]](*sys.argv[2:])
