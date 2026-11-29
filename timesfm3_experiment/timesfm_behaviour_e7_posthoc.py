"""E7 post-hoc check (NOT in the locked plan timesfm_behaviour_e7_plan.md; added after seeing the E7 results).
Question: does the reversal lean follow how much the chart itself swings back and forth at the 20-day scale?
Uses only the cached E7 part-A forecasts (no new forecasts). Back-and-forth = variance ratio VR(20) of the
untouched days 16-235 (11 non-overlapping 20-day sums; 1 = random walk, below 1 = moves tend to be given back).
  python timesfm_behaviour_e7_posthoc.py   -> results/timesfm_behaviour_e7_posthoc_vr.csv"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import timesfm_lib as tl
import timesfm_behaviour_sim as S
from tf_paths import RES_DIR

BGS = ["real", "mirror", "reverse", "block20", "detrend", "shuffle", "iid", "signflip"]
BINS = [0, 0.45, 0.65, 0.85, 1.1, np.inf]
NB = 1000


def vr20(r):
    x = r[:, 15:235]
    s = x.reshape(len(x), -1, 20).sum(2)
    return s.var(1, ddof=1) / (20 * x.var(1, ddof=1))


def main():
    ends = np.load(S.CACHE / "e7_ends.npy")
    yrs = pd.DatetimeIndex(tl.panel()["dates"][ends]).year.to_numpy()
    uy = np.unique(yrs)
    rng = np.random.default_rng([S.SEED_BEH, 7, 6])
    boots = [np.concatenate([np.flatnonzero(yrs == y) for y in rng.choice(uy, len(uy))]) for _ in range(NB)]
    rows = []
    for bg in BGS:
        lv = np.load(S.CACHE / f"e7_A_{bg}_levels.npy")
        pu = S.p_up_levels(np.load(S.CACHE / f"e7_A_{bg}.npz")["q"], lv[:, -1], 5)
        x20 = lv[:, -1] - lv[:, -21]
        v = vr20(np.diff(lv, axis=1))

        def split(i):
            lo = v[i] < np.median(v[i])
            return spearmanr(pu[i][lo], x20[i][lo])[0] - spearmanr(pu[i][~lo], x20[i][~lo])[0]
        bs = np.array([split(i) for i in boots])
        rows.append(dict(background=bg, kind="all", vr_bin="all", n=len(pu), value=spearmanr(pu, x20)[0],
                         lo=np.nan, hi=np.nan, vr20_median=np.median(v)))
        rows.append(dict(background=bg, kind="lean(low-VR half) - lean(high-VR half)", vr_bin="all", n=len(pu),
                         value=split(np.arange(len(pu))), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5),
                         vr20_median=np.median(v)))
        b = np.digitize(v, BINS) - 1
        for k in range(len(BINS) - 1):
            m = b == k
            if m.sum() < 60:
                continue
            bk = [spearmanr(pu[i][b[i] == k], x20[i][b[i] == k])[0] for i in boots if (b[i] == k).sum() >= 30]
            rows.append(dict(background=bg, kind="lean within VR bin", vr_bin=f"{BINS[k]}-{BINS[k + 1]}", n=int(m.sum()),
                             value=spearmanr(pu[m], x20[m])[0], lo=np.percentile(bk, 2.5), hi=np.percentile(bk, 97.5),
                             vr20_median=np.median(v[m])))
    df = pd.DataFrame(rows)
    df.to_csv(RES_DIR / "timesfm_behaviour_e7_posthoc_vr.csv", index=False, float_format="%.4f")
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
