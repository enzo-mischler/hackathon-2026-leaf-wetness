"""Effect of each idea against v4 (mean of the MAE of the 35 mainland stations, paired standard error).

    python experiments/analyse.py DIR          every oof_*.parquet of DIR, then the post-processing (A1 to A4)
"""
import glob, os, sys
import numpy as np, pandas as pd
import lightgbm as lgb
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from model import _weighted_median, BLEND  # noqa: E402

D = sys.argv[1]
ref = pd.read_parquet(f"{D}/oof_v4.parquet")
main = ~ref.station_id.str.startswith("97")
yr = pd.to_datetime(ref.date).dt.year
PARTS = ["main", "distribution", "direct_gru"]


def score(dh, f=ref):
    e = (pd.Series(np.asarray(dh)) - f.truth.values).abs()
    return [e[(m & main).values].groupby(f.station_id[(m & main)].values).mean() for m in (yr >= 2021, yr > 0)]


R = score(ref.dh)


def line(name, dh):
    s = score(dh); t = []
    for a, b in zip(s, R):
        x = a - b; t += [a.mean(), x.mean(), x.std(ddof=1) / len(x) ** .5, (x < 0).sum()]
    ok = t[1] <= -t[2] and t[2] > 0 and t[5] <= 0.005
    print(f"{name:26s} {t[0]:.4f} {t[1]:+.4f} ± {t[2]:.4f} ({t[3]:2d}/35) | {t[4]:.4f} {t[5]:+.4f} ± {t[6]:.4f} | {'KEEP' if ok else 'reject'}", flush=True)
    return t


print(f"v4 {R[0].mean():.4f} | {R[1].mean():.4f}   {len(ref)} station-days")
for p in sorted(glob.glob(f"{D}/oof_*.parquet")):
    o = pd.read_parquet(p); n = os.path.basename(p)[4:-8]
    if n != "v4":
        assert (o.station_id.values == ref.station_id.values).all() and (o.date.values == ref.date.values).all()
        line(n, o.dh); print(f"{'':26s} {o.groupby('fold').sec.first().sum():.0f} s")

print("--- post-processing")
v = ref.dh.values
for s in (.4, .5, .6):
    line(f"A1 P(0)>{s}", np.where(ref.c0 > s, 0, v))
    line(f"A1 P(24)>{s}", np.where(ref.c24 > s, 24, v))
    line(f"A1 both {s}", np.where(ref.c0 > s, 0, np.where(ref.c24 > s, 24, v)))
V = ref[PARTS].values; W = np.array([BLEND[k] for k in PARTS]) * np.isfinite(V)
med = _weighted_median(np.nan_to_num(V), W)
line("A2 median", med)
snap = lambda x: np.where(x < .3, 0, np.where(x > 23, 24, x))
line("A4 snap .3/23", snap(v))
line("A4 + A1 both .5", np.where(ref.c0 > .5, 0, np.where(ref.c24 > .5, 24, snap(v))))

# A3: blend learned on the out-of-fold predictions of the other folds (no station in common)
doy = pd.to_datetime(ref.date).dt.dayofyear
Z = pd.DataFrame({**{k: ref[k].fillna(ref.main) for k in PARTS}, "p_sum": ref.p_sum, "q_sum": ref.q_sum, "c0": ref.c0,
                  "s": np.sin(2 * np.pi * doy / 365.25), "c": np.cos(2 * np.pi * doy / 365.25)}).ffill()
y = ref.truth.values; w = np.where(yr >= 2019, 1.0, .25)
for name in ("quantile", "lgb"):
    out = np.zeros(len(ref))
    for f in range(5):
        tr, te = (ref.fold != f).values, (ref.fold == f).values
        if name == "quantile":          # median regression, by iteratively reweighted least squares
            A = np.c_[np.ones(len(Z)), Z.values]; b = np.zeros(A.shape[1]); b[1:4] = .5, .3, .2
            for _ in range(60):
                g = w[tr] / np.maximum(np.abs(y[tr] - A[tr] @ b), .05)
                b = np.linalg.solve((A[tr] * g[:, None]).T @ A[tr] + 1e-6 * np.eye(len(b)), (A[tr] * g[:, None]).T @ y[tr])
            out[te] = A[te] @ b
        else:
            m = lgb.LGBMRegressor(objective="l1", n_estimators=150, learning_rate=.05, num_leaves=8, min_child_samples=1000,
                                  subsample=.8, subsample_freq=1, verbose=-1, n_jobs=8, random_state=0)
            out[te] = m.fit(Z[tr], y[tr], sample_weight=w[tr]).predict(Z[te])
    line(f"A3 {name}", np.clip(out, 0, 24)); line(f"A3 {name} + A4", snap(np.clip(out, 0, 24)))
