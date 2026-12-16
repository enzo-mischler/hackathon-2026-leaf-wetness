"""Ideas acting on the daily models only, on top of the simulated sensor (trees and network).

The hourly predictions, the cleaning and the direct network are read from the cache of bench.py.
    BENCH=folder python experiments/daily_context.py NAME [NAME ...]        names: see VARIANTS
"""
import gc, os, pickle, sys, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import bench as B
import model as M

K = B.K
NEXT_DAYS = ["p_sum", "q_sum", "p_n50", "q_night"]


def context(d):
    """State of the station around the day: neighbouring days, month, humidity sensor of the year."""
    o = d[K].copy()
    o["_i"] = np.arange(len(o))
    out = []
    for _, g in d.groupby("station_id", sort=False):
        s = g.set_index("date")
        cal = pd.date_range(s.index.min(), s.index.max(), freq="D")
        s = s[NEXT_DAYS + ["hu_ge90", "um", "ux", "un", "rr", "hdpd_min"]].reindex(cal)
        f = {}
        for c in NEXT_DAYS:
            f[f"cx_{c}_lag1"], f[f"cx_{c}_lead1"] = s[c].shift(1), s[c].shift(-1)
        for c in ["p_sum", "q_sum", "hu_ge90", "um"]:
            m = s[c].rolling(31, center=True, min_periods=10).mean()
            f[f"cx_{c}_m31"], f[f"cx_{c}_d31"] = m, s[c] - m
        y = s.rolling(365, center=True, min_periods=60)
        f["hx_ux95"], f["hx_ux50"], f["hx_un05"] = y.ux.quantile(.95), y.ux.quantile(.5), y.un.quantile(.05)
        f["hx_um50"], f["hx_dpd05"] = y.um.quantile(.5), y.hdpd_min.quantile(.05)
        f["hx_um_rel"], f["hx_ux_rel"] = s.um - f["hx_ux95"], s.ux - f["hx_ux95"]
        rain = s.ux.where(s.rr > 5)                       # humidity reached on rainy days: calibration of the sensor
        f["hx_rain"] = rain.rolling(365, center=True, min_periods=8).median()
        out.append(pd.DataFrame(f).loc[s.index.isin(g.date)].assign(station_id=g.station_id.iloc[0]).rename_axis("date").reset_index())
    return d.merge(pd.concat(out), on=K, how="left")


def frames():
    """Daily tables of each fold, saved once (the hourly tables need a lot of memory)."""
    if not os.path.exists(B.path(4, "ctx.pkl")):
        sys.argv.append("sim")
        for i, dtr, htr, dte, hte in B.tables():
            z = {k: np.load(B.path(i, f"{k}_s0.npz")) for k in ("psim", "psimc", "qsim", "q")}
            r = []
            for d, h, part in ((dtr, htr, "oof"), (dte, hte, "test")):
                get = lambda k: z[k][part] if part == "oof" else z[k][part][0]
                e = context(B.stack(d, h, get("psim"), get("qsim")))
                x = B.stack(d[K], h, get("psimc"), get("q")).drop(columns=K).add_prefix("alt_")
                r.append(pd.concat([e, x], axis=1))
            pickle.dump(r, open(B.path(i, "ctx.pkl"), "wb"))
            print("tables", i, flush=True)
        sys.argv.pop()
    for i in range(5):
        yield (i, *pickle.load(open(B.path(i, "ctx.pkl"), "rb")), pickle.load(open(B.path(i, "ref.pkl"), "rb")))


# name: (prefixes of the extra variables, old_weight, recent_from)
VARIANTS = {"base": ((), .25, 2019), "next": (("cx_",), .25, 2019), "hum": (("hx_",), .25, 2019),
            "stack": (("alt_",), .25, 2019), "all": (("cx_", "hx_", "alt_"), .25, 2019),
            "w0": ((), 0., 2019), "w10": ((), .1, 2019), "r2021": ((), .25, 2021), "r2021_w10": ((), .1, 2021)}

if __name__ == "__main__":
    out = {n: [] for n in sys.argv[1:]}
    for i, d, e, ref in frames():
        yr = d.date.dt.year.values
        for n in out:
            t = time.time()
            extra, old, since = VARIANTS[n]
            cols = [c for c in d if c in ref["cols"] or (extra and c.startswith(extra))]
            m = M.Model(n_jobs=B.N_JOBS); m.daily_cols_ = cols
            w = np.where(yr >= since, 1., old)
            m._fit_trees(d, d.dh.values, w, ref["keep"] & (w > 0), np.zeros(len(d), int))
            X = e[cols]
            main = np.mean([np.clip(b.predict(X), 0, 24) for b in m.daily_models_], 0)
            p = np.zeros((len(X), 25)); p[:, m.distribution_model_.classes_.astype(int)] = m.distribution_model_.predict_proba(X)
            o = e[K].assign(truth=e.dh.values, main=main, distribution=M._median_duration(np.arange(25), p), direct_gru=ref["g"])
            V = o[["main", "distribution", "direct_gru"]].values; W = np.array([.5, .3, .2]) * np.isfinite(V)
            o["dh"] = np.clip((np.nan_to_num(V) * W).sum(1) / W.sum(1), 0, 24)
            out[n].append(o); print(f"fold {i} {n}: {(o.dh - o.truth).abs().mean():.4f} ({time.time() - t:.0f} s)", flush=True)
        del d, e; gc.collect()
    for n in out:
        pd.concat(out[n]).dropna(subset=["truth"]).to_parquet(os.path.join(B.OUT, f"oof_ctx_{n}.parquet"))
