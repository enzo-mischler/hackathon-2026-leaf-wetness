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


def context2(d, h):
    """Simulated sensor of the day, state of the other instruments, hours on each side of the day."""
    g = h.groupby(K, sort=False)
    x = g.agg(sd_film=("sim_film", "sum"), sd_film_max=("sim_film", "max"), sd_ion=("sim_ion", "mean"),
              sd_ion_min=("sim_ion", "min"), sd_current=("sim_current", "sum"), sd_current_max=("sim_current", "max")).reset_index()
    for c in ("sim_current", "sim_film"):
        for t in (.02, .1, .3):
            x[f"sd_{c}_{t}"] = h[c].gt(t).groupby([h.station_id, h.date], sort=False).sum().values
    e = d[K].merge(x, on=K, how="left")
    out = []
    side = [f"{a}_h{j:02d}" for a in "pq" for j in (1, 2, 3, 4, 21, 22, 23, 24)]
    for sid, i in d.groupby("station_id", sort=False).groups.items():
        s = pd.concat([d.loc[i, side + ["p_sum", "q_sum", "u9", "u8", "vx", "rg", "dtr", "hdpd_night_mean", "hrr_hours", "tm"]], e.loc[i, ["sd_current", "sd_ion"]]], axis=1)
        s.index = d.loc[i, "date"]
        cal = pd.date_range(s.index.min(), s.index.max(), freq="D")
        s, f = s.reindex(cal), {}
        for a in "pq":
            for j in (21, 22, 23, 24):
                f[f"c2_{a}_prev{j}"] = s[f"{a}_h{j:02d}"].shift(1)
            for j in (1, 2, 3, 4):
                f[f"c2_{a}_next{j}"] = s[f"{a}_h{j:02d}"].shift(-1)
        for c in ("p_sum", "q_sum", "sd_current"):
            f[f"c2_{c}_m7"] = s[c].rolling(7, center=True, min_periods=3).mean()
            f[f"c2_{c}_m365"] = s[c].rolling(365, center=True, min_periods=60).mean()
            f[f"c2_{c}_lag2"], f[f"c2_{c}_lead2"] = s[c].shift(2), s[c].shift(-2)
        for c in ("u9", "u8", "vx", "rg", "dtr", "hdpd_night_mean", "hrr_hours", "tm", "sd_ion"):
            f[f"st_{c}"] = s[c].rolling(365, center=True, min_periods=60).mean()
        out.append(pd.DataFrame(f).loc[d.loc[i, "date"].values].assign(_i=i).set_index("_i"))
    return pd.concat([e.drop(columns=K), pd.concat(out).sort_index()], axis=1)


def frames2():
    if not os.path.exists(B.path(4, "ctx2.pkl")):
        sys.argv.append("sim")
        for i, dtr, htr, dte, hte in B.tables():
            d, e = pickle.load(open(B.path(i, "ctx.pkl"), "rb"))
            pickle.dump([context2(d, htr), context2(e, hte)], open(B.path(i, "ctx2.pkl"), "wb")); print("tables 2", i, flush=True)
        sys.argv.pop()
    for i, d, e, ref in frames():
        a, b = pickle.load(open(B.path(i, "ctx2.pkl"), "rb"))
        yield i, pd.concat([d, a], axis=1), pd.concat([e, b], axis=1), ref


def frames_plain():
    """Same tables without any simulated sensor, and without the second set of hourly predictions."""
    if not os.path.exists(B.path(4, "ctxp.pkl")):
        for i, dtr, htr, dte, hte in B.tables():
            z = {k: np.load(B.path(i, f"{k}_s0.npz")) for k in "pq"}
            r = [context(B.stack(d, h, *(z[k][a] if a == "oof" else z[k][a][0] for k in "pq")))
                 for d, h, a in ((dtr, htr, "oof"), (dte, hte, "test"))]
            pickle.dump(r, open(B.path(i, "ctxp.pkl"), "wb"))
    for i in range(5):
        yield (i, *pickle.load(open(B.path(i, "ctxp.pkl"), "rb")), pickle.load(open(B.path(i, "ref.pkl"), "rb")))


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
VARIANTS.update({"plain": ((), .25, 2019), "plain_next": (("cx_",), .25, 2019), "plain_hum": (("hx_",), .25, 2019),
                 "plain_both": (("cx_", "hx_"), .25, 2019)})
ALL = ("cx_", "hx_", "alt_")
VARIANTS.update({"all_sim": (ALL + ("sd_",), .25, 2019), "all_side": (ALL + ("c2_",), .25, 2019),
                 "all_state": (ALL + ("st_",), .25, 2019), "all2": (ALL + ("sd_", "c2_", "st_"), .25, 2019),
                 "all_r2021": (ALL, .25, 2021),
                 "all_w100": (ALL, 1., 2019),                          # v6 without the recent-year weighting
                 "all_slow": (ALL, .25, 2019, dict(learning_rate=.025, n_estimators=1600)),
                 "all_small": (ALL, .25, 2019, dict(num_leaves=31, n_estimators=1200)),
                 "all_col": (ALL, .25, 2019, dict(colsample_bytree=.15, n_estimators=1000))})

if __name__ == "__main__":
    HIDE = [int(x) for x in os.environ.get("HIDE", "").split(",") if x]      # years hidden from the daily models
    out = {n: [] for n in sys.argv[1:]}
    for i, d, e, ref in (frames_plain if all(n.startswith("plain") for n in out) else frames2 if any(len(VARIANTS[n][0]) > 1 for n in out) else frames)():
        yr = d.date.dt.year.values
        for n in out:
            t = time.time()
            extra, old, since, *more = VARIANTS[n]
            cols = [c for c in d if c in ref["cols"] or (extra and c.startswith(extra))]
            m = M.Model(n_jobs=B.N_JOBS, daily_params=more[0] if more else None); m.daily_cols_ = cols
            w = np.where(yr >= since, 1., old)
            m._fit_trees(d, d.dh.values, w, ref["keep"] & (w > 0) & ~np.isin(yr, HIDE), np.zeros(len(d), int))
            X = e[cols]
            main = np.mean([np.clip(b.predict(X), 0, 24) for b in m.daily_models_], 0)
            p = np.zeros((len(X), 25)); p[:, m.distribution_model_.classes_.astype(int)] = m.distribution_model_.predict_proba(X)
            o = e[K].assign(truth=e.dh.values, main=main, distribution=M._median_duration(np.arange(25), p), direct_gru=ref["g"])
            V = o[["main", "distribution", "direct_gru"]].values; W = np.array([.5, .3, .2]) * np.isfinite(V)
            o["dh"] = np.clip((np.nan_to_num(V) * W).sum(1) / W.sum(1), 0, 24)
            out[n].append(o); print(f"fold {i} {n}: {(o.dh - o.truth).abs().mean():.4f} ({time.time() - t:.0f} s)", flush=True)
        del d, e; gc.collect()
    for n in out:
        pd.concat(out[n]).dropna(subset=["truth"]).to_parquet(os.path.join(B.OUT, f"oof_ctx_{n}{'_hide' if HIDE else ''}.parquet"))
