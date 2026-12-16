"""Bench of the ideas of experiments/RESULTS.md (cross-validation by station, same folds as scripts/cv.py).

Step "cache": trains v4 once per fold and saves every intermediate output (hourly predictions of each
model, weights, days kept by the cleaning, daily models, class probabilities, direct network).
Step "run": trains only what an idea changes, everything else being read from the cache, so that the
difference with v4 is not blurred by the randomness of the networks. The cleaning and the direct
network are those of v4: an idea that is kept must be confirmed by scripts/cv.py.

    python experiments/bench.py cache
    python experiments/bench.py run NAME [NAME ...]      names: see VARIANTS
"""
import json, os, pickle, shutil, sys, time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import features as F  # noqa: E402
import model as M  # noqa: E402
import neural  # noqa: E402

TRAIN = os.environ.get("TRAIN", "data/train")
OUT = os.environ.get("BENCH", "data/cache/bench")
N_JOBS = int(os.environ.get("N_JOBS", 16))
K = ["station_id", "date"]
os.makedirs(OUT, exist_ok=True)


def tables():
    st = F.read_stations(TRAIN)
    ht = F.hourly_table(F.read_hourly(TRAIN), st)
    d = F.daily_table(F.read_daily(TRAIN), st, F.daily_from_hourly(ht))
    fold = M._station_folds(d.station_id.values, 5, 1)
    hfold = ht.station_id.map(pd.Series(fold, index=d.station_id.values).groupby(level=0).first()).values
    if any("sens" in n for n in sys.argv[2:]):
        ht = F.sensor_features(ht, st)
    if any("sim" in n for n in sys.argv[2:]):
        ht = F.simulated_sensor(ht, st)
    for i in range(5):
        yield (i, d[(fold != i) & d.dh.notna()].reset_index(drop=True), ht[hfold != i].reset_index(drop=True),
               d[fold == i].reset_index(drop=True), ht[hfold == i].reset_index(drop=True))


def path(i, name):
    return os.path.join(OUT, f"f{i}_{name}")


def hourly_outputs(i, kind, dtr, htr, hte, seed=0, lam=0.0, sim=False, clean=""):
    """Predictions of one hourly model: out-of-fold on the training stations, and of each model
    (complete one first, then the five fold models) on the held-out stations."""
    kind_ = kind + ("sens" if kind == "p" and "sea" in htr else "") + ("sim" if kind == "p" and "sim_ion" in htr else "") \
        + ("cal" if kind == "p" and "cal_ion" in htr else "")
    if kind == "q":
        kind_ += "sim" if sim else ""
        if not sim:
            htr, hte = (h.drop(columns=neural.SIMULATED, errors="ignore") for h in (htr, hte))
    kind_ += clean
    name = path(i, f"{kind_}_s{seed}" + (f"_l{lam}" if lam else "") + ".npz")
    if os.path.exists(name):
        z = np.load(name); return z["oof"], z["test"]
    t = time.time()
    if clean:      # days discarded by the label cleaning of v4 (learned on the training stations only)
        ref = pickle.load(open(path(i, "ref.pkl"), "rb"))
        bad = dtr.loc[~ref["keep"], K].assign(bad=1.0)
        bad = htr[K].merge(bad, on=K, how="left").bad.notna().values
        htr = htr.assign(h=np.where(bad, np.nan, htr.h.values))
        print(f"  fold {i} {kind}: {bad.mean():.3f} of the hours discarded", flush=True)
    hw = np.where(htr.date.dt.year.values >= 2019, 1.0, 0.25) if "w" in clean else None
    folds = M._station_folds(dtr.station_id.values, 5, 0)
    per = pd.Series(folds, index=dtr.station_id.values).groupby(level=0).first()
    if kind == "p":
        cols, f, y = F.hourly_feature_names(htr), htr.station_id.map(per).values, htr.h.values
        ok = np.isfinite(y) & np.isfinite(f)
        oof, test = np.full(len(htr), np.nan, np.float32), []
        fit = lambda m: M.lgb.LGBMRegressor(**M.HOURLY_PARAMS, random_state=seed, n_jobs=N_JOBS).fit(
            htr.loc[m, cols], y[m], sample_weight=None if hw is None else hw[m])
        for j in [None, 0, 1, 2, 3, 4]:
            te = f == j if j is not None else np.zeros(len(f), bool)
            m = fit(ok & ~te)
            if j is not None:
                oof[te] = m.predict(htr.loc[te, cols])
            test.append(m.predict(hte[cols]))
        test = np.stack(test).astype(np.float32)
    else:
        w = path(i, "work"); shutil.rmtree(w, ignore_errors=True); os.makedirs(w)
        X, Y, keys = neural.build_windows(htr)
        for n, a in (("X", X), ("Y", Y), ("fold", keys.station_id.map(per).fillna(-1).values.astype(int)),
                     ("seed", np.array(seed)), ("conf", np.array([1, lam]))):
            np.save(os.path.join(w, n + ".npy"), a)
        neural.run_worker("train", w)
        oof = np.load(os.path.join(w, "oof.npy"))
        np.save(os.path.join(w, "X.npy"), neural.build_windows(hte)[0])
        neural.run_worker("predict", w)
        test = np.load(os.path.join(w, "pred.npy"))
        shutil.rmtree(w)
    np.savez(name, oof=oof, test=test)
    print(f"  fold {i} {os.path.basename(name)} {time.time() - t:.0f} s", flush=True)
    return oof, test


def direct_sim(i, dtr, htr, dte, hte, ref):
    """Direct network that also reads the simulated sensor (same days and weights as v4)."""
    name = path(i, "gsim.npy")
    if not os.path.exists(name):
        m = M.Model(simulated_networks=True)
        m._fit_direct(htr, dtr, dtr.dh.values, ref["w"], ref["keep"])
        xn, _, keys = M.direct.build_windows(hte)
        np.save(os.path.join(m.direct_dir_, "X.npy"), xn); M.direct.run_worker("predict", m.direct_dir_)
        keys["g"] = np.load(os.path.join(m.direct_dir_, "pred.npy")); shutil.rmtree(m.direct_dir_)
        np.save(name, dte[K].merge(keys, on=K, how="left").g.values)
    return np.load(name)


def stack(d, ht, p, q):
    d = d.merge(M._hourly_outputs(ht, p), on=K, how="left")
    keys = ht.groupby(K, sort=True).size().index.to_frame(index=False)      # same order as build_windows
    return d.merge(neural.daily_outputs(keys, q), on=K, how="left")


def cache():
    for i, dtr, htr, dte, hte in tables():
        if os.path.exists(path(i, "ref.pkl")):
            continue
        t = time.time()
        p, pt = hourly_outputs(i, "p", dtr, htr, hte)
        q, qt = hourly_outputs(i, "q", dtr, htr, hte)
        assert (neural.build_windows(hte)[2][K].values == hte.groupby(K, sort=True).size().index.to_frame().values).all()
        m = M.Model(n_jobs=N_JOBS)
        d, e = stack(dtr, htr, p, q), stack(dte, hte, pt[0], qt[0])
        folds = M._station_folds(d.station_id.values, 5, 0)
        y, w, keep = m._fit_cleaning(d, folds)
        t1 = time.time(); m._fit_trees(d, y, w, keep, folds); t_trees = time.time() - t1
        m._fit_direct(htr, d, y, w, keep)
        xn, _, keys = M.direct.build_windows(hte)
        np.save(os.path.join(m.direct_dir_, "X.npy"), xn); M.direct.run_worker("predict", m.direct_dir_)
        keys["g"] = np.load(os.path.join(m.direct_dir_, "pred.npy")); shutil.rmtree(m.direct_dir_)
        g = e[K].merge(keys, on=K, how="left").g.values
        pickle.dump(dict(w=w, keep=keep, g=g, cols=m.daily_cols_, main=m.daily_models_, dist=m.distribution_model_,
                         t_trees=t_trees), open(path(i, "ref.pkl"), "wb"))
        print(f"fold {i} cached in {time.time() - t:.0f} s (daily trees {t_trees:.0f} s)", flush=True)


# name: (model parameters, what changes). "main": only the main daily trees are trained again;
# "trees": both daily tree models; "predict": nothing is trained again (average of the fold models)
VARIANTS = {
    "v4": ({}, "predict"),
    "B1_hourly": ({}, "predict", "p"), "B1_neural": ({}, "predict", "q"), "B1_both": ({}, "predict", "pq"),
    "B1_daily": ({"fold_average": ("daily",)}, "main"),
    "B2": ({"use_location": False}, "trees"),
    "B3": ({"station_weights": "climate"}, "trees"),
    "B4_mcs200": ({"daily_params": {"min_child_samples": 200}}, "main"),
    "B4_mcs400": ({"daily_params": {"min_child_samples": 400}}, "main"),
    "B4_extra": ({"daily_params": {"extra_trees": True}}, "main"),
    "B4_path1": ({"daily_params": {"path_smooth": 1}}, "main"),
    "B4_path10": ({"daily_params": {"path_smooth": 10}}, "main"),
    "B5_huber": ({"daily_params": {"objective": "huber", "alpha": 1.0}}, "main"),
    "B5_mono": ({"daily_params": {"objective": "huber", "alpha": 1.0}, "monotone": True}, "main"),
    "B6_sea": ({"sea_distance": True}, "trees"),
    "B6_sea_only": ({"sea_distance": True, "use_location": False}, "trees"),
    "B7_sens": ({}, "trees"),                              # sensor_features in the hourly trees
    "B7_sens_sea": ({"sea_distance": True}, "trees"),
    "B8_sim": ({}, "trees"),                               # simulated_sensor in the hourly trees
    "B8_sim_q": ({}, "trees", "", dict(sim="q")),          # and in the hourly network
    "B8_sim_qg": ({}, "trees", "", dict(sim="qg")),        # and in both networks
    "B8_sim2": ({}, "trees"),                              # two simulated sensors in the hourly trees
    "B8_sim2_q": ({}, "trees", "", dict(sim="q")),
    "B8_sim2_qg": ({}, "trees", "", dict(sim="qg")),
    "B9_sim_c": ({}, "trees", "", dict(cp="c")),           # simulated sensor + label cleaning in the hourly trees
    "B9_sim_cw": ({}, "trees", "", dict(cp="cw")),         # + recent years
    "B9_sim_cq": ({}, "trees", "", dict(cp="c", cq="c")),  # + cleaning in the hourly network
    "C2": ({"poisson_features": True}, "trees"),
    "C1_neural3": ({}, "trees", "", dict(qs=[(0, 0), (1, 0), (2, 0)])),
    "C1_lgb2": ({}, "trees", "", dict(ps=[0, 1])),
    "C1": ({}, "trees", "", dict(ps=[0, 1], qs=[(0, 0), (1, 0), (2, 0)])),
    "C3_0.02": ({}, "trees", "", dict(qs=[(0, 0.02)])),
    "C3_0.05": ({}, "trees", "", dict(qs=[(0, 0.05)])),
}


def run(names):
    out = {n: [] for n in names}
    for i, dtr, htr, dte, hte in tables():
        ref = pickle.load(open(path(i, "ref.pkl"), "rb"))
        if any("sim2" in n for n in names):      # second simulated sensor, calibrated without the held-out stations
            st = F.read_stations(TRAIN)
            c = F.calibrate_sensor(htr, st)
            print(f"fold {i} setting", {k: round(float(v), 4) for k, v in c.items()}, flush=True)
            htr, hte = F.calibrated_sensor(htr, st, c), F.calibrated_sensor(hte, st, c)
        for n in names:
            params, what, avg, src = VARIANTS[n] + ("", {})[len(VARIANTS[n]) - 2:]
            t = time.time()
            P = [hourly_outputs(i, "p", dtr, htr, hte, s, clean=src.get("cp", "")) for s in src.get("ps", [0])]
            Q = [hourly_outputs(i, "q", dtr, htr, hte, s, l, "q" in src.get("sim", ""), src.get("cq", "")) for s, l in src.get("qs", [(0, 0)])]
            test = lambda A, full: np.mean([a[1].mean(0) if full else a[1][0] for a in A], axis=0)
            d = stack(dtr, htr, np.mean([a[0] for a in P], axis=0), np.mean([a[0] for a in Q], axis=0))
            e = stack(dte, hte, test(P, "p" in avg), test(Q, "q" in avg))
            params = dict(params)
            w = ref["w"]
            if params.pop("station_weights", None):
                # same total weight for each climate type; stations outside the typology are unchanged
                c = d.station_id.map(json.load(open(os.path.join(HERE, "climate.json"))))
                tot = pd.Series(w * ref["keep"]).groupby(c.values).sum()
                w = w * c.map(tot.mean() / tot).fillna(1.0).values
            m = M.Model(n_jobs=N_JOBS, distribution_model=(what == "trees"), direct_gru=False, **params)
            d, e = m._add_options(d), m._add_options(e)
            m.daily_cols_ = m._daily_features(d)
            if what == "predict":
                m.daily_cols_, m.daily_models_, m.daily_fold_models_ = ref["cols"], ref["main"], []
            else:
                m._fit_trees(d, d.dh.values, w, ref["keep"], M._station_folds(d.station_id.values, 5, 0))
            dist = m.distribution_model_ if what == "trees" else ref["dist"]
            if what != "trees":
                assert m.daily_cols_ == ref["cols"]
            X = e[m.daily_cols_]
            S = [np.clip(b.predict(X), 0, 24) for b in m.daily_models_ + m.daily_fold_models_]
            proba = np.zeros((len(X), 25)); proba[:, dist.classes_.astype(int)] = dist.predict_proba(X)
            o = e[K].assign(fold=i, truth=e.dh.values, main=np.mean(S, 0), distribution=M._median_duration(np.arange(25), proba),
                            direct_gru=direct_sim(i, dtr, htr, dte, hte, ref) if "g" in src.get("sim", "") else ref["g"], p_sum=e.p_sum.values, q_sum=e.q_sum.values)
            for j in range(25):
                o[f"c{j}"] = proba[:, j].astype(np.float32)
            V = o[["main", "distribution", "direct_gru"]].values
            W = np.array([0.5, 0.3, 0.2]) * np.isfinite(V)
            o["dh"] = np.clip((np.nan_to_num(V) * W).sum(1) / W.sum(1), 0, 24)
            o["sec"] = time.time() - t
            out[n].append(o)
            print(f"fold {i} {n}: {(o.dh - o.truth).abs().mean():.4f} ({time.time() - t:.0f} s)", flush=True)
    for n in names:
        pd.concat(out[n], ignore_index=True).dropna(subset=["truth"]).to_parquet(os.path.join(OUT, f"oof_{n}.parquet"))


if __name__ == "__main__":
    cache() if sys.argv[1] == "cache" else run(sys.argv[2:])
