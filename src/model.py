"""Leaf wetness duration model (hackathon 2026).

Interface (see docs/code_kit_README.md)
---------------------------------------
    Model(**params)                        each contribution is a boolean constructor parameter
    fit(train_dir, external_dir=None)      all the preprocessing and the training; returns self
    predict(test_dir, external_dir=None)   DataFrame ['station_id', 'date', 'dh'], dh in hours (0 to 24)

Contributions (all True by default, each can be disabled for the ablation study)
-------------------------------------------------------------------------------
    hourly_features   daily aggregates of the hourly inputs (hours of high humidity, of low dew-point
                      depression, of rain, night-time statistics, 24-hour humidity profile, ...)
    hourly_stacking   a model of the hourly wetness fraction (target h of the hourly files), whose
                      out-of-fold predictions are given to the daily model as extra variables
    neural_hourly     a second model of the hourly wet fraction, a neural network (1D convolutions
                      and a bidirectional GRU) that reads 72 hours of inputs around each day; its
                      out-of-fold predictions are stacked in the same way (see neural.py)
    label_cleaning    training days on which the sensor is judged unreliable are discarded: periods
                      where the station's measurements stay far from what a model trained on the
                      other stations expects (dead sensor, sensor stuck wet)
    distribution_model  a second daily tree model, which predicts the probability of each duration
                      (25 classes of one hour) and returns the median of that distribution
    direct_gru        a neural network that reads 120 hours of inputs and predicts the duration of
                      the day directly (see direct.py)

The daily model is a gradient-boosted tree model trained on the absolute error, the competition
metric, averaged over daily_seeds random seeds. The final prediction is a weighted average of the
daily model and of the last two models (BLEND, weights rescaled when a model is disabled). With
distribution_model=False, direct_gru=False and daily_seeds=1, the model is version 3.
No external data are used. Nothing is learned from the test folder.
"""
import os
import tempfile

import numpy as np
import pandas as pd
import lightgbm as lgb

import direct
import features as F
import neural

NIGHT_HOURS = (1, 2, 3, 4, 5, 6, 7, 22, 23, 24)

DAILY_PARAMS = dict(objective="l1", learning_rate=0.05, n_estimators=800, num_leaves=63,
                    min_child_samples=100, colsample_bytree=0.3, subsample=0.8, subsample_freq=1,
                    reg_lambda=1.0, verbose=-1)
HOURLY_PARAMS = dict(objective="cross_entropy", learning_rate=0.1, n_estimators=300, num_leaves=127,
                     min_child_samples=200, colsample_bytree=0.7, subsample=0.5, subsample_freq=1,
                     verbose=-1)
DISTRIBUTION_PARAMS = dict(objective="multiclass", learning_rate=0.08, n_estimators=120, num_leaves=31,
                           min_child_samples=200, colsample_bytree=0.3, subsample=0.8, subsample_freq=1,
                           verbose=-1)
# weights of the final average, rounded from weights learned on other stations
BLEND = {"main": 0.5, "distribution": 0.3, "direct_gru": 0.2}
MAX_THREADS = 16      # LightGBM gets slower beyond, on machines with many cores
# variables of the daily table built from the hourly files (removed when hourly_features is False)
HOURLY_DERIVED_PREFIXES = ("hu", "hdpd", "hrr", "hwet", "hsince", "hdry", "hvx", "hcalm", "hrg", "ht_i5")


def _station_folds(station_ids, k, seed):
    """Fold number of each row, whole stations being kept together."""
    s = np.array(sorted(set(station_ids)))
    np.random.RandomState(seed).shuffle(s)
    fold_of = {sid: i % k for i, sid in enumerate(s)}
    return np.array([fold_of[x] for x in station_ids])


def _hourly_outputs(keys, p):
    """Daily variables built from the hourly wetness predictions p (one value per hourly row of keys)."""
    o = keys[["station_id", "date", "hour"]].copy()
    o["p"] = p
    o["pn"] = np.where(o.hour.isin(NIGHT_HOURS), o.p, 0.0)
    for th in (20, 50, 80):
        o[f"n{th}"] = (o.p > th / 100).astype(np.float32)
    g = o.groupby(["station_id", "date"], sort=False)
    out = g.agg(p_sum=("p", "sum"), p_max=("p", "max"), p_night=("pn", "sum"),
                p_n20=("n20", "sum"), p_n50=("n50", "sum"), p_n80=("n80", "sum"))
    wide = o.pivot_table(index=["station_id", "date"], columns="hour", values="p")
    wide.columns = [f"p_h{int(c):02d}" for c in wide.columns]
    return out.join(wide).reset_index()


def _median_duration(classes, proba):
    """Median of the predicted distribution. Class 0 is a dry day, class j a duration in (j - 1, j] hours."""
    full = np.zeros((len(proba), 25))
    full[:, np.asarray(classes, int)] = proba
    cum = full.cumsum(1)
    j = (cum >= 0.5 - 1e-12).argmax(1)
    row = np.arange(len(full))
    below = np.where(j > 0, cum[row, j - 1], 0.0)
    inside = np.clip((0.5 - below) / np.maximum(full[row, j], 1e-9), 0, 1)
    return np.where(j == 0, 0.0, j - 1 + inside)


class Model:
    def __init__(self, hourly_features=True, hourly_stacking=True, neural_hourly=True, label_cleaning=True,
                 physical_features=True, recent_weighting=True,
                 distribution_model=True, direct_gru=True, daily_seeds=2, direct_seeds=2, old_weight=0.25, recent_from=2019,
                 n_folds=5, cleaning_window=31, cleaning_threshold=3.0, seed=0, n_jobs=-1):
        self.hourly_features = hourly_features      # daily aggregates of the hourly files
        self.hourly_stacking = hourly_stacking      # contribution 1
        self.neural_hourly = neural_hourly          # contribution 2
        self.label_cleaning = label_cleaning        # sensor drift periods discarded
        self.physical_features = physical_features  # physics-based hourly variables (features.PHYSICAL)
        self.recent_weighting = recent_weighting    # training days before recent_from weigh old_weight
        self.distribution_model = distribution_model  # contribution 3: median of a predicted distribution
        self.direct_gru = direct_gru                # contribution 3: network of the daily duration
        self.daily_seeds = daily_seeds
        self.direct_seeds = direct_seeds
        self.old_weight = old_weight
        self.recent_from = recent_from
        self.n_folds = n_folds
        self.cleaning_window = cleaning_window      # days
        self.cleaning_threshold = cleaning_threshold  # hours
        self.seed = seed
        self.n_jobs = min(MAX_THREADS, os.cpu_count() or 1) if n_jobs == -1 else n_jobs

    # ------------------------------------------------------------------ tables

    def _tables(self, folder):
        need_hourly = self.hourly_features or self.hourly_stacking or self.neural_hourly or self.direct_gru
        st = F.read_stations(folder)
        ht = F.hourly_table(F.read_hourly(folder), st if self.physical_features else None) if need_hourly else None
        agg = F.daily_from_hourly(ht) if need_hourly else None
        return F.daily_table(F.read_daily(folder), st, agg), ht

    def _daily_features(self, table):
        cols = F.daily_feature_names(table)
        if not self.hourly_features:
            cols = [c for c in cols if not c.startswith(HOURLY_DERIVED_PREFIXES)]
        return cols

    def _lgb(self, params, seed=0):
        return lgb.LGBMRegressor(**params, random_state=self.seed + seed, n_jobs=self.n_jobs)

    # ------------------------------------------------------------------ fit

    def fit(self, train_dir, external_dir=None):
        return self.fit_tables(*self._tables(train_dir))

    def fit_tables(self, d, ht):
        """Training from the tables built by features.py (used directly by scripts/cv.py)."""
        d = d[d.dh.notna()].reset_index(drop=True)
        k = min(self.n_folds, d.station_id.nunique())   # never an empty fold, even on a tiny dataset
        folds = _station_folds(d.station_id.values, k, self.seed)

        if self.hourly_stacking:
            # out-of-fold hourly predictions: the daily model must see, for its training stations,
            # hourly predictions of the same quality as the ones it will get for unseen stations
            self.hourly_cols_ = F.hourly_feature_names(ht)
            hfold = pd.Series(folds, index=d.station_id.values).groupby(level=0).first()
            hfold = ht.station_id.map(hfold).values          # NaN for stations without any label
            y = ht.h.values
            ok = np.isfinite(y) & np.isfinite(hfold)
            p = np.full(len(ht), np.nan, dtype=np.float32)
            for i in range(k):
                te = hfold == i
                m = self._lgb(HOURLY_PARAMS).fit(ht.loc[ok & ~te, self.hourly_cols_], y[ok & ~te])
                p[te] = m.predict(ht.loc[te, self.hourly_cols_])
            self.hourly_model_ = self._lgb(HOURLY_PARAMS).fit(ht.loc[ok, self.hourly_cols_], y[ok])
            d = d.merge(_hourly_outputs(ht, p), on=["station_id", "date"], how="left")

        if self.neural_hourly:
            # same principle with the neural network, trained in a separate process
            self.neural_dir_ = tempfile.mkdtemp(prefix="leafwet_neural_")
            Xn, Yn, keys = neural.build_windows(ht)
            nfold = keys.station_id.map(pd.Series(folds, index=d.station_id.values).groupby(level=0).first())
            np.save(os.path.join(self.neural_dir_, "X.npy"), Xn)
            np.save(os.path.join(self.neural_dir_, "Y.npy"), Yn)
            np.save(os.path.join(self.neural_dir_, "fold.npy"), nfold.fillna(-1).values.astype(int))
            np.save(os.path.join(self.neural_dir_, "seed.npy"), np.array(self.seed))
            del Xn, Yn
            neural.run_worker("train", self.neural_dir_)
            q = np.load(os.path.join(self.neural_dir_, "oof.npy"))
            d = d.merge(neural.daily_outputs(keys, q), on=["station_id", "date"], how="left")
            for f in ("X.npy", "Y.npy", "fold.npy", "oof.npy"):
                os.remove(os.path.join(self.neural_dir_, f))

        self.daily_cols_ = self._daily_features(d)
        X, y = d[self.daily_cols_], d.dh.values
        keep = np.ones(len(d), dtype=bool)
        # the sensors are more reliable in recent years, and the test years are recent
        w = np.where(d.date.dt.year.values >= self.recent_from, 1.0, self.old_weight) \
            if self.recent_weighting else np.ones(len(d))

        if self.label_cleaning:
            # first pass: what do the other stations predict for each station?
            oof = np.zeros(len(d))
            for i in range(k):
                te = folds == i
                oof[te] = self._lgb(DAILY_PARAMS).fit(X[~te], y[~te], sample_weight=w[~te]).predict(X[te])
            res = pd.DataFrame({"station_id": d.station_id.values, "date": d.date.values,
                                "res": y - np.clip(oof, 0, 24)})
            drift = np.zeros(len(d))
            for _, g in res.groupby("station_id", sort=False):
                s = g.set_index("date").res
                cal = pd.date_range(s.index.min(), s.index.max(), freq="D")
                r = s.reindex(cal).rolling(self.cleaning_window, center=True, min_periods=10).mean()
                drift[g.index.values] = r.loc[s.index].values
            keep = ~(np.abs(drift) > self.cleaning_threshold)
            self.n_discarded_ = int((~keep).sum())

        self.n_train_ = int(keep.sum())
        self.daily_models_ = [self._lgb(DAILY_PARAMS, s).fit(X[keep], y[keep], sample_weight=w[keep])
                              for s in range(self.daily_seeds)]
        if self.distribution_model:
            classes = np.clip(np.ceil(y[keep] - 1e-9), 0, 24).astype(int)
            self.distribution_model_ = lgb.LGBMClassifier(
                **DISTRIBUTION_PARAMS, random_state=self.seed, n_jobs=self.n_jobs
            ).fit(X[keep], classes, sample_weight=w[keep])
        if self.direct_gru:
            self._fit_direct(ht, d, y, w, keep)
        return self

    def _fit_direct(self, ht, d, y, w, keep):
        """Network of the daily duration, trained on the same days and weights as the daily model."""
        self.direct_dir_ = tempfile.mkdtemp(prefix="leafwet_direct_")
        Xn, Hn, keys = direct.build_windows(ht)
        lab = pd.DataFrame({"station_id": d.station_id.values, "date": d.date.values, "y": y, "w": w})[keep]
        lab = keys.merge(lab, on=["station_id", "date"], how="left")
        for name, a in (("X", Xn), ("H", Hn), ("y", lab.y.values.astype(np.float32)),
                        ("w", lab.w.fillna(0).values.astype(np.float32)),
                        ("conf", np.array([self.seed, self.direct_seeds]))):
            np.save(os.path.join(self.direct_dir_, name + ".npy"), a)
        del Xn, Hn
        direct.run_worker("train", self.direct_dir_)
        for name in ("X", "H", "y", "w", "conf"):
            os.remove(os.path.join(self.direct_dir_, name + ".npy"))

    # ------------------------------------------------------------------ predict

    def predict(self, test_dir, external_dir=None):
        return self.predict_tables(*self._tables(test_dir))

    def predict_tables(self, d, ht):
        d = d.reset_index(drop=True)
        if self.hourly_stacking:
            p = self.hourly_model_.predict(ht[self.hourly_cols_])
            d = d.merge(_hourly_outputs(ht, p), on=["station_id", "date"], how="left")
        if self.neural_hourly:
            Xn, _, keys = neural.build_windows(ht)
            np.save(os.path.join(self.neural_dir_, "X.npy"), Xn)
            del Xn
            neural.run_worker("predict", self.neural_dir_)
            q = np.load(os.path.join(self.neural_dir_, "pred.npy"))
            d = d.merge(neural.daily_outputs(keys, q), on=["station_id", "date"], how="left")
            for f in ("X.npy", "pred.npy"):
                os.remove(os.path.join(self.neural_dir_, f))
        for c in self.daily_cols_:
            if c not in d:
                d[c] = np.nan
        X = d[self.daily_cols_]
        seeds = [np.clip(m.predict(X), 0, 24) for m in self.daily_models_]
        parts = {"main": np.mean(seeds, axis=0)}
        if self.distribution_model:
            m = self.distribution_model_
            parts["distribution"] = _median_duration(m.classes_, m.predict_proba(X))
        if self.direct_gru:
            Xn, _, keys = direct.build_windows(ht)
            np.save(os.path.join(self.direct_dir_, "X.npy"), Xn)
            del Xn
            direct.run_worker("predict", self.direct_dir_)
            keys["p"] = np.load(os.path.join(self.direct_dir_, "pred.npy"))
            parts["direct_gru"] = d[["station_id", "date"]].merge(keys, on=["station_id", "date"], how="left").p.values
            for f in ("X.npy", "pred.npy"):
                os.remove(os.path.join(self.direct_dir_, f))
        # days without a prediction of the network (no hourly data): average of the other models
        P = np.column_stack(list(parts.values()))
        W = np.array([BLEND[k] for k in parts]) * np.isfinite(P)
        dh = np.clip((np.nan_to_num(P) * W).sum(1) / W.sum(1), 0, 24)
        # each part is kept for the ablation study (scripts/cv.py)
        self.parts_ = pd.DataFrame({**parts, **{f"main_seed{s}": v for s, v in enumerate(seeds)}})
        return pd.DataFrame({"station_id": d.station_id.values,
                             "date": d.date.dt.strftime("%Y-%m-%d").values, "dh": dh})
