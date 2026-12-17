"""Leaf wetness duration model (hackathon 2026).

Interface (see docs/code_kit_README.md)
---------------------------------------
    Model(**params)                        each contribution is a boolean constructor parameter
    fit(train_dir, external_dir=None)      all the preprocessing and the training; returns self
    predict(test_dir, external_dir=None)   DataFrame ['station_id', 'date', 'dh'], dh in hours (0 to 24)

The default model is version 6. Every element below is True by default and can be disabled.

Original contributions
----------------------
    hourly_stacking, neural_hourly   1. from the hour to the day: two models of the hourly wet fraction, whose
                                     out-of-fold predictions are given to the daily models
    simulated_sensor                 2. output of a simulated resistive sensor (water film, ions, frost) in the
                                     hourly trees, see features.simulated_sensor
    recent_weighting                 3. the training days before recent_from weigh old_weight

Elements of the model
---------------------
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
    physical_features  hourly variables taken from the physical models of leaf wetness
    station_context   the daily models also read the neighbouring days, the level of the humidity sensor of
                      the station (features.station_context), and a second set of hourly predictions (trees
                      trained without the discarded days, network that reads the simulated sensor, or with
                      another random seed when simulated_sensor is False); needs both hourly models

snap_low, snap_high: predictions below 0.3 h become 0, above 23 h become 24 (None: disabled).
Version 4 is the model with simulated_sensor=False, station_context=False, snap_low=None, snap_high=None.

The daily model is a gradient-boosted tree model trained on the absolute error, the competition
metric, averaged over daily_seeds random seeds. The final prediction is a weighted average of the
daily model and of the last two models (BLEND, weights rescaled when a model is disabled). With
distribution_model=False, direct_gru=False and daily_seeds=1, version 4 becomes version 3.
No external data are used. Nothing is learned from the test folder.

Options tested and not kept (experiments/RESULTS.md), all off by default
-------------------------------------------------------------------------------
    zero_threshold, full_threshold   predict 0 (24) when the distribution model gives the dry (24 h)
                                     class a probability above the threshold
    blend                            "mean", or "median": weighted median of the three models
    fold_average                     levels ("hourly", "neural", "daily") whose prediction is the
                                     average of the fold models and of the complete model
    use_location                     False: latitude, longitude and altitude removed
    sea_distance                     distance to the sea added to the daily table (the sensors miss more
                                     rain inland, in winter)
    sensor_features                  distance to the sea and rain event in the hourly tree model
    calibrated_sensor                a second simulated sensor, its constants chosen on the training stations
    hourly_cleaning                  "trees" or "all": the hourly trees (and the hourly network) are trained a
                                     second time without the days discarded by the label cleaning
    simulated_networks               the two networks also read the simulated sensor
    station_weights                  {station_id: weight}, multiplies the weight of the training days
    daily_params                     replaces some parameters of the main daily model
    monotone                         monotone constraints in the main daily model
    hourly_seeds, neural_seeds       number of trainings averaged for each hourly model
    poisson_features                 quartiles of the duration, from the Poisson binomial law of the
                                     24 hourly predictions
    neural_daily_loss                weight of the error on the daily sum in the loss of neural.py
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
LOCATION = ("latitude", "longitude", "altitude")
# expected direction of the duration, for the option monotone
INCREASING = ("p_sum", "p_night", "hu_ge90", "hrr_hours", "hwet_proxy")      # and the outputs q_* of neural.py
DECREASING = ("hdpd_mean", "hdpd_min")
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


def _poisson_quantiles(p, prefix):
    """Quartiles of the number of wet hours if the 24 hours were independent (Poisson binomial law)."""
    p = np.clip(np.nan_to_num(np.asarray(p, float)), 0, 1)
    law = np.zeros((len(p), 25))
    law[:, 0] = 1
    for j in range(p.shape[1]):
        law[:, 1:] = law[:, 1:] * (1 - p[:, [j]]) + law[:, :-1] * p[:, [j]]
        law[:, 0] *= 1 - p[:, j]
    cum, row, out = law.cumsum(1), np.arange(len(p)), {}
    for q in (0.25, 0.5, 0.75):
        j = (cum >= q - 1e-12).argmax(1)
        below = np.where(j > 0, cum[row, j - 1], 0.0)
        out[f"{prefix}_pb{int(100 * q)}"] = np.clip(j - 0.5 + (q - below) / np.maximum(law[row, j], 1e-9), 0, 24)
    return pd.DataFrame(out).astype(np.float32)


def _weighted_median(P, W):
    """Weighted median of each row of P; a weight of 0 removes the value."""
    o = np.argsort(np.where(W > 0, P, np.inf), axis=1)
    Ps, Ws = np.take_along_axis(P, o, 1), np.take_along_axis(W, o, 1)
    c = Ws.cumsum(1)
    return Ps[np.arange(len(P)), (c >= c[:, [-1]] / 2 - 1e-12).argmax(1)]


class Model:
    def __init__(self, hourly_features=True, hourly_stacking=True, neural_hourly=True, label_cleaning=True,
                 physical_features=True, recent_weighting=True,
                 distribution_model=True, direct_gru=True, daily_seeds=2, direct_seeds=2, old_weight=0.25, recent_from=2019,
                 n_folds=5, cleaning_window=31, cleaning_threshold=3.0, seed=0, n_jobs=-1,
                 zero_threshold=None, full_threshold=None, snap_low=0.3, snap_high=23, blend="mean",
                 fold_average=(), use_location=True, station_weights=None, daily_params=None, monotone=False,
                 hourly_seeds=1, neural_seeds=1, poisson_features=False, neural_daily_loss=0.0,
                 sea_distance=False, sensor_features=False, simulated_sensor=True, simulated_networks=False,
                 calibrated_sensor=False, hourly_cleaning=None, station_context=True):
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
        # options under test, see the top of this file
        self.zero_threshold, self.full_threshold = zero_threshold, full_threshold
        self.snap_low, self.snap_high, self.blend = snap_low, snap_high, blend
        self.fold_average, self.use_location = tuple(fold_average), use_location
        self.station_weights, self.daily_params = station_weights, dict(daily_params or {})
        self.monotone, self.poisson_features = monotone, poisson_features
        self.hourly_seeds, self.neural_seeds = hourly_seeds, neural_seeds
        self.neural_daily_loss, self.sea_distance = neural_daily_loss, sea_distance
        self.sensor_features, self.simulated_sensor = sensor_features, simulated_sensor
        self.simulated_networks, self.calibrated_sensor = simulated_networks, calibrated_sensor
        # the station context reads the predictions of both hourly models
        self.hourly_cleaning, self.station_context = hourly_cleaning, station_context and hourly_stacking and neural_hourly
        self.n_jobs = min(MAX_THREADS, os.cpu_count() or 1) if n_jobs == -1 else n_jobs

    # ------------------------------------------------------------------ tables

    def _tables(self, folder):
        need_hourly = self.hourly_features or self.hourly_stacking or self.neural_hourly or self.direct_gru
        st = F.read_stations(folder)
        ht, agg = self.hourly_tables(folder, st) if need_hourly else (None, None)
        return F.daily_table(F.read_daily(folder), st, agg), ht

    def hourly_tables(self, folder, st):
        """Hourly table with the simulated sensor, and its daily aggregates (also used by scripts/cv.py)."""
        # the simulated sensor needs the physical variables, even when the models do not read them
        ht = F.hourly_table(F.read_hourly(folder), st if self.physical_features or self.simulated_sensor else None)
        unread = [] if self.physical_features else [c for c in F.PHYSICAL if c in ht]
        agg = F.daily_from_hourly(ht.drop(columns=unread))
        return self.add_sensor(ht, st).drop(columns=unread), agg

    def add_sensor(self, ht, st):
        """Simulated sensors, added to the hourly table."""
        self.stations_ = st
        if self.sensor_features:
            ht = F.sensor_features(ht, st)
        if self.simulated_sensor:
            ht = F.simulated_sensor(ht, st)
        return ht

    def _network_table(self, ht):
        return ht if self.simulated_networks else ht.drop(columns=neural.SIMULATED, errors="ignore")

    def _daily_features(self, table):
        cols = F.daily_feature_names(table)
        if not self.hourly_features:
            cols = [c for c in cols if not c.startswith(HOURLY_DERIVED_PREFIXES)]
        if not self.use_location:
            cols = [c for c in cols if c not in LOCATION]
        return cols

    def _lgb(self, params, seed=0):
        return lgb.LGBMRegressor(**params, random_state=self.seed + seed, n_jobs=self.n_jobs)

    # ------------------------------------------------------------------ fit

    def fit(self, train_dir, external_dir=None):
        return self.fit_tables(*self._tables(train_dir))

    def fit_tables(self, d, ht):
        """Training from the tables built by features.py (used directly by scripts/cv.py)."""
        if self.calibrated_sensor:
            self.sensor_setting_ = F.calibrate_sensor(ht, self.stations_)
            ht = F.calibrated_sensor(ht, self.stations_, self.sensor_setting_)
        d0 = d
        d, folds = self._fit_hourly(d0, ht)
        y, w, keep = self._fit_cleaning(d, folds)
        if self.station_context:
            d = self._fit_context(d0, d, ht, keep, folds)
            self.daily_cols_ = self._daily_features(d)
        elif self.hourly_cleaning and self.label_cleaning and self.hourly_stacking:
            # the days discarded become hours without a label; the validation folds do not change
            clean = self._clean_hours(ht, d, keep)
            network = [] if self.hourly_cleaning == "all" else [c for c in d if c.startswith("q_")]
            previous = d[["station_id", "date"] + network]
            d, folds = self._fit_hourly(d0, clean, network=self.hourly_cleaning == "all", previous=previous)
        self._fit_trees(d, y, w, keep, folds)
        if self.direct_gru:
            self._fit_direct(ht, d, y, w, keep)
        return self

    @staticmethod
    def _clean_hours(ht, d, keep):
        """Hourly table where the discarded days have no label."""
        bad = d.loc[~keep, ["station_id", "date"]].assign(bad=1.0)
        bad = ht[["station_id", "date"]].merge(bad, on=["station_id", "date"], how="left").bad.notna().values
        return ht.assign(h=np.where(bad, np.nan, ht.h.values))

    @staticmethod
    def _join_context(base, trees, network, second):
        """Daily table with the first set of hourly predictions (trees, network), the second one
        (prefix alt_) and the context of the station."""
        k = ["station_id", "date"]
        d = base.merge(trees, on=k, how="left").merge(network, on=k, how="left")
        second = second.rename(columns={c: "alt_" + c for c in second if c not in k})
        return F.station_context(d).merge(second, on=k, how="left")

    def _fit_context(self, d0, d, ht, keep, folds):
        """Second set of hourly models, then the daily table of station_context."""
        k = ["station_id", "date"]
        p, q = ([c for c in d if c.startswith(x)] for x in ("p_", "q_"))
        first = self.hourly_models_, self.hourly_fold_models_
        d2, _ = self._fit_hourly(d0, self._clean_hours(ht, d, keep), network=False, previous=d[k + q])
        self.second_models_, (self.hourly_models_, self.hourly_fold_models_) = self.hourly_models_, first
        plain = self.neural_dir_
        # without the simulated sensor, the second network only differs by its random seed
        network = self._fit_network(d, folds, ht, 0 if self.simulated_sensor else 1)
        self.neural_dir_, self.sensor_dir_ = plain, self.neural_dir_
        return self._join_context(d.drop(columns=p + q), d[k + p], network, d2[k + p + q])

    def _fit_hourly(self, d, ht, network=True, previous=None):
        """Hourly models. Returns the daily table with their out-of-fold predictions, and the folds."""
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
            self.hourly_fold_models_ = []
            for i in range(k):
                te = hfold == i
                ms = [self._lgb(HOURLY_PARAMS, s).fit(ht.loc[ok & ~te, self.hourly_cols_], y[ok & ~te])
                      for s in range(self.hourly_seeds)]
                p[te] = np.mean([m.predict(ht.loc[te, self.hourly_cols_]) for m in ms], axis=0)
                self.hourly_fold_models_ += ms
            self.hourly_models_ = [self._lgb(HOURLY_PARAMS, s).fit(ht.loc[ok, self.hourly_cols_], y[ok])
                                   for s in range(self.hourly_seeds)]
            d = d.merge(_hourly_outputs(ht, p), on=["station_id", "date"], how="left")

        if not network:            # second pass: predictions of the network of the first pass
            d = d.merge(previous, on=["station_id", "date"], how="left")
        elif self.neural_hourly:
            # same principle with the neural network, trained in a separate process
            d = d.merge(self._fit_network(d, folds, self._network_table(ht)), on=["station_id", "date"], how="left")
        return self._add_options(d), folds

    def _fit_network(self, d, folds, ht, seed=0):
        """Trains the hourly network (neural_dir_). Returns its daily variables, out of fold."""
        self.neural_dir_ = tempfile.mkdtemp(prefix="leafwet_neural_")
        Xn, Yn, keys = neural.build_windows(ht)
        nfold = keys.station_id.map(pd.Series(folds, index=d.station_id.values).groupby(level=0).first())
        np.save(os.path.join(self.neural_dir_, "X.npy"), Xn)
        np.save(os.path.join(self.neural_dir_, "Y.npy"), Yn)
        np.save(os.path.join(self.neural_dir_, "fold.npy"), nfold.fillna(-1).values.astype(int))
        np.save(os.path.join(self.neural_dir_, "seed.npy"), np.array(self.seed + seed))
        np.save(os.path.join(self.neural_dir_, "conf.npy"), np.array([self.neural_seeds, self.neural_daily_loss]))
        del Xn, Yn
        neural.run_worker("train", self.neural_dir_)
        q = np.load(os.path.join(self.neural_dir_, "oof.npy"))
        for f in ("X.npy", "Y.npy", "fold.npy", "oof.npy"):
            os.remove(os.path.join(self.neural_dir_, f))
        return neural.daily_outputs(keys, q)

    def _add_options(self, d):
        if self.sea_distance:
            d = d.assign(sea=F.sea_distance(d.latitude, d.longitude))
        if not self.poisson_features:
            return d
        new = [_poisson_quantiles(d[[f"{c}_h{j:02d}" for j in range(1, 25)]], c) for c in "pq" if f"{c}_h01" in d]
        return pd.concat([d.reset_index(drop=True)] + new, axis=1)

    def _main_params(self):
        p = {**DAILY_PARAMS, **self.daily_params}
        if self.monotone:
            p["monotone_constraints"] = [1 if c in INCREASING or c.startswith("q_") else -1 if c in DECREASING else 0
                                         for c in self.daily_cols_]
        return p

    def _fit_cleaning(self, d, folds):
        """Weights of the training days, and the days kept by the label cleaning."""
        k = folds.max() + 1
        self.daily_cols_ = self._daily_features(d)
        X, y = d[self.daily_cols_], d.dh.values
        keep = np.ones(len(d), dtype=bool)
        # the sensors are more reliable in recent years, and the test years are recent
        w = np.where(d.date.dt.year.values >= self.recent_from, 1.0, self.old_weight) \
            if self.recent_weighting else np.ones(len(d))
        if self.station_weights:
            w = w * d.station_id.map(self.station_weights).fillna(1.0).values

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

        return y, w, keep

    def _fit_trees(self, d, y, w, keep, folds):
        """Daily tree models: absolute error, and distribution."""
        X, params = d[self.daily_cols_], self._main_params()
        self.n_train_ = int(keep.sum())
        self.daily_models_ = [self._lgb(params, s).fit(X[keep], y[keep], sample_weight=w[keep])
                              for s in range(self.daily_seeds)]
        self.daily_fold_models_ = []
        if "daily" in self.fold_average:
            for i in range(folds.max() + 1):
                tr = keep & (folds != i)
                self.daily_fold_models_.append(self._lgb(params).fit(X[tr], y[tr], sample_weight=w[tr]))
        if self.distribution_model:
            classes = np.clip(np.ceil(y[keep] - 1e-9), 0, 24).astype(int)
            self.distribution_model_ = lgb.LGBMClassifier(
                **DISTRIBUTION_PARAMS, random_state=self.seed, n_jobs=self.n_jobs
            ).fit(X[keep], classes, sample_weight=w[keep])

    def _fit_direct(self, ht, d, y, w, keep):
        """Network of the daily duration, trained on the same days and weights as the daily model."""
        self.direct_dir_ = tempfile.mkdtemp(prefix="leafwet_direct_")
        Xn, Hn, keys = direct.build_windows(self._network_table(ht))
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

    def _predict_context(self, d, ht):
        k = ["station_id", "date"]
        p, q = ([c for c in d if c.startswith(x)] for x in ("p_", "q_"))
        second = _hourly_outputs(ht, np.mean([m.predict(ht[self.hourly_cols_]) for m in self.second_models_], axis=0))
        Xn, _, keys = neural.build_windows(ht)
        np.save(os.path.join(self.sensor_dir_, "X.npy"), Xn)
        del Xn
        neural.run_worker("predict", self.sensor_dir_)
        network = np.load(os.path.join(self.sensor_dir_, "pred.npy"))[:self.neural_seeds].mean(0)
        for f in ("X.npy", "pred.npy"):
            os.remove(os.path.join(self.sensor_dir_, f))
        return self._join_context(d.drop(columns=p + q), d[k + p], neural.daily_outputs(keys, network),
                                  second.merge(d[k + q], on=k, how="left"))

    def predict_tables(self, d, ht):
        d = d.reset_index(drop=True)
        if self.calibrated_sensor:
            ht = F.calibrated_sensor(ht, self.stations_, self.sensor_setting_)
        if self.hourly_stacking:
            ms = self.hourly_models_ + (self.hourly_fold_models_ if "hourly" in self.fold_average else [])
            p = np.mean([m.predict(ht[self.hourly_cols_]) for m in ms], axis=0)
            d = d.merge(_hourly_outputs(ht, p), on=["station_id", "date"], how="left")
        if self.neural_hourly:
            Xn, _, keys = neural.build_windows(self._network_table(ht))
            np.save(os.path.join(self.neural_dir_, "X.npy"), Xn)
            del Xn
            neural.run_worker("predict", self.neural_dir_)
            q = np.load(os.path.join(self.neural_dir_, "pred.npy"))       # (models, n, 24), complete models first
            q = (q if "neural" in self.fold_average else q[:self.neural_seeds]).mean(0)
            d = d.merge(neural.daily_outputs(keys, q), on=["station_id", "date"], how="left")
            for f in ("X.npy", "pred.npy"):
                os.remove(os.path.join(self.neural_dir_, f))
        if self.station_context:
            d = self._predict_context(d, ht)
        d = self._add_options(d)
        for c in self.daily_cols_:
            if c not in d:
                d[c] = np.nan
        X = d[self.daily_cols_]
        seeds = [np.clip(m.predict(X), 0, 24) for m in self.daily_models_]
        folds = [np.clip(m.predict(X), 0, 24) for m in self.daily_fold_models_]
        parts = {"main": np.mean(seeds + folds, axis=0)}
        if self.distribution_model:
            m = self.distribution_model_
            proba = np.zeros((len(X), 25))
            proba[:, np.asarray(m.classes_, int)] = m.predict_proba(X)
            parts["distribution"] = _median_duration(np.arange(25), proba)
        if self.direct_gru:
            Xn, _, keys = direct.build_windows(self._network_table(ht))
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
        if self.blend == "median":
            dh = np.clip(_weighted_median(np.nan_to_num(P), W), 0, 24)
        else:
            dh = np.clip((np.nan_to_num(P) * W).sum(1) / W.sum(1), 0, 24)
        if self.snap_low is not None:
            dh = np.where(dh < self.snap_low, 0.0, dh)
        if self.snap_high is not None:
            dh = np.where(dh > self.snap_high, 24.0, dh)
        if self.distribution_model and self.zero_threshold is not None:
            dh = np.where(proba[:, 0] > self.zero_threshold, 0.0, dh)
        if self.distribution_model and self.full_threshold is not None:
            dh = np.where(proba[:, 24] > self.full_threshold, 24.0, dh)
        # each part is kept for the ablation study (scripts/cv.py)
        self.parts_ = pd.DataFrame({**parts, **{f"main_seed{s}": v for s, v in enumerate(seeds)}})
        return pd.DataFrame({"station_id": d.station_id.values,
                             "date": d.date.dt.strftime("%Y-%m-%d").values, "dh": dh})
