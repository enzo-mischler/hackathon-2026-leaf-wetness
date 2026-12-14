"""
Leaf wetness duration (dh, hours/day) — Hackathon 2IA 2026, IMT Mines Alès / INRAE.

Model(...).fit(train_dir) / Model(...).predict(test_dir)

Base pipeline (always on)
-------------------------
* Target cleaning: days with an obviously failed sensor are dropped from training
  (stuck at 0 h or 24 h for >= 7 consecutive days, or 0 h on a day with >= 10 mm rain).
* Daily features: all daily inputs + dew point, dew-point depression, grass-minimum
  temperature minus dew point (i1n - Td), previous / next day rain (rr is a 6h-6h total),
  seasonality, station coordinates and altitude, a few hourly aggregates.
* Daily LightGBM with an L1 objective (the metric is the MAE), predictions clipped to [0, 24].

Original contributions (boolean constructor parameters, all True by default)
----------------------------------------------------------------------------
leaf_water_balance : C1 — physics. An hourly "leaf water reservoir" simulator:
    rain and dew fill the reservoir, evaporation (aerodynamic term driven by the
    vapour pressure deficit at leaf temperature + radiative term) empties it; the leaf
    is wet while the reservoir holds water. Leaf temperature is approximated from the
    unsheltered 50 cm temperature (i5), which captures night-time radiative cooling.
    Its 7 parameters are calibrated on the hourly wetness (h) of the training stations
    only. The simulated daily wet hours and reservoir statistics become features.
hourly_disaggregation : C2 — the target is learnt at the hour level. An hourly LightGBM
    (cross-entropy on h in [0, 1]) is trained on the training stations; the sum of its
    hourly probabilities over the day is stacked into the daily model. Out-of-fold
    predictions (GroupKFold by station) are used for training the daily model, so the
    stacking does not leak.
adaptive_rh_saturation : C3 — humidity sensors saturate at different levels (often
    92-98 % instead of 100 %), so a fixed "RH >= 90 %" rule means different things at
    different stations. For each station, the saturation level is estimated from its
    own inputs (high quantile of daily RH maxima over a centred 61-day window, clipped
    to [88, 100]); RH is rescaled to that level before dew points are computed, and
    "distance to saturation" features are added. Only inputs are used, never the target.
"""
from __future__ import annotations

import os
import time
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.model_selection import GroupKFold

warnings.filterwarnings("ignore", category=RuntimeWarning)

try:  # numba makes the hourly simulator ~100x faster; pure Python fallback otherwise
    from numba import njit
except ImportError:  # pragma: no cover
    def njit(*args, **kwargs):
        if len(args) == 1 and callable(args[0]):
            return args[0]
        return lambda f: f


SEED = 42

# --------------------------------------------------------------------------- physics


def sat_vp(t):
    """Saturation vapour pressure (hPa), Magnus formula (WMO), t in °C."""
    return 6.112 * np.exp(17.62 * t / (243.12 + t))


def dew_point(t, rh):
    rh = np.clip(rh, 1.0, 100.0)
    g = np.log(rh / 100.0) + 17.62 * t / (243.12 + t)
    return 243.12 * g / (17.62 - g)


@njit(cache=True)
def _simulate(t, u, rr, rg, wind, i5, params):
    """Hourly leaf water reservoir. Returns (wet fraction, reservoir mm).

    params = [g0, g1, beta, wmax, phi, a_leaf, w_thr]
      E   = (g0 + g1 * wind) * (es(T_leaf) - e_a) + beta * rg      [mm/h, >0 = evaporation]
      W  <- clip(W + phi * rr - E, 0, wmax)
      wet = min(1, W / w_thr)
    """
    g0, g1, beta, wmax, phi, a_leaf, w_thr = params
    n = t.shape[0]
    wet = np.full(n, np.nan)
    res = np.full(n, np.nan)
    W = 0.0
    for k in range(n):
        if np.isnan(t[k]) or np.isnan(u[k]):
            W = 0.0  # gap in the record: restart from a dry leaf
            continue
        tl = t[k]
        if not np.isnan(i5[k]):
            tl = t[k] + a_leaf * (i5[k] - t[k])
        ea = 6.112 * np.exp(17.62 * t[k] / (243.12 + t[k])) * min(u[k], 100.0) / 100.0
        esl = 6.112 * np.exp(17.62 * tl / (243.12 + tl))
        w = wind[k] if not np.isnan(wind[k]) else 2.0
        r = rg[k] if not np.isnan(rg[k]) else 0.0
        p = rr[k] if not np.isnan(rr[k]) else 0.0
        E = (g0 + g1 * w) * (esl - ea) + beta * r
        W = W + phi * p - E
        if W < 0.0:
            W = 0.0
        if W > wmax:
            W = wmax
        wet[k] = min(1.0, W / w_thr)
        res[k] = W
    return wet, res


# defaults (physically plausible orders of magnitude) and bounds, optimised in log space
PHYS_DEFAULT = np.array([0.01, 0.01, 0.0008, 0.3, 1.0, 1.0, 0.02])
PHYS_LO = np.array([1e-4, 1e-4, 1e-5, 0.02, 0.05, 0.0, 1e-3])
PHYS_HI = np.array([0.5, 0.5, 0.01, 3.0, 1.0, 1.5, 0.5])


def _to_params(z):
    return np.clip(np.exp(z), PHYS_LO, PHYS_HI)


# --------------------------------------------------------------------------- io

DAILY_TARGET = "dh"
HOURLY_TARGET = "h"


def _read_dir(d):
    stations = pd.read_csv(os.path.join(d, "stations.csv"))
    stations["station_id"] = stations["station_id"].astype(str)
    daily, hourly = [], []
    for sid in stations["station_id"]:
        fd = os.path.join(d, "daily", f"{sid}.csv")
        fh = os.path.join(d, "hourly", f"{sid}.csv")
        if os.path.exists(fd):
            x = pd.read_csv(fd, dtype={"station_id": str})
            x["station_id"] = sid
            daily.append(x)
        if os.path.exists(fh):
            x = pd.read_csv(fh, dtype={"station_id": str})
            x["station_id"] = sid
            hourly.append(x)
    daily = pd.concat(daily, ignore_index=True) if daily else pd.DataFrame()
    hourly = pd.concat(hourly, ignore_index=True) if hourly else pd.DataFrame()
    if len(daily):
        daily["date_j"] = pd.to_datetime(daily["date_j"])
    if len(hourly):
        hourly["date_j"] = pd.to_datetime(hourly["date_j"])
    return stations, daily, hourly


# --------------------------------------------------------------------------- model


class Model:
    def __init__(
        self,
        leaf_water_balance: bool = True,
        hourly_disaggregation: bool = True,
        adaptive_rh_saturation: bool = True,
        n_folds: int = 5,
        max_hourly_rows: int = 1_500_000,
        verbose: bool = True,
    ):
        self.leaf_water_balance = leaf_water_balance
        self.hourly_disaggregation = hourly_disaggregation
        self.adaptive_rh_saturation = adaptive_rh_saturation
        self.n_folds = n_folds
        self.max_hourly_rows = max_hourly_rows
        self.verbose = verbose

        self.phys_params = PHYS_DEFAULT.copy()
        self.hourly_model = None
        self.daily_model = None
        self.daily_features = None
        self.hourly_features = None

    # ------------------------------------------------------------------ utils
    def _log(self, *a):
        if self.verbose:
            print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)

    # ------------------------------------------------------------------ hourly prep
    def _prepare_hourly(self, hourly, stations):
        """Regular hourly grid per station + base and optional (C3, C1) hourly features."""
        if hourly is None or len(hourly) == 0:
            return pd.DataFrame()
        h = hourly.copy()
        h["ts"] = h["date_j"] + pd.to_timedelta(h["heure"].astype(int), unit="h")
        h = h.drop_duplicates(["station_id", "ts"]).sort_values(["station_id", "ts"])

        out = []
        for sid, g in h.groupby("station_id", sort=False):
            g = g.set_index("ts")
            full = pd.date_range(g.index.min(), g.index.max(), freq="h")
            g = g.reindex(full)
            g["station_id"] = sid
            g.index.name = "ts"
            # date_j / heure on the regular grid: hour k in 1..24 belongs to day (ts - k h)
            ts = g.index.to_series()
            hr = ts.dt.hour.replace(0, 24)
            g["heure"] = hr.values
            g["date_j"] = (ts - pd.to_timedelta(hr, unit="h")).dt.normalize().values
            out.append(g.reset_index())
        h = pd.concat(out, ignore_index=True)

        for c in ["t", "u", "rr", "rg", "vt", "i5", "u8", "u9", "vx", "par_h"]:
            if c not in h:
                h[c] = np.nan
        # unfiltered hourly data: remove physically impossible values
        h.loc[(h["t"] < -40) | (h["t"] > 50), "t"] = np.nan
        h.loc[(h["i5"] < -45) | (h["i5"] > 60), "i5"] = np.nan
        h.loc[(h["u"] < 0) | (h["u"] > 105), "u"] = np.nan
        h.loc[(h["rr"] < 0) | (h["rr"] > 150), "rr"] = np.nan
        h.loc[(h["rg"] < 0) | (h["rg"] > 450), "rg"] = np.nan
        h["u"] = h["u"].clip(upper=100)
        h["wind"] = h["vt"] / 3.6  # km over one hour -> m/s

        # C3: station-adaptive humidity saturation level
        if self.adaptive_rh_saturation:
            dmax = h.groupby(["station_id", "date_j"])["u"].max().rename("u_dmax").reset_index()
            dmax["u_sat"] = (
                dmax.groupby("station_id")["u_dmax"]
                .transform(lambda s: s.rolling(61, center=True, min_periods=10).quantile(0.9))
                .clip(88, 100)
            )
            h = h.merge(dmax[["station_id", "date_j", "u_sat"]], on=["station_id", "date_j"], how="left")
            h["u_sat"] = h["u_sat"].fillna(100.0)
            h["u_eff"] = np.clip(h["u"] * 100.0 / h["u_sat"], 0, 100)
            h["u_gap_sat"] = h["u_sat"] - h["u"]
        else:
            h["u_eff"] = h["u"]

        h["td"] = dew_point(h["t"], h["u_eff"])
        h["dpd"] = h["t"] - h["td"]
        h["i5_minus_t"] = h["i5"] - h["t"]
        h["i5_minus_td"] = h["i5"] - h["td"]
        h["vpd"] = sat_vp(h["t"]) * (1 - h["u_eff"] / 100.0)

        g = h.groupby("station_id", sort=False)
        rain = (h["rr"].fillna(0) > 0.1).astype(float)
        h["rr_prev3"] = g["rr"].transform(lambda s: s.rolling(3, min_periods=1).sum())
        h["rr_prev12"] = g["rr"].transform(lambda s: s.rolling(12, min_periods=1).sum())
        h["rg_prev3"] = g["rg"].transform(lambda s: s.rolling(3, min_periods=1).sum())
        h["u_lag1"] = g["u_eff"].shift(1)
        h["u_lag3"] = g["u_eff"].shift(3)
        h["u_lead1"] = g["u_eff"].shift(-1)
        h["dpd_min6"] = g["dpd"].transform(lambda s: s.rolling(6, min_periods=1).min())
        # hours since last rain (capped at 72)
        grp = rain.groupby(h["station_id"]).cumsum()
        h["h_since_rain"] = h.groupby([h["station_id"], grp]).cumcount().clip(upper=72).astype(float)
        doy = h["ts"].dt.dayofyear
        h["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
        h["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
        h["hod_sin"] = np.sin(2 * np.pi * h["heure"] / 24)
        h["hod_cos"] = np.cos(2 * np.pi * h["heure"] / 24)

        st = stations[["station_id", "altitude", "longitude", "latitude"]]
        h = h.merge(st, on="station_id", how="left")

        if self.leaf_water_balance:
            h = self._add_physics(h)
        return h

    def _run_physics(self, h, params):
        wet = np.empty(len(h))
        res = np.empty(len(h))
        u_col = "u_eff"
        for sid, idx in h.groupby("station_id", sort=False).indices.items():
            s = h.iloc[idx]
            w, r = _simulate(
                s["t"].to_numpy(float), s[u_col].to_numpy(float), s["rr"].to_numpy(float),
                s["rg"].to_numpy(float), s["wind"].to_numpy(float), s["i5"].to_numpy(float),
                np.asarray(params, float),
            )
            wet[idx] = w
            res[idx] = r
        return wet, res

    def _add_physics(self, h):
        wet, res = self._run_physics(h, self.phys_params)
        h["phys_wet"] = wet
        h["phys_res"] = res
        return h

    def _calibrate_physics(self, h):
        """C1: fit the 7 reservoir parameters on hourly h of the training stations (MAE)."""
        mask_st = h.groupby("station_id")[HOURLY_TARGET].transform(lambda s: s.notna().any())
        hc = h[mask_st].reset_index(drop=True)
        # keep the calibration fast: at most ~12 stations-worth of contiguous series
        sids = hc["station_id"].unique()
        rng = np.random.RandomState(SEED)
        if len(sids) > 12:
            sids = rng.choice(sids, 12, replace=False)
        hc = hc[hc["station_id"].isin(sids)].reset_index(drop=True)
        y = hc[HOURLY_TARGET].to_numpy(float)
        ok = ~np.isnan(y)

        def loss(z):
            wet, _ = self._run_physics(hc, _to_params(z))
            m = ok & ~np.isnan(wet)
            return np.mean(np.abs(wet[m] - y[m])) if m.any() else 1.0

        z0 = np.log(PHYS_DEFAULT)
        l0 = loss(z0)
        r = minimize(loss, z0, method="Nelder-Mead",
                     options={"maxiter": 400, "xatol": 1e-3, "fatol": 1e-5})
        self.phys_params = _to_params(r.x)
        self._log(f"C1 physics calibrated: hourly MAE {l0:.4f} -> {r.fun:.4f}; params",
                  np.round(self.phys_params, 5))

    # ------------------------------------------------------------------ hourly model (C2)
    def _hourly_feature_list(self, h):
        feats = ["t", "u", "u_eff", "td", "dpd", "vpd", "rr", "rg", "wind", "vx", "i5",
                 "i5_minus_t", "i5_minus_td", "u8", "u9", "rr_prev3", "rr_prev12", "rg_prev3",
                 "u_lag1", "u_lag3", "u_lead1", "dpd_min6", "h_since_rain",
                 "doy_sin", "doy_cos", "hod_sin", "hod_cos", "altitude", "longitude", "latitude"]
        if self.adaptive_rh_saturation:
            feats += ["u_sat", "u_gap_sat"]
        if self.leaf_water_balance:
            feats += ["phys_wet", "phys_res"]
        return [f for f in feats if f in h.columns]

    HOURLY_PARAMS = dict(objective="cross_entropy", learning_rate=0.05, num_leaves=127,
                         min_data_in_leaf=200, feature_fraction=0.8, bagging_fraction=0.5,
                         bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=SEED)
    HOURLY_ROUNDS = 400

    def _fit_hourly(self, h):
        d = h[h[HOURLY_TARGET].notna()]
        if self.max_hourly_rows and len(d) > self.max_hourly_rows:  # keeps the 6 h budget comfortable
            d = d.sample(self.max_hourly_rows, random_state=SEED)
        ds = lgb.Dataset(d[self.hourly_features], d[HOURLY_TARGET].clip(0, 1))
        return lgb.train(self.HOURLY_PARAMS, ds, self.HOURLY_ROUNDS)

    # ------------------------------------------------------------------ daily features
    def _hourly_aggregates(self, h):
        if len(h) == 0:
            return pd.DataFrame(columns=["station_id", "date_j"])
        night = (h["rg"].fillna(0) <= 1).astype(float)
        a = pd.DataFrame({
            "station_id": h["station_id"], "date_j": h["date_j"],
            "hx_valid": h["u"].notna().astype(float),
            "hx_rain_h": (h["rr"] > 0.1).astype(float),
            "hx_u95_h": (h["u_eff"] >= 95).astype(float),
            "hx_dpd1_h": (h["dpd"] <= 1.0).astype(float),
            "hx_dpd_night": h["dpd"].where(night > 0),
            "hx_i5td_night": h["i5_minus_td"].where(night > 0),
            "hx_dpd_min": h["dpd"],
        })
        agg = {"hx_valid": "sum", "hx_rain_h": "sum", "hx_u95_h": "sum", "hx_dpd1_h": "sum",
               "hx_dpd_night": "mean", "hx_i5td_night": "min", "hx_dpd_min": "min"}
        if self.leaf_water_balance:
            a["phys_dh"] = h["phys_wet"]
            a["phys_res_max"] = h["phys_res"]
            a["phys_wet_dry_h"] = h["phys_wet"].where(h["rr"].fillna(0) <= 0.1)  # dew-only wetness
            agg.update(phys_dh="sum", phys_res_max="max", phys_wet_dry_h="sum")
        if self.hourly_disaggregation and "hourly_pred" in h:
            a["hm_dh"] = h["hourly_pred"]
            a["hm_dh_night"] = h["hourly_pred"].where(night > 0)
            agg.update(hm_dh="sum", hm_dh_night="sum")
        out = a.groupby(["station_id", "date_j"]).agg(agg).reset_index()
        # rescale sums to 24 h when some hours are missing
        scale = 24.0 / out["hx_valid"].clip(lower=1)
        for c in ["phys_dh", "hm_dh", "phys_wet_dry_h"]:
            if c in out:
                out[c] = out[c] * scale
        return out

    def _daily_features(self, daily, stations, hagg):
        d = daily.copy().sort_values(["station_id", "date_j"])
        # regular daily grid so that lags never cross a gap (e.g. 2024 -> 2026)
        out = []
        for sid, g in d.groupby("station_id", sort=False):
            g = g.set_index("date_j")
            g = g.reindex(pd.date_range(g.index.min(), g.index.max(), freq="D"))
            g["station_id"] = sid
            g.index.name = "date_j"
            out.append(g.reset_index())
        d = pd.concat(out, ignore_index=True)

        um = d["um"].clip(0, 100) if "um" in d else np.nan
        ux = d["ux"].clip(0, 100) if "ux" in d else np.nan
        if self.adaptive_rh_saturation and "ux" in d:
            d["ux_sat"] = (d.groupby("station_id")["ux"]
                           .transform(lambda s: s.rolling(61, center=True, min_periods=10).quantile(0.9))
                           .clip(88, 100).fillna(100))
            d["ux_gap_sat"] = d["ux_sat"] - d["ux"]
            um = np.clip(um * 100 / d["ux_sat"], 0, 100)
            ux = np.clip(ux * 100 / d["ux_sat"], 0, 100)
        d["td_m"] = dew_point(d["tm"], um)
        d["dpd_m"] = d["tm"] - d["td_m"]
        d["td_n"] = dew_point(d["tn"], ux)  # dew point at the coolest, most humid moment
        if "i1n" in d:
            d["grass_minus_td"] = d["i1n"] - d["td_m"]
        if "i5n" in d:
            d["i5n_minus_td"] = d["i5n"] - d["td_m"]
        d["tn_minus_td"] = d["tn"] - d["td_m"]
        d["amp_t"] = d["tx"] - d["tn"]

        g = d.groupby("station_id", sort=False)
        for c in ["rr", "u9", "um", "dpd_m"]:
            if c in d:
                d[f"{c}_prev"] = g[c].shift(1)
                d[f"{c}_next"] = g[c].shift(-1)
        d["rr_3d"] = g["rr"].transform(lambda s: s.rolling(3, center=True, min_periods=1).sum())
        doy = d["date_j"].dt.dayofyear
        d["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
        d["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)

        st = stations[["station_id", "altitude", "longitude", "latitude"]]
        d = d.merge(st, on="station_id", how="left")
        if hagg is not None and len(hagg):
            d = d.merge(hagg, on=["station_id", "date_j"], how="left")
        return d

    def _daily_feature_list(self, d):
        drop = {"station_id", "date_j", DAILY_TARGET, "h", "name", "gvx"}
        return [c for c in d.columns if c not in drop and pd.api.types.is_numeric_dtype(d[c])]

    DAILY_PARAMS = dict(objective="l1", learning_rate=0.03, num_leaves=63, min_data_in_leaf=50,
                        feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1,
                        lambda_l2=1.0, verbose=-1, seed=SEED)
    DAILY_ROUNDS = 1500

    # ------------------------------------------------------------------ cleaning
    @staticmethod
    def _clean_target(d):
        d = d[d[DAILY_TARGET].notna()].copy()
        d[DAILY_TARGET] = d[DAILY_TARGET].clip(0, 24)
        d = d.sort_values(["station_id", "date_j"])
        # runs of identical values at 0 or 24 h lasting >= 7 days = stuck sensor
        key = (d[DAILY_TARGET] != d.groupby("station_id")[DAILY_TARGET].shift()).cumsum()
        run = d.groupby(["station_id", key])[DAILY_TARGET].transform("size")
        stuck = (run >= 7) & d[DAILY_TARGET].isin([0.0, 24.0])
        dead = (d[DAILY_TARGET] == 0) & (d.get("rr", 0) >= 10)
        n0 = len(d)
        d = d[~(stuck | dead)]
        return d, n0 - len(d)

    # ------------------------------------------------------------------ API
    def fit(self, train_dir):
        t0 = time.time()
        stations, daily, hourly = _read_dir(train_dir)
        self._log(f"train: {len(stations)} stations, {len(daily)} days, {len(hourly)} hours")

        h = pd.DataFrame()
        if len(hourly):
            lw = self.leaf_water_balance
            self.leaf_water_balance = False          # prepare without physics first
            h = self._prepare_hourly(hourly, stations)
            self.leaf_water_balance = lw
            if lw:
                self._calibrate_physics(h)
                h = self._add_physics(h)

        if self.hourly_disaggregation and len(h):
            self.hourly_features = self._hourly_feature_list(h)
            # out-of-fold hourly predictions for the stacked daily model
            h["hourly_pred"] = np.nan
            sids = h["station_id"].to_numpy()
            gkf = GroupKFold(n_splits=min(self.n_folds, len(np.unique(sids))))
            for k, (tr, va) in enumerate(gkf.split(h, groups=sids)):
                m = self._fit_hourly(h.iloc[tr])
                h.loc[h.index[va], "hourly_pred"] = m.predict(h.iloc[va][self.hourly_features])
                self._log(f"C2 hourly model fold {k + 1}/{gkf.n_splits}")
            self.hourly_model = self._fit_hourly(h)
            self._log("C2 hourly model trained on all training stations")

        hagg = self._hourly_aggregates(h) if len(h) else None
        d = self._daily_features(daily, stations, hagg)
        d, n_drop = self._clean_target(d)
        self._log(f"target cleaning: {n_drop} suspicious days removed, {len(d)} kept")

        self.daily_features = self._daily_feature_list(d)
        ds = lgb.Dataset(d[self.daily_features], d[DAILY_TARGET])
        self.daily_model = lgb.train(self.DAILY_PARAMS, ds, self.DAILY_ROUNDS)
        self._log(f"daily model trained on {len(self.daily_features)} features "
                  f"in {time.time() - t0:.0f} s")
        return self

    def predict_frame(self, test_dir):
        """Predictions for every station/day of test_dir: station_id, date_j, dh."""
        stations, daily, hourly = _read_dir(test_dir)
        h = self._prepare_hourly(hourly, stations) if len(hourly) else pd.DataFrame()
        if self.hourly_disaggregation and self.hourly_model is not None and len(h):
            h["hourly_pred"] = self.hourly_model.predict(h[self.hourly_features])
        hagg = self._hourly_aggregates(h) if len(h) else None
        d = self._daily_features(daily, stations, hagg)
        d = d[d["date_j"].isin(daily["date_j"].unique())]  # rows actually present in the files
        for c in self.daily_features:
            if c not in d:
                d[c] = np.nan
        d["dh"] = np.clip(self.daily_model.predict(d[self.daily_features]), 0, 24)
        return d[["station_id", "date_j", "dh"]].reset_index(drop=True)

    def predict(self, test_dir):
        """Kaggle format: id = <station_id>_<YYYY-MM-DD>, dh."""
        p = self.predict_frame(test_dir)
        p["id"] = p["station_id"] + "_" + p["date_j"].dt.strftime("%Y-%m-%d")
        return p[["id", "dh"]]
