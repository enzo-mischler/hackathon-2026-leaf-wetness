"""Reading of the distributed data and feature engineering (daily table and hourly table).

Everything here only uses the input variables: nothing is learned from the data, so the same
functions are applied to the training folder and to the test folder.
"""
import glob
import os

import numpy as np
import pandas as pd

HOURLY_INPUTS = ["i5", "par_h", "rg", "rr", "t", "u", "u8", "u9", "vt", "vx"]
# plausible ranges: the hourly data are not filtered by INRAE, values outside become missing
HOURLY_RANGE = {"t": (-35, 50), "i5": (-35, 60), "u": (0, 100), "rr": (0, 100), "rg": (0, 450),
                "par_h": (0, 400), "vx": (0, 50), "vt": (0, 60), "u8": (0, 1), "u9": (0, 1)}
NIGHT = np.r_[0:7, 21:24]   # hours 1-7 and 22-24
DAY = np.r_[7:21]


# ----------------------------------------------------------------------------- reading

def read_stations(folder):
    return pd.read_csv(os.path.join(folder, "stations.csv"), dtype={"station_id": str})


def _read_folder(folder, sub):
    files = sorted(glob.glob(os.path.join(folder, sub, "*.csv")))
    return pd.concat([pd.read_csv(f, dtype={"station_id": str}) for f in files], ignore_index=True)


def read_daily(folder):
    d = _read_folder(folder, "daily")
    d["date"] = pd.to_datetime(d.date_j)
    return d.sort_values(["station_id", "date"]).reset_index(drop=True)


def read_hourly(folder):
    return _read_folder(folder, "hourly")


# ----------------------------------------------------------------------------- small helpers

def _shift(a, k):
    """out[i] = a[i - k] (k > 0: past value, k < 0: future value)."""
    out = np.full(a.shape, np.nan, dtype=np.float32)
    if k > 0:
        out[k:] = a[:-k]
    elif k < 0:
        out[:k] = a[-k:]
    else:
        out[:] = a
    return out


def _past_sum(a, w):
    """Sum over the w last values, current one included (missing counted as 0)."""
    c = np.cumsum(np.nan_to_num(a, nan=0.0), dtype=np.float64)
    out = c.copy()
    out[w:] = c[w:] - c[:-w]
    return out.astype(np.float32)


def _next_sum(a, w):
    """Sum over the w next values, current one excluded."""
    return _shift(_past_sum(a[::-1], w)[::-1], -1)


def _since(mask, cap=72):
    """Number of steps since the last True (cap if none)."""
    n = len(mask)
    idx = np.where(mask, np.arange(n), -10 ** 6)
    return np.minimum(np.arange(n) - np.maximum.accumulate(idx), cap).astype(np.float32)


def _run_length(mask):
    """Length of the current run of True ending at each position."""
    n = len(mask)
    idx = np.where(~mask, np.arange(n), -1)
    return (np.arange(n) - np.maximum.accumulate(idx)).astype(np.float32)


def _dew_point(t, u):
    g = np.log(np.clip(u, 1, 100) / 100.0) + 17.625 * t / (243.04 + t)
    return 243.04 * g / (17.625 - g)


def _max_run(m):
    """Longest run of True along axis 1 of a (days, 24) boolean matrix."""
    run = np.zeros(m.shape[0], dtype=np.float32)
    best = np.zeros(m.shape[0], dtype=np.float32)
    for j in range(m.shape[1]):
        run = (run + 1) * m[:, j]
        best = np.maximum(best, run)
    return best


# ----------------------------------------------------------------------------- hourly features

def _station_hourly(h, lat=None, lon=None, alt=None):
    """Hourly features of one station, on a complete hourly timeline (missing hours are NaN)."""
    d = pd.to_datetime(h.date_j)
    d0 = d.min()
    n_days = (d.max() - d0).days + 1
    pos = ((d - d0).dt.days.values * 24 + h.heure.values - 1).astype(np.int64)
    n = n_days * 24

    def series(col):
        a = np.full(n, np.nan, dtype=np.float32)
        a[pos] = h[col].values
        if col in HOURLY_RANGE:
            lo, hi = HOURLY_RANGE[col]
            a[(a < lo) | (a > hi)] = np.nan
        return a

    v = {c: series(c) for c in HOURLY_INPUTS}
    u, t, rr, rg, vx = v["u"], v["t"], v["rr"], v["rg"], v["vx"]
    f = dict(v)
    f["td"] = _dew_point(t, u).astype(np.float32)
    f["dpd"] = t - f["td"]                                  # dew-point depression
    f["t_i5"] = t - v["i5"]
    rain = np.nan_to_num(rr) > 0
    for k in (1, 2, 3, 6):
        f[f"u_m{k}"], f[f"u_p{k}"] = _shift(u, k), _shift(u, -k)
    for k in (1, 3):
        f[f"dpd_m{k}"], f[f"dpd_p{k}"] = _shift(f["dpd"], k), _shift(f["dpd"], -k)
    for k in (1, 2):
        f[f"rr_m{k}"], f[f"rr_p{k}"] = _shift(rr, k), _shift(rr, -k)
        f[f"rg_m{k}"], f[f"rg_p{k}"] = _shift(rg, k), _shift(rg, -k)
    for w in (3, 6, 12, 24):
        f[f"rr_past{w}"] = _past_sum(rr, w)
    f["rr_next3"] = _next_sum(rr, 3)
    f["since_rain"] = _since(rain)
    f["until_rain"] = _since(rain[::-1])[::-1]
    f["u_past3"] = _past_sum(u, 3) / 3
    f["u_past6"] = _past_sum(u, 6) / 6
    f["u_next3"] = _next_sum(u, 3) / 3
    f["u9_past6"] = _past_sum(v["u9"], 6)
    f["rg_past3"] = _past_sum(rg, 3)
    f["rg_next3"] = _next_sum(rg, 3)
    f["dt1"] = t - _shift(t, 1)
    f["du1"] = u - _shift(u, 1)
    f["vx_m1"] = _shift(vx, 1)
    f["vx_past3"] = _past_sum(vx, 3) / 3
    f["run_u90"] = np.minimum(_run_length(np.nan_to_num(u) >= 90), 24)
    f["run_dry"] = np.minimum(_run_length(~((np.nan_to_num(u) >= 85) | rain)), 48)
    hour = np.tile(np.arange(1, 25, dtype=np.float32), n_days)
    doy = np.repeat((d0 + pd.to_timedelta(np.arange(n_days), "D")).dayofyear.values, 24)
    if lat is not None:
        f.update(_physical(v, f["td"], hour, doy, lat, lon, alt))
    f["hour"] = hour
    f["doy_sin"] = np.sin(2 * np.pi * doy / 365.25).astype(np.float32)
    f["doy_cos"] = np.cos(2 * np.pi * doy / 365.25).astype(np.float32)

    target = np.full(n, np.nan, dtype=np.float32)
    if "h" in h:
        target[pos] = h.h.values
        target[(target < 0) | (target > 1)] = np.nan
    present = np.zeros(n, dtype=bool)
    present[pos] = True
    dates = np.repeat((d0 + pd.to_timedelta(np.arange(n_days), "D")).values, 24)
    out = pd.DataFrame(f)
    out.insert(0, "h", target)
    out.insert(0, "date", dates)
    return out[present].reset_index(drop=True)


PHYSICAL = ["kt_h", "kt_prev", "kt_next", "rn_est", "le_pm", "i5_td", "i5_td_m1", "i5_td_p1", "i5_td_min6"]


def _physical(v, td, hour, doy, lat, lon, alt):
    """Variables taken from the physical models of leaf wetness (hours are UTC).

    i5_td   dew-point depression at the height of the wetness sensor (unsheltered temperature)
    kt_*    hourly clearness index (global radiation / extraterrestrial radiation); at night, the
            last and the next daytime values stand for the cloudiness
    rn_est  net radiation estimated from global radiation, temperature, humidity and clearness
    le_pm   Penman-Monteith latent heat flux of a wet surface (negative: condensation, i.e. dew)
    """
    t, u, rg = v["t"], v["u"], v["rg"]
    lat_r = np.radians(lat)
    decl = 0.409 * np.sin(2 * np.pi * doy / 365 - 1.39)
    dr = 1 + 0.033 * np.cos(2 * np.pi * doy / 365)
    omega = np.radians(15 * ((hour - 0.5) + lon / 15 - 12))
    cosz = np.sin(lat_r) * np.sin(decl) + np.cos(lat_r) * np.cos(decl) * np.cos(omega)
    ra = 1367 * dr * np.clip(cosz, 0, None)                     # W/m2
    rg_w = rg * 2.778                                           # J/cm2 per hour -> W/m2
    with np.errstate(all="ignore"):
        kt = np.where(cosz > 0.17, np.clip(rg_w / np.maximum(ra, 1), 0, 1.2), np.nan)
        kt_s = pd.Series(kt)
        kt_prev, kt_next = kt_s.ffill(limit=18).values, kt_s.bfill(limit=18).values
        es = 0.6108 * np.exp(17.27 * t / (t + 237.3))           # kPa
        ea = es * np.clip(u, 1, 100) / 100
        cloud = np.clip(np.nan_to_num(np.where(np.isfinite(kt), kt, kt_prev), nan=0.5) / 0.75, 0.3, 1.0)
        ln = -5.67e-8 * (t + 273.16) ** 4 * (0.34 - 0.14 * np.sqrt(np.clip(ea, 0.01, None))) * (1.35 * cloud - 0.35)
        rn = 0.77 * np.nan_to_num(rg_w) + ln
        gamma = 0.000665 * 101.3 * ((293 - 0.0065 * alt) / 293) ** 5.26
        slope = 4098 * es / (t + 237.3) ** 2
        wind = np.clip(np.nan_to_num(v["vt"] / 3.6, nan=1.5), 0.2, None) * 0.6
        le = (slope * rn + 1.2 * 1013 * (es - ea) * 10 * wind / 120.0) / (slope + gamma)
        i5_td = v["i5"] - td
        out = {"kt_h": kt, "kt_prev": kt_prev, "kt_next": kt_next, "rn_est": rn, "le_pm": le, "i5_td": i5_td,
               "i5_td_m1": _shift(i5_td, 1), "i5_td_p1": _shift(i5_td, -1),
               "i5_td_min6": pd.Series(i5_td).rolling(6, min_periods=1).min().values}
    return {k: np.asarray(a, dtype=np.float32) for k, a in out.items()}


def hourly_table(hourly, stations=None):
    """Hourly feature table: one row per station and hour, columns station_id, date, h + features.

    With the station table, the physical variables (PHYSICAL) are added.
    """
    parts = []
    st = None if stations is None else stations.set_index("station_id")
    for sid, h in hourly.groupby("station_id", sort=True):
        if st is not None and sid in st.index:
            p = _station_hourly(h, float(st.latitude[sid]), float(st.longitude[sid]), float(st.altitude[sid]))
        else:
            p = _station_hourly(h)
        p.insert(0, "station_id", sid)
        parts.append(p)
    return pd.concat(parts, ignore_index=True)


HOURLY_FEATURES_EXCLUDED = ("station_id", "date", "h")


def hourly_feature_names(ht):
    return [c for c in ht.columns if c not in HOURLY_FEATURES_EXCLUDED]


# ----------------------------------------------------------------------------- daily features

def daily_from_hourly(ht):
    """Daily aggregates of the hourly inputs: one row per station and day."""
    ht = ht.sort_values(["station_id", "date", "hour"])
    key = ht[["station_id", "date"]].drop_duplicates().reset_index(drop=True)
    full = key.merge(pd.DataFrame({"hour": np.arange(1, 25, dtype=np.float32)}), how="cross")
    cols = ["u", "t", "rr", "rg", "vx", "dpd", "u9", "t_i5", "since_rain", "run_dry"]
    full = full.merge(ht[["station_id", "date", "hour"] + cols], on=["station_id", "date", "hour"], how="left")
    m = {c: full[c].values.reshape(-1, 24).astype(np.float32) for c in cols}
    u, rr, dpd, vx, rg = m["u"], m["rr"], m["dpd"], m["vx"], m["rg"]
    u0, rr0 = np.nan_to_num(u), np.nan_to_num(rr)
    rain = rr0 > 0
    f = {}
    with np.errstate(all="ignore"):
        import warnings
        warnings.simplefilter("ignore", RuntimeWarning)
        for th in (70, 80, 85, 90, 95, 98):
            f[f"hu_ge{th}"] = (u0 >= th).sum(1)
        f["hu_night_mean"], f["hu_day_mean"] = np.nanmean(u[:, NIGHT], 1), np.nanmean(u[:, DAY], 1)
        f["hu_night_min"] = np.nanmin(u[:, NIGHT], 1)
        f["hu_run90"] = _max_run(u0 >= 90)
        f["hu_run80"] = _max_run(u0 >= 80)
        for th in (0.5, 1, 2, 3, 5):
            f[f"hdpd_lt{th}"] = (dpd < th).sum(1)
        f["hdpd_min"], f["hdpd_mean"] = np.nanmin(dpd, 1), np.nanmean(dpd, 1)
        f["hdpd_night_mean"] = np.nanmean(dpd[:, NIGHT], 1)
        f["hrr_hours"] = rain.sum(1)
        f["hrr_hours_night"], f["hrr_hours_day"] = rain[:, NIGHT].sum(1), rain[:, DAY].sum(1)
        f["hrr_max"] = np.nanmax(rr, 1)
        f["hrr_first"] = np.where(rain.any(1), rain.argmax(1), 24)
        f["hrr_last"] = np.where(rain.any(1), 23 - rain[:, ::-1].argmax(1), -1)
        f["hwet_proxy"] = ((u0 >= 90) | rain).sum(1)
        f["hwet_proxy87"] = ((u0 >= 87) | (m["since_rain"] <= 2)).sum(1)
        f["hwet_run"] = _max_run((u0 >= 87) | rain)
        f["hsince_le3"], f["hsince_le6"] = (m["since_rain"] <= 3).sum(1), (m["since_rain"] <= 6).sum(1)
        f["hdry_run_end"] = m["run_dry"][:, -1]
        f["hvx_night_mean"], f["hvx_mean"] = np.nanmean(vx[:, NIGHT], 1), np.nanmean(vx, 1)
        f["hcalm_humid"] = ((vx < 1.5) & (u0 >= 85)).sum(1)
        f["hrg_morning"] = np.nansum(rg[:, 6:11], 1)
        f["hrg_hours"] = (np.nan_to_num(rg) > 5).sum(1)
        f["ht_i5_night"] = np.nanmean(m["t_i5"][:, NIGHT], 1)
        f["hu9_night"], f["hu9_day"] = np.nansum(m["u9"][:, NIGHT], 1), np.nansum(m["u9"][:, DAY], 1)
        f["hu_valid"] = np.isfinite(u).sum(1)
        for j in range(24):
            f[f"hu_h{j + 1:02d}"] = u[:, j]
        for j in range(0, 24, 3):                      # 3-hourly rain and dew-point depression
            f[f"hrr_b{j // 3}"] = rr0[:, j:j + 3].sum(1)
            f[f"hdpd_b{j // 3}"] = np.nanmean(dpd[:, j:j + 3], 1)
    out = pd.DataFrame({k: np.asarray(a, dtype=np.float32) for k, a in f.items()})
    return pd.concat([key, out], axis=1)


def _day_length(lat, doy):
    decl = 0.409 * np.sin(2 * np.pi * doy / 365.25 - 1.39)
    x = np.clip(-np.tan(np.radians(lat)) * np.tan(decl), -1, 1)
    return 24 / np.pi * np.arccos(x)


LAGGED = ["rr", "u9", "um", "tm", "rg", "hwet_proxy", "hu_night_mean", "hrr_hours"]


def daily_table(daily, stations, hourly_feats=None):
    """Daily table: distributed daily inputs, station description, calendar, hourly aggregates, lags."""
    d = daily.copy()
    if "date" not in d:
        d["date"] = pd.to_datetime(d.date_j)
    d = d.merge(stations[["station_id", "altitude", "longitude", "latitude"]], on="station_id", how="left")
    if hourly_feats is not None:
        d = d.merge(hourly_feats, on=["station_id", "date"], how="left")
    d = d.sort_values(["station_id", "date"]).reset_index(drop=True)
    doy = d.date.dt.dayofyear.values
    d["doy_sin"], d["doy_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    d["day_length"] = _day_length(d.latitude.values, doy)
    d["dtr"] = d.tx - d.tn
    d["td_m"] = _dew_point(d.tm.values, d.um.values)
    d["tn_td"] = d.tn - d.td_m

    # lags, leads and rolling sums on a complete daily calendar (a gap gives missing values)
    lagged = [c for c in LAGGED if c in d]
    parts = []
    for sid, g in d.groupby("station_id", sort=False):
        cal = pd.date_range(g.date.min(), g.date.max(), freq="D")
        x = g.set_index("date")[lagged].reindex(cal)
        add = {}
        for c in lagged:
            add[f"{c}_lag1"], add[f"{c}_lead1"] = x[c].shift(1), x[c].shift(-1)
        add["rr_sum3"] = x.rr.rolling(3, min_periods=2).sum().shift(1)
        add["rr_sum7"] = x.rr.rolling(7, min_periods=4).sum().shift(1)
        add["rr_sum30"] = x.rr.rolling(30, min_periods=15).sum().shift(1)
        add["um_mean7"] = x.um.rolling(7, min_periods=4).mean().shift(1)
        add["rg_mean7"] = x.rg.rolling(7, min_periods=4).mean().shift(1)
        parts.append(pd.DataFrame(add, index=cal).loc[g.date.values].assign(station_id=sid).reset_index(names="date"))
    d = d.merge(pd.concat(parts, ignore_index=True), on=["station_id", "date"], how="left")
    return d


# approximate points of the coast of mainland France (latitude, longitude), every 30 to 60 km
COAST = [(51.05, 2.37), (50.73, 1.6), (50.2, 1.55), (49.93, 1.08), (49.76, 0.36), (49.5, 0.1), (49.35, -0.4), (49.37, -1.1), (49.65, -1.6),
         (49.2, -1.6), (48.83, -1.6), (48.65, -2.0), (48.55, -2.7), (48.83, -3.2), (48.72, -4), (48.6, -4.6), (48.35, -4.7), (48.1, -4.4),
         (47.86, -4.15), (47.8, -3.8), (47.7, -3.35), (47.55, -2.9), (47.28, -2.4), (47.1, -2.1), (46.7, -1.95), (46.45, -1.7), (46.15, -1.2),
         (45.8, -1.2), (45.5, -1.15), (45, -1.2), (44.65, -1.25), (44.2, -1.3), (43.7, -1.43), (43.4, -1.67), (42.5, 3.1), (42.75, 3.04),
         (43.0, 3.06), (43.18, 3.2), (43.31, 3.56), (43.4, 3.7), (43.5, 3.9), (43.53, 4.1), (43.45, 4.4), (43.35, 4.8), (43.3, 5.3),
         (43.1, 5.9), (43.25, 6.6), (43.55, 7.0), (43.75, 7.4), (42.28, 9.56)]


def sea_distance(lat, lon):
    """Distance to the nearest point of COAST (km); the overseas stations are all near the sea."""
    la, lo = np.radians(np.asarray(lat, float))[:, None], np.radians(np.asarray(lon, float))[:, None]
    a, o = np.radians(np.array(COAST)).T
    h = np.sin((la - a) / 2) ** 2 + np.cos(la) * np.cos(a) * np.sin((lo - o) / 2) ** 2
    return np.where(np.asarray(lon, float) < -10, 5, 12742 * np.arcsin(np.sqrt(h)).min(1)).astype(np.float32)


def sensor_features(ht, stations):
    """Hourly variables related to the purity of the water on a resistive sensor: distance to the sea,
    number of hours and amount of rain since the beginning of the rain event, rain of the last 7 days."""
    st = stations.set_index("station_id")
    sea = pd.Series(sea_distance(st.latitude, st.longitude), st.index)
    rr = ht.rr.fillna(0)
    event = ((rr <= 0) | (ht.station_id != ht.station_id.shift())).cumsum()
    return ht.assign(sea=ht.station_id.map(sea).astype(np.float32),
                     rain_run=(rr > 0).groupby(event).cumsum().astype(np.float32),
                     rain_event=rr.groupby(event).cumsum().astype(np.float32),
                     rain_7d=rr.groupby(ht.station_id).transform(lambda x: x.rolling(168, min_periods=1).sum()).astype(np.float32))


def simulated_sensor(ht, stations):
    """Simulation of a resistive sensor, hour by hour. The current depends on a water film (rain and
    condensation, minus evaporation, le_pm) and on the ions on the sensor: dry deposition, higher near
    the sea, and ions of the rain, purer as the event goes on; the rain also rinses the sensor. Ice
    hardly conducts. The constants are orders of magnitude, they were not fitted."""
    sea = pd.Series(sea_distance(stations.latitude, stations.longitude), stations.station_id.values)
    parts = []
    for sid, g in ht.groupby("station_id", sort=False):
        rr, le = g.rr.fillna(0).values, g.le_pm.fillna(0).values * 3600 / 2.45e6       # mm/h, negative: dew
        temp = g.i5.fillna(g.t).fillna(10).values
        salt = np.exp(-float(sea.get(sid, 200)) / 60)
        ion, film = np.zeros(len(g)), np.zeros(len(g))
        q, w, event = 0.5, 0.0, 0.0
        for k in range(len(g)):
            event = event + rr[k] if rr[k] > 0 else 0.0
            q += 0.004 * (0.3 + 3 * salt) + rr[k] * 0.15 * (0.15 + 2 * salt) / (1 + event / 2) ** 0.5
            q *= np.exp(-0.5 * rr[k])
            w = min(w + rr[k] + max(-le[k], 0), 0.4)
            ion[k], film[k] = q, w
            w = max(w - max(le[k], 0), 0)
        current = ion * film * np.clip(1 + 0.02 * (temp - 25), 0.2, None) * \
            np.where(temp < 0, np.exp(np.maximum(temp, -6)), 1)
        parts.append(pd.DataFrame({"sim_ion": ion, "sim_film": film, "sim_current": np.log(current + 1e-4)},
                                  index=g.index, dtype=np.float32))
    return ht.join(pd.concat(parts))


SENSOR_PARAMETERS = ("dry", "dsalt", "scale", "rion", "rsalt", "dec", "rinse", "cap", "dew", "wind", "evap")


def _sensor_sets(n=95, seed=0):
    """Random settings of the simulated sensor, in wide ranges around the constants of simulated_sensor."""
    rng = np.random.RandomState(seed)
    log = lambda a, b: np.exp(rng.uniform(np.log(a), np.log(b), n + 1))
    P = dict(dry=log(.0003, .006), dsalt=log(.5, 12), scale=log(20, 150), rion=log(.03, .6), rsalt=log(.1, 2.5),
             dec=rng.uniform(0, 1.2, n + 1), rinse=log(.05, 2), cap=log(.1, 1), dew=log(.3, 3),
             wind=rng.uniform(0, 1.5, n + 1), evap=log(.3, 2))
    return pd.DataFrame(P).iloc[1:].reset_index(drop=True)


def _simulate(ht, stations, sets):
    """Same equations as simulated_sensor, with free constants and an effect of the wind on the dry
    deposition. All the stations and all the settings at once. Yields (ion, film, log current) per setting."""
    sea = pd.Series(sea_distance(stations.latitude, stations.longitude), stations.station_id.values)
    rows = [g.index.values for _, g in ht.groupby("station_id", sort=False)]
    D = np.array([sea.get(ht.station_id.iloc[r[0]], 200) for r in rows], np.float32)

    def wide(v, fill):
        a = np.full((max(map(len, rows)), len(rows)), fill, np.float32)
        for j, r in enumerate(rows):
            a[:len(r), j] = v[r]
        return a

    rr, le = wide(ht.rr.fillna(0).values, 0), wide(ht.le_pm.fillna(0).values * 3600 / 2.45e6, 0)
    temp, wind = wide(ht.i5.fillna(ht.t).fillna(10).values, 10), wide(ht.vx.fillna(3).values, 3)
    P = {k: sets[k].values.astype(np.float32)[:, None] for k in SENSOR_PARAMETERS}
    salt = np.exp(-D[None] / P["scale"])
    q, w = np.full(salt.shape, 0.5, np.float32), np.zeros(salt.shape, np.float32)
    event = np.zeros(len(rows), np.float32)
    ion, film = np.empty((len(rr),) + salt.shape, np.float32), np.empty((len(rr),) + salt.shape, np.float32)
    for k in range(len(rr)):
        r, e = rr[k], le[k]
        event = np.where(r > 0, event + r, 0)
        q = (q + P["dry"] * (1 + P["dsalt"] * salt) * (wind[k] / 3) ** P["wind"]
             + r * P["rion"] * (1 + P["rsalt"] * salt) / (1 + event / 2) ** P["dec"]) * np.exp(-P["rinse"] * r)
        w = np.minimum(w + r + P["dew"] * np.maximum(-e, 0), P["cap"])
        ion[k], film[k] = q, w
        w = np.maximum(w - P["evap"] * np.maximum(e, 0), 0)
    frost = np.clip(1 + 0.02 * (temp - 25), 0.2, None) * np.where(temp < 0, np.exp(np.maximum(temp, -6)), 1)
    for m in range(len(sets)):
        out = np.empty((3, len(ht)), np.float32)
        for j, r in enumerate(rows):
            n = len(r)
            i, f = ion[:n, m, j], film[:n, m, j]
            out[:, r] = i, f, np.log(i * f * frost[:n, j] + 1e-4)
        yield out


def calibrate_sensor(ht, stations):
    """Setting of the simulated sensor whose current best predicts the measured wet fraction on the humid
    hours of the training stations (cross-entropy of a 25-class histogram, station by station left out)."""
    use = np.isfinite(ht.h.values) & ((ht.rr.fillna(0) >= 0.2) | (ht.u >= 90)).values \
        & ~ht.station_id.str.startswith("97").values
    if (use & (ht.date >= "2018").values).any():
        use &= (ht.date >= "2018").values
    use &= np.random.RandomState(1).rand(len(ht)) < 0.3
    sets = _sensor_sets()
    y, s = ht.h.values[use], pd.factorize(ht.station_id.values[use])[0]
    if len(y) < 1000 or s.max() < 1:
        return sets.iloc[0].to_dict()
    score = []
    for a in range(0, len(sets), 8):
        for _, _, g in _simulate(ht, stations, sets.iloc[a:a + 8]):
            x = g[use]
            b = np.searchsorted(np.quantile(x, np.linspace(0, 1, 26)[1:-1]), x)
            C = np.zeros((s.max() + 1, 25, 2))
            np.add.at(C, (s, b, 0), y)
            np.add.at(C, (s, b, 1), 1 - y)
            p = (C.sum(0) - C + 1) / ((C.sum(0) - C).sum(2, keepdims=True) + 2)
            score.append((-(C * np.log(p)).sum((1, 2)) / C.sum((1, 2))).mean())
    return sets.iloc[int(np.argmin(score))].to_dict()


def calibrated_sensor(ht, stations, setting):
    """Second simulated sensor, with the constants returned by calibrate_sensor."""
    out = next(_simulate(ht, stations, pd.DataFrame([setting])))
    return ht.join(pd.DataFrame(out.T, index=ht.index, columns=["cal_ion", "cal_film", "cal_current"]))


NOT_FEATURES = ("station_id", "date", "date_j", "dh", "name")


def daily_feature_names(table):
    return [c for c in table.columns if c not in NOT_FEATURES]


def station_context(d):
    """State of the station around each day, from the inputs and the hourly predictions only.

    cx_: predicted wet hours of the neighbouring days, and gap between the day and its month;
    hx_: level reached by the humidity sensor of the station over a year (each sensor has its own
    ceiling), and gap between the day and that ceiling.
    """
    keys, out = ["station_id", "date"], []
    near = ["p_sum", "q_sum", "p_n50", "q_night"]
    for sid, g in d.groupby("station_id", sort=False):
        s = g.set_index("date")
        cal = pd.date_range(s.index.min(), s.index.max(), freq="D")
        s = s[near + ["hu_ge90", "um", "ux", "un", "rr", "hdpd_min"]].reindex(cal)
        f = {}
        for c in near:
            f[f"cx_{c}_lag1"], f[f"cx_{c}_lead1"] = s[c].shift(1), s[c].shift(-1)
        for c in ("p_sum", "q_sum", "hu_ge90", "um"):
            m = s[c].rolling(31, center=True, min_periods=10).mean()
            f[f"cx_{c}_m31"], f[f"cx_{c}_d31"] = m, s[c] - m
        y = s.rolling(365, center=True, min_periods=60)
        f["hx_ux95"], f["hx_ux50"], f["hx_un05"] = y.ux.quantile(.95), y.ux.quantile(.5), y.un.quantile(.05)
        f["hx_um50"], f["hx_dpd05"] = y.um.quantile(.5), y.hdpd_min.quantile(.05)
        f["hx_um_rel"], f["hx_ux_rel"] = s.um - f["hx_ux95"], s.ux - f["hx_ux95"]
        f["hx_rain"] = s.ux.where(s.rr > 5).rolling(365, center=True, min_periods=8).median()      # on rainy days
        f = pd.DataFrame(f)[s.index.isin(g.date)]
        out.append(f.assign(station_id=sid).rename_axis("date").reset_index())
    return d.merge(pd.concat(out), on=keys, how="left")
