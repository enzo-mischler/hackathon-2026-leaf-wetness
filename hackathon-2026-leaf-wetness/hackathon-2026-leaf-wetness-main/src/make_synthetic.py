"""Synthetic data in the Kaggle format, only to check that the code runs end to end."""
import os
import sys

import numpy as np
import pandas as pd

out = sys.argv[1] if len(sys.argv) > 1 else "data_synth"
N_TRAIN = int(sys.argv[2]) if len(sys.argv) > 2 else 8
TRAIN_YEARS = list(range(2016, 2016 + int(sys.argv[3]))) if len(sys.argv) > 3 else [2021, 2022]
rng = np.random.RandomState(0)


def station(sid, lat, years, with_target):
    ts = pd.date_range(f"{years[0]}-01-01 01:00", f"{years[-1] + 1}-01-01 00:00", freq="h")
    ts = ts[ts.year.isin(years) | ((ts.hour == 0) & (ts - pd.Timedelta(hours=1)).year.isin(years))]
    n = len(ts)
    doy, hod = ts.dayofyear.values, ts.hour.values
    t = 12 - (lat - 45) + 8 * np.sin(2 * np.pi * (doy - 110) / 365) + 5 * np.sin(2 * np.pi * (hod - 9) / 24) + rng.randn(n)
    u = np.clip(75 - 15 * np.sin(2 * np.pi * (hod - 9) / 24) + 10 * rng.randn(n), 20, 97)
    rr = np.where(rng.rand(n) < 0.06, rng.exponential(1.5, n), 0.0)
    rg = np.clip(300 * np.sin(np.pi * (hod - 6) / 12), 0, None) * (0.5 + 0.5 * rng.rand(n))
    vt = np.abs(8 + 4 * rng.randn(n))
    i5 = t - np.where(rg == 0, 2 * rng.rand(n), -1)
    h = ((u > 90) | (rr > 0) | ((i5 < t - 1.5) & (u > 85))).astype(float)
    hr = pd.Series(ts.hour).replace(0, 24).values
    date_j = (ts - pd.to_timedelta(hr, unit="h")).normalize()
    H = pd.DataFrame({"station_id": sid, "date_j": date_j.strftime("%Y-%m-%d"), "heure": hr,
                      "t": t.round(1), "u": u.round(0), "u8": 0.0, "u9": (u > 90).astype(float),
                      "rr": rr.round(1), "rg": rg.round(0), "par_h": (rg * 0.48).round(0),
                      "vx": (vt / 3.6 * 1.5).round(1), "vt": vt.round(1), "i5": i5.round(1),
                      "h": h if with_target else np.nan})
    H = H.drop(index=rng.choice(n, n // 200, replace=False))  # missing hours
    D = H.assign(dt=pd.to_datetime(H["date_j"])).groupby("date_j").agg(
        tm=("t", "mean"), tn=("t", "min"), tx=("t", "max"), um=("u", "mean"), un=("u", "min"),
        ux=("u", "max"), u9=("u9", "sum"), rr=("rr", "sum"), rg=("rg", "sum"), vx=("vx", "max"),
        i5n=("i5", "min"), i5x=("i5", "max"), i5m=("i5", "mean"), dh=("h", "sum")).reset_index()
    D["v"] = 2.0
    D["i1n"] = D["i5n"] - 0.5
    D["station_id"] = sid
    if not with_target:
        D["dh"] = np.nan
    return D.round(2), H


def write(d, stations, years, with_target):
    os.makedirs(f"{d}/daily", exist_ok=True)
    os.makedirs(f"{d}/hourly", exist_ok=True)
    pd.DataFrame(stations, columns=["station_id", "name", "altitude", "longitude", "latitude"]).to_csv(
        f"{d}/stations.csv", index=False)
    for sid, _, _, _, lat in stations:
        D, H = station(sid, lat, years, with_target)
        D.to_csv(f"{d}/daily/{sid}.csv", index=False)
        H.to_csv(f"{d}/hourly/{sid}.csv", index=False)


train_st = [(str(10000000 + i), f"S{i}", 100 * i, 2 + i * 0.3, 43 + (i % 10) * 0.6) for i in range(N_TRAIN)]
test_st = [(str(20000000 + i), f"T{i}", 150 * i, 1 + i, 44 + i) for i in range(2)]
write(f"{out}/train", train_st, TRAIN_YEARS, True)
write(f"{out}/test", train_st + test_st, [2024], False)
ids = [f"{s[0]}_{d:%Y-%m-%d}" for s in test_st for d in pd.date_range("2024-01-01", "2024-12-31")]
pd.DataFrame({"id": ids, "dh": 7.0}).to_csv(f"{out}/sample_submission.csv", index=False)
print("synthetic data written to", out)
