"""Cross-validation of the model on the training stations, whole stations being held out.

It mimics the competition: the model is evaluated on stations it has never seen. Each fold calls
Model.fit_tables on the other stations only, so everything the model learns (hourly model,
label cleaning) is learned without the held-out stations. Labels are never cleaned for scoring.

Usage
-----
    python scripts/cv.py [--train data/train] [--folds 5] [--params '{"label_cleaning": false}']
                         [--out submissions/cv_oof.csv]
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import features as F  # noqa: E402
from model import Model, _station_folds  # noqa: E402

OVERSEAS_PREFIX = "97"   # the test stations are all in mainland France


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/train")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--params", default="{}")
    ap.add_argument("--hide-years", type=int, nargs="*", default=[],
                    help="years removed from the training of every fold, and the only ones evaluated: "
                         "unseen stations in unseen years, as in the competition")
    ap.add_argument("--out")
    a = ap.parse_args()
    params = json.loads(a.params)

    t0 = time.time()
    st = F.read_stations(a.train)
    ht = F.hourly_table(F.read_hourly(a.train), st if params.get("physical_features", True) else None)
    d = F.daily_table(F.read_daily(a.train), st, F.daily_from_hourly(ht))
    ht = Model(**params).add_sensor(ht, st)
    fold = _station_folds(d.station_id.values, a.folds, a.seed)
    hfold = ht.station_id.map(pd.Series(fold, index=d.station_id.values).groupby(level=0).first()).values
    print(f"tables built in {time.time() - t0:.0f} s ; params {params}", flush=True)

    parts = []
    for i in range(a.folds):
        t1 = time.time()
        m = Model(**params)
        m.stations_ = st      # coordinates only
        tr, htr = fold != i, hfold != i
        te, hte = fold == i, hfold == i
        if a.hide_years:
            y, hy = d.date.dt.year.isin(a.hide_years).values, ht.date.dt.year.isin(a.hide_years).values
            tr, htr, te, hte = tr & ~y, htr & ~hy, te & y, hte & hy
        m.fit_tables(d[tr], ht[htr].reset_index(drop=True))
        p = m.predict_tables(d[te], ht[hte].reset_index(drop=True))
        p["truth"] = d.dh.values[te]
        p = pd.concat([p, m.parts_], axis=1)      # predictions of each model of the final average
        parts.append(p)
        e = (p.dh - p.truth).abs()
        print(f"fold {i}: {p.station_id.nunique()} stations, MAE {e.mean():.3f} h, "
              f"{getattr(m, 'n_discarded_', 0)} training days discarded, {time.time() - t1:.0f} s", flush=True)

    p = pd.concat(parts, ignore_index=True).dropna(subset=["truth"])
    p["err"] = (p.dh - p.truth).abs()
    per = p.groupby("station_id").err.mean()
    main_ = per[~per.index.str.startswith(OVERSEAS_PREFIX)]
    pm = p[~p.station_id.str.startswith(OVERSEAS_PREFIX)]
    print(per.round(2).sort_values().to_string())
    print(f"MAE, all station-days            : {p.err.mean():.3f} h")
    print(f"MAE, mainland station-days       : {pm.err.mean():.3f} h")
    print(f"MAE, mean of mainland stations   : {main_.mean():.3f} h  (min {main_.min():.2f}, max {main_.max():.2f})")
    print("MAE by year (mainland)           : " +
          ", ".join(f"{y}: {v:.2f}" for y, v in pm.groupby(pm.date.str[:4]).err.mean().items()))
    recent = pm[pm.date.str[:4].astype(int) >= 2021]
    print(f"MAE, mainland stations, 2021+    : {recent.groupby('station_id').err.mean().mean():.3f} h")
    if a.out:
        p.to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
