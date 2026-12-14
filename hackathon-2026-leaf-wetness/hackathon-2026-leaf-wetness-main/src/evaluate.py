"""
Station-wise cross-validation and ablation study, on the TRAINING data only.

Each fold holds out whole stations (like the real test stations), so the score
estimates generalisation to stations without a sensor. Only training years and
training stations are used: nothing from the test stations or the test years.

Usage:
    python src/evaluate.py data/train                 # full model only
    python src/evaluate.py data/train --ablation      # full model + each contribution off + baseline
    python src/evaluate.py data/train --folds 4 --ablation --out results/ablation.csv
"""
import argparse
import os
import shutil
import sys
import tempfile

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from model import Model  # noqa: E402

CONTRIBS = ["leaf_water_balance", "hourly_disaggregation", "adaptive_rh_saturation"]


def make_subset(src, dst, ids):
    os.makedirs(os.path.join(dst, "daily"))
    os.makedirs(os.path.join(dst, "hourly"))
    st = pd.read_csv(os.path.join(src, "stations.csv"), dtype={"station_id": str})
    st[st["station_id"].isin(ids)].to_csv(os.path.join(dst, "stations.csv"), index=False)
    for sid in ids:
        for sub in ("daily", "hourly"):
            f = os.path.join(src, sub, f"{sid}.csv")
            if os.path.exists(f):
                os.symlink(os.path.abspath(f), os.path.join(dst, sub, f"{sid}.csv"))


def cv_score(train_dir, folds, cfg, seed=0):
    st = pd.read_csv(os.path.join(train_dir, "stations.csv"), dtype={"station_id": str})
    ids = st["station_id"].to_numpy()
    rng = np.random.RandomState(seed)
    rng.shuffle(ids)
    parts = np.array_split(ids, folds)
    rows = []
    for k, va in enumerate(parts):
        tr = np.setdiff1d(ids, va)
        tmp = tempfile.mkdtemp()
        try:
            make_subset(train_dir, os.path.join(tmp, "tr"), tr)
            make_subset(train_dir, os.path.join(tmp, "va"), va)
            m = Model(**cfg, verbose=False).fit(os.path.join(tmp, "tr"))
            p = m.predict_frame(os.path.join(tmp, "va"))
            truth = []
            for sid in va:
                d = pd.read_csv(os.path.join(train_dir, "daily", f"{sid}.csv"),
                                usecols=["date_j", "dh"])
                d["station_id"] = sid
                truth.append(d)
            truth = pd.concat(truth)
            truth["date_j"] = pd.to_datetime(truth["date_j"])
            j = truth.merge(p, on=["station_id", "date_j"], suffixes=("", "_pred")).dropna(subset=["dh"])
            j["err"] = (j["dh"] - j["dh_pred"]).abs()
            rows.append(j[["station_id", "err"]])
            print(f"  fold {k + 1}/{folds}: MAE {j['err'].mean():.3f} h", flush=True)
        finally:
            shutil.rmtree(tmp)
    e = pd.concat(rows)
    # mean over stations, closer to the Kaggle metric where every climate weighs the same
    return e["err"].mean(), e.groupby("station_id")["err"].mean().mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("train_dir")
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--ablation", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    configs = {"full": {c: True for c in CONTRIBS}}
    if a.ablation:
        for c in CONTRIBS:
            configs[f"without {c}"] = {x: x != c for x in CONTRIBS}
        configs["baseline (none)"] = {c: False for c in CONTRIBS}

    res = []
    for name, cfg in configs.items():
        print(f"== {name}", flush=True)
        mae, mae_st = cv_score(a.train_dir, a.folds, cfg)
        res.append({"config": name, "MAE_days": round(mae, 4), "MAE_station_mean": round(mae_st, 4)})
        print(f"   -> MAE {mae:.4f} h (station-averaged {mae_st:.4f} h)", flush=True)
    res = pd.DataFrame(res)
    full = res.loc[res["config"] == "full", "MAE_station_mean"].iloc[0]
    res["delta_vs_full"] = (res["MAE_station_mean"] - full).round(4)
    print(res.to_string(index=False))
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        res.to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
