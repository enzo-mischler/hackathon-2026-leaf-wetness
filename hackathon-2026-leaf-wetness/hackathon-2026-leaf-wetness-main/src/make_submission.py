"""
Train on data/train, predict data/test, write a Kaggle submission aligned on sample_submission.csv.

    python src/make_submission.py --data data --out submissions/full.csv
    python src/make_submission.py --data data --out submissions/no_c1.csv --no-leaf_water_balance
"""
import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from model import Model  # noqa: E402

CONTRIBS = ["leaf_water_balance", "hourly_disaggregation", "adaptive_rh_saturation"]

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data")
ap.add_argument("--out", default="submissions/submission.csv")
for c in CONTRIBS:
    ap.add_argument(f"--no-{c}", dest=c, action="store_false")
a = ap.parse_args()

m = Model(**{c: getattr(a, c) for c in CONTRIBS}).fit(os.path.join(a.data, "train"))
p = m.predict(os.path.join(a.data, "test"))

sample = pd.read_csv(os.path.join(a.data, "sample_submission.csv"))
sub = sample[["id"]].merge(p, on="id", how="left")
missing = sub["dh"].isna().sum()
if missing:
    print(f"WARNING: {missing} rows without prediction, filled with the median")
    sub["dh"] = sub["dh"].fillna(p["dh"].median())
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
sub.to_csv(a.out, index=False)
print(f"wrote {a.out}: {len(sub)} rows, mean dh {sub['dh'].mean():.2f} h")
