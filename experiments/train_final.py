"""Trains one configuration on all the training stations and writes the submission (nothing is submitted).

    python experiments/train_final.py NAME '{"simulated_sensor": true, ...}'      -> submissions/NAME.csv
"""
import json, os, sys, time
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
from model import Model  # noqa: E402

name, params = sys.argv[1], json.loads(sys.argv[2])
train, test = os.environ.get("TRAIN", f"{ROOT}/data/train"), os.environ.get("TEST", f"{ROOT}/data/test")
t = time.time()
m = Model(**params).fit(train)
print(f"fit {time.time() - t:.0f} s, {m.n_discarded_} days discarded, {m.n_train_} kept", flush=True)
p = m.predict(test)
p["id"] = p.station_id + "_" + p.date
assert p.dh.between(0, 24).all() and p.id.is_unique
p[["id", "dh"]].to_csv(f"{ROOT}/submissions/{name}.csv", index=False)
print(f"total {time.time() - t:.0f} s, {len(p)} predictions, mean {p.dh.mean():.3f}", flush=True)
