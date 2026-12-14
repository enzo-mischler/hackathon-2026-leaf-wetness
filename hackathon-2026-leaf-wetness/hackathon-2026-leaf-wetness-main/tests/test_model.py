"""Tests: physics sanity, no target leakage, flags, output format, gaps. Run: pytest -q tests/"""
import itertools
import os
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from model import Model, _simulate, PHYS_DEFAULT, dew_point  # noqa: E402

CONTRIBS = ["leaf_water_balance", "hourly_disaggregation", "adaptive_rh_saturation"]


@pytest.fixture(scope="session")
def data(tmp_path_factory):
    d = str(tmp_path_factory.mktemp("synth"))
    subprocess.run([sys.executable, os.path.join(ROOT, "src", "make_synthetic.py"), d, "5"],
                   check=True, capture_output=True)
    return d


# ---------------------------------------------------------------- physics
def sim(t, u, rr, rg, wind, i5, p=PHYS_DEFAULT):
    a = [np.asarray(x, float) for x in (t, u, rr, rg, wind, i5)]
    return _simulate(*a, np.asarray(p, float))


def test_dew_point_reference():
    assert abs(dew_point(20.0, 100.0) - 20.0) < 1e-6
    assert abs(dew_point(20.0, 50.0) - 9.26) < 0.05  # standard table value


def test_hot_dry_afternoon_stays_dry():
    n = 12
    wet, res = sim([30] * n, [30] * n, [0] * n, [250] * n, [3] * n, [32] * n)
    assert np.all(wet == 0) and np.all(res == 0)


def test_rain_wets_then_sun_dries():
    t = [15] * 3 + [25] * 10
    u = [95] * 3 + [40] * 10
    rr = [2, 2, 2] + [0] * 10
    rg = [0] * 3 + [300] * 10
    wet, res = sim(t, u, rr, rg, [2] * 13, t)
    assert wet[2] == 1.0
    assert wet[-1] == 0.0
    assert np.all(np.diff(res[3:]) <= 1e-12)  # reservoir only empties when it is dry and sunny


def test_radiative_cooling_creates_dew():
    n = 8  # clear calm night, 50 cm temperature 3 K below shelter, RH 90 %
    wet, res = sim([8] * n, [90] * n, [0] * n, [0] * n, [0.5] * n, [5] * n)
    assert res[-1] > 0 and wet[-1] > 0
    wet2, _ = sim([8] * n, [90] * n, [0] * n, [0] * n, [0.5] * n, [8] * n)  # no cooling
    assert wet2[-1] < wet[-1]


def test_gap_resets_reservoir():
    wet, res = sim([10, 10, np.nan, 10], [95, 95, np.nan, 60], [3, 0, 0, 0], [0, 0, 0, 200], [1] * 4, [10] * 4)
    assert np.isnan(wet[2]) and res[3] == 0


# ---------------------------------------------------------------- pipeline
@pytest.fixture(scope="session")
def fitted(data):
    return Model(verbose=False).fit(os.path.join(data, "train"))


def test_output_format(fitted, data):
    p = fitted.predict(os.path.join(data, "test"))
    sample = pd.read_csv(os.path.join(data, "sample_submission.csv"))
    assert list(p.columns) == ["id", "dh"]
    assert set(sample["id"]) <= set(p["id"])
    assert p["dh"].between(0, 24).all() and p["dh"].notna().all()
    assert not p["id"].duplicated().any()


def test_no_target_leakage(fitted, data, tmp_path):
    """Predictions must not change if the (normally empty) target columns of the test files are filled."""
    src = os.path.join(data, "test")
    dst = str(tmp_path / "test_leak")
    shutil.copytree(src, dst)
    rng = np.random.RandomState(1)
    for sub, col, hi in (("daily", "dh", 24), ("hourly", "h", 1)):
        for f in os.listdir(os.path.join(dst, sub)):
            x = pd.read_csv(os.path.join(dst, sub, f))
            x[col] = rng.uniform(0, hi, len(x))
            x.to_csv(os.path.join(dst, sub, f), index=False)
    a = fitted.predict(src).set_index("id")["dh"]
    b = fitted.predict(dst).set_index("id")["dh"]
    assert np.allclose(a, b.loc[a.index])


def test_test_station_independence(fitted, data, tmp_path):
    """A station's prediction does not depend on the other stations of the test directory."""
    src = os.path.join(data, "test")
    st = pd.read_csv(os.path.join(src, "stations.csv"), dtype={"station_id": str})
    keep = st["station_id"].iloc[-1]
    dst = tmp_path / "one"
    (dst / "daily").mkdir(parents=True)
    (dst / "hourly").mkdir()
    st[st["station_id"] == keep].to_csv(dst / "stations.csv", index=False)
    for sub in ("daily", "hourly"):
        shutil.copy(os.path.join(src, sub, f"{keep}.csv"), dst / sub / f"{keep}.csv")
    a = fitted.predict(src).set_index("id")["dh"]
    b = fitted.predict(str(dst)).set_index("id")["dh"]
    assert np.allclose(a.loc[b.index], b)


@pytest.mark.parametrize("flags", list(itertools.product([True, False], repeat=3)))
def test_all_flag_combinations(data, flags):
    cfg = dict(zip(CONTRIBS, flags))
    m = Model(**cfg, n_folds=2, verbose=False).fit(os.path.join(data, "train"))
    p = m.predict(os.path.join(data, "test"))
    assert p["dh"].between(0, 24).all() and len(p) > 0
    if not cfg["hourly_disaggregation"]:
        assert m.hourly_model is None
    assert any(f.startswith("phys_") for f in m.daily_features) == cfg["leaf_water_balance"]
    assert ("ux_sat" in m.daily_features) == cfg["adaptive_rh_saturation"]


def test_deterministic(data):
    a = Model(verbose=False, n_folds=2).fit(os.path.join(data, "train")).predict(os.path.join(data, "test"))
    b = Model(verbose=False, n_folds=2).fit(os.path.join(data, "train")).predict(os.path.join(data, "test"))
    assert np.allclose(a["dh"], b["dh"])


def test_target_cleaning():
    d = pd.DataFrame({"station_id": "s", "date_j": pd.date_range("2020-01-01", periods=20),
                      "dh": [5.0] * 5 + [0.0] * 8 + [3.0, 0.0, 4.0, 24.0, 6.0, 7.0, 8.0],
                      "rr": [0.0] * 14 + [12.0] + [0.0] * 5})
    c, n = Model._clean_target(d)
    assert n == 9  # 8 stuck days + 1 day at 0 h with 12 mm rain
    assert (c["dh"] == 24).sum() == 1  # an isolated 24 h day is kept
