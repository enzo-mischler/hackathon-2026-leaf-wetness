"""Collect the numbers of the report from the cross-validation outputs.

Reads submissions/logs/*.log (written by scripts/cv.py and run.py) and submissions/cv_*.csv,
writes docs/report/numbers.tex (LaTeX macros) and docs/report/results.json (for make_figures.py).

Usage
-----
    python scripts/report_numbers.py
"""
import importlib.util
import json
import os
import re
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
from model import _station_folds  # noqa: E402

LOGS = os.path.join(ROOT, "submissions", "logs")
# Full: final model (cv_v4). Vtwo: two hourly models stacked (cv_v2). NoNeural: the same without the
# neural hourly model (cv_full, v1). The other ablations were run on v1: they are compared with NoNeural.
RUNS = {"Full": "cv_v4", "Vtwo": "cv_v2", "NoNeural": "cv_full", "None": "cv_none", "NoStacking": "cv_no_stacking",
        "NoCleaning": "cv_no_cleaning", "NoFeatures": "cv_no_hourly_features"}


def read_log(name):
    path = os.path.join(LOGS, name + ".log")
    return open(path).read() if os.path.exists(path) else ""


def mainland_mae(log):
    m = re.search(r"mean of mainland stations\s*:\s*([\d.]+) h\s*\(min ([\d.]+), max ([\d.]+)\)", log)
    return tuple(float(x) for x in m.groups()) if m else None


def kit_baseline():
    """Baseline of the code kit and constant prediction, in the same station folds as scripts/cv.py."""
    spec = importlib.util.spec_from_file_location(
        "kit", os.path.join(ROOT, "data", "code_kit", "team_template", "model.py"))
    kit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(kit)
    d = kit.read_daily(os.path.join(ROOT, "data", "train"))
    d = d[d.dh.notna()].reset_index(drop=True)
    X, y = kit.Model()._features(d), d.dh.values
    f = _station_folds(d.station_id.values, 5, 1)
    p, c = np.zeros(len(d)), np.zeros(len(d))
    for i in range(5):
        m = HistGradientBoostingRegressor(loss="absolute_error", random_state=0).fit(X[f != i], y[f != i])
        p[f == i] = np.clip(m.predict(X[f == i]), 0, 24)
        c[f == i] = np.median(y[f != i])
    main = ~d.station_id.str.startswith("97").values
    sid = d.station_id.values[main]
    recent = pd.to_datetime(d.date_j).dt.year.values[main] >= 2021

    def per(e):
        e = pd.Series(e[main])
        return e.groupby(sid).mean().mean(), e[recent].groupby(sid[recent]).mean().mean()

    rule = np.clip(d.u9.fillna(0).values, 0, 24)        # hours with relative humidity >= 90 %
    return per(np.abs(p - y)), per(np.abs(c - y)), per(np.abs(rule - y)), len(d)


def by_period(name):
    """MAE (mean of the mainland stations) on all the years and on 2021-2025, from the CSV of a run."""
    o = pd.read_csv(os.path.join(ROOT, "submissions", name + ".csv"), dtype={"station_id": str})
    o = o[~o.station_id.str.startswith("97")]
    recent = o[o.date.str[:4].astype(int) >= 2021]
    return tuple(round(x.groupby("station_id").err.mean().mean(), 3) for x in (o, recent))


def main():
    kits, consts, rules, n_days = kit_baseline()
    kit, const, rule = kits[0], consts[0], rules[0]
    macros = {"maeKit": f"{kit:.2f}", "maeMedian": f"{const:.2f}", "maeRule": f"{rule:.2f}",
              "maeKitRecent": f"{kits[1]:.2f}", "maeMedianRecent": f"{consts[1]:.2f}",
              "maeRuleRecent": f"{rules[1]:.2f}", "maeFullRecent": f"{by_period(RUNS['Full'])[1]:.2f}"}
    scores, missing = {}, []
    for key, name in RUNS.items():
        r = mainland_mae(read_log(name))
        if r is None:
            missing.append(name)
            macros["mae" + key] = "--"
        else:
            scores[key] = r[0]
            macros["mae" + key] = f"{r[0]:.2f}"
    full_log = read_log(RUNS["Full"])
    full = mainland_mae(full_log)
    macros["maeMin"], macros["maeMax"] = (f"{full[1]:.1f}", f"{full[2]:.1f}") if full else ("--", "--")
    m = re.search(r"MAE, all station-days\s*:\s*([\d.]+)", full_log)
    macros["maeFullAll"] = m.group(1)[:4] if m else "--"
    disc = [int(x) for x in re.findall(r"(\d+) training days discarded", full_log)]
    macros["discardedPct"] = f"{100 * sum(disc) / (n_days * (len(disc) - 1)):.0f}" if len(disc) > 1 else "--"
    m = re.search(r"fit : (\d+) s", read_log("final_fit_v4"))
    macros["fitMinutes"] = f"{int(m.group(1)) / 60:.0f}" if m else "--"
    if not m:
        missing.append("final_fit_v4")

    oof_path = os.path.join(ROOT, "submissions", RUNS["Full"] + ".csv")
    if os.path.exists(oof_path) and full:
        o = pd.read_csv(oof_path, dtype={"station_id": str})
        dead = (o.truth == 0) & (o.dh >= 6)
        macros["zeroDaysPct"] = f"{100 * dead.mean():.1f}"
        macros["zeroErrPct"] = f"{100 * o.err[dead].sum() / o.err.sum():.0f}"
    else:
        macros["zeroDaysPct"], macros["zeroErrPct"] = "--", "--"

    ok = "NoNeural" in scores and "Vtwo" in scores
    macros["diffNoNeural"] = f"{scores['NoNeural'] - scores['Vtwo']:+.2f}" if ok else ""
    for key in ("NoStacking", "NoFeatures", "NoCleaning", "None"):
        ok = key in scores and "NoNeural" in scores
        macros["diff" + key] = f"{scores[key] - scores['NoNeural']:+.2f}" if ok else ""
    years = dict(re.findall(r"(\d{4}): ([\d.]+)", full_log.split("MAE by year")[-1])) if "MAE by year" in full_log else {}
    old = [float(v) for y, v in years.items() if int(y) <= 2018]
    new = [float(v) for y, v in years.items() if int(y) >= 2019]
    macros["maeOldYears"] = f"{np.mean(old):.1f}" if old else "--"
    macros["maeRecentYears"] = f"{np.mean(new):.1f}" if new else "--"
    note = ("Numbers shown as -- are not available yet (runs still missing: "
            + ", ".join(missing).replace("_", r"\_") + ").") if missing else ""
    macros["draftnote"] = note

    out = os.path.join(ROOT, "docs", "report")
    with open(os.path.join(out, "numbers.tex"), "w") as f:
        f.write("% Written by scripts/report_numbers.py from the cross-validation logs. Do not edit by hand.\n")
        for k, v in macros.items():
            f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    versions = [["Baseline of the code kit", *(round(float(x), 4) for x in kits)]]
    for lab, name in (("v1: tree hourly model", "cv_full"), ("v2: + neural hourly model", "cv_v2"),
                      ("v3: + physics, recent years", "cv_v3"), ("v4: + blend (final)", "cv_v4")):
        versions.append([lab, *by_period(name)])
    json.dump({"versions": versions, "missing": missing}, open(os.path.join(out, "results.json"), "w"), indent=1)
    print(open(os.path.join(out, "numbers.tex")).read())


if __name__ == "__main__":
    main()
