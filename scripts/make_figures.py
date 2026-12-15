"""Figures of the report, from the cross-validation output and the result summary.

Usage
-----
    python scripts/make_figures.py --oof submissions/cv_v4.csv --results docs/report/results.json

--oof      out-of-fold predictions written by scripts/cv.py (station_id, date, dh, truth, err)
--results  JSON {"versions": [[label, mae, mae 2021-2025], ...]} : mean MAE over the mainland stations
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 8, "font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": INK2,
    "axes.edgecolor": GRID, "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "axes.titlesize": 8.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "legend.frameon": False, "savefig.bbox": "tight", "savefig.pad_inches": 0.03, "xtick.major.size": 0, "ytick.major.size": 0,
})


def fig_target(oof, out):
    fig, ax = plt.subplots(figsize=(3.3, 2.2))
    counts = np.histogram(np.clip(oof.truth, 0, 24), bins=np.arange(0, 25))[0] / len(oof) * 100
    ax.bar(np.arange(24) + 0.5, counts, width=0.82, color=BLUE)
    ax.set_xlabel("Measured daily leaf wetness duration (h)")
    ax.set_ylabel("Share of station-days (%)")
    ax.set_xticks(range(0, 25, 4))
    ax.grid(axis="x", visible=False)
    ax.annotate(f"{counts[0]:.0f}% of days\nbelow 1 h", (0.9, counts[0]), (4.5, counts[0] * 0.82),
                color=INK, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6), va="center")
    ax.annotate(f"{counts[23]:.0f}% of days\n23 h or more", (23.5, counts[23]), (15.5, counts[0] * 0.42),
                color=INK, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6), va="center")
    fig.savefig(out)
    plt.close(fig)


def fig_sensor(oof, out, station="56144001", name="Naizin (56)"):
    g = oof[oof.station_id == station].copy()
    g["month"] = pd.to_datetime(g.date).dt.to_period("M").dt.to_timestamp()
    m = g.groupby("month")[["truth", "dh"]].mean()
    m = m.reindex(pd.date_range(m.index.min(), m.index.max(), freq="MS"))
    m = m[m.index < "2020-01-01"]
    fig, ax = plt.subplots(figsize=(3.3, 2.2))
    ax.plot(m.index, m.dh, color=ORANGE, lw=1.6, label="Expected from the other stations")
    ax.plot(m.index, m.truth, color=BLUE, lw=1.6, label="Measured")
    ax.set_ylabel("Monthly mean wetness (h/day)")
    ax.set_ylim(0, None)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=7, handlelength=1.4,
              borderaxespad=0.2, columnspacing=1.2)
    dead = m.truth[(m.truth < 0.3)]
    if len(dead) > 6:
        ax.text(dead.index[len(dead) // 2], 0.6, f"reads 0 h for {len(dead)} months", ha="center",
                va="bottom", color=INK, fontsize=7,
                bbox=dict(facecolor="white", edgecolor="none", pad=1.2))
    fig.savefig(out)
    plt.close(fig)


def fig_versions(results, out):
    """Each version on two periods: all the years, and the years close to the test years."""
    rows = results["versions"]
    fig, ax = plt.subplots(figsize=(3.3, 2.2))
    y = np.arange(len(rows))[::-1]
    for yi, (_, every, recent) in zip(y, rows):
        ax.plot([recent, every], [yi, yi], color=GRID, lw=2.5, zorder=1)
        ax.text(recent - 0.06, yi, f"{recent:.2f}", ha="right", va="center", color=BLUE)
        ax.text(every + 0.06, yi, f"{every:.2f}", ha="left", va="center", color=INK2)
    ax.scatter([r[2] for r in rows], y, s=26, color=BLUE, zorder=3, label="2021-2025")
    ax.scatter([r[1] for r in rows], y, s=24, facecolor="white", edgecolor=INK2, zorder=3, label="All years")
    ax.set_yticks(y, [r[0] for r in rows])
    ax.tick_params(axis="y", colors=INK)
    ax.set_xlim(2.1, 3.8)
    ax.set_ylim(-0.5, len(rows) - 0.5)
    ax.set_xlabel("MAE on unseen mainland stations (h)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=7, handletextpad=0.2)
    fig.savefig(out)
    plt.close(fig)


def fig_stations(oof, out):
    main = oof[~oof.station_id.str.startswith("97")]
    per = main.groupby("station_id").err.mean().sort_values()
    fig, ax = plt.subplots(figsize=(3.3, 2.2))
    ax.bar(np.arange(len(per)), per.values, width=0.7, color=BLUE)
    ax.axhline(per.mean(), color=INK, lw=0.8, ls=(0, (4, 3)))
    ax.text(0, per.mean() + 0.08, f"mean {per.mean():.2f} h", color=INK, va="bottom")
    ax.set_xticks([])
    ax.set_xlabel(f"{len(per)} mainland stations, each held out once")
    ax.set_ylabel("MAE (h)")
    ax.grid(axis="x", visible=False)
    fig.savefig(out)
    plt.close(fig)


def fig_scatter(oof, out):
    main = oof[~oof.station_id.str.startswith("97")]
    fig, ax = plt.subplots(figsize=(3.3, 2.2))
    hb = ax.hist2d(main.dh, main.truth, bins=[48, 48], range=[[0, 24], [0, 24]], cmap="Blues",
                   norm=matplotlib.colors.LogNorm(vmin=1))
    ax.plot([0, 24], [0, 24], color=INK, lw=0.8, ls=(0, (4, 3)))
    ax.set_xlabel("Predicted (h)")
    ax.set_ylabel("Measured (h)")
    ax.set_xticks(range(0, 25, 6))
    ax.set_yticks(range(0, 25, 6))
    ax.grid(visible=False)
    cb = fig.colorbar(hb[3], ax=ax, pad=0.02)
    cb.set_label("Station-days", color=INK2)
    cb.outline.set_visible(False)
    fig.savefig(out)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--oof", default="submissions/cv_v4.csv")
    ap.add_argument("--results", default="docs/report/results.json")
    ap.add_argument("--out", default="docs/report/figures")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    oof = pd.read_csv(a.oof, dtype={"station_id": str})
    results = json.load(open(a.results))
    fig_target(oof, os.path.join(a.out, "target.pdf"))
    fig_sensor(oof, os.path.join(a.out, "sensor.pdf"))
    fig_versions(results, os.path.join(a.out, "versions.pdf"))
    fig_stations(oof, os.path.join(a.out, "stations.pdf"))
    fig_scatter(oof, os.path.join(a.out, "scatter.pdf"))


if __name__ == "__main__":
    main()
