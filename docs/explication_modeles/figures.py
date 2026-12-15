"""Figures de la note explicative. Lit data/cache (prédictions horaires hors échantillon) et submissions/cv_*.csv."""
import os
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")); HERE = os.path.dirname(os.path.abspath(__file__))
C = os.path.join(ROOT, "data", "cache"); S = os.path.join(ROOT, "submissions")
BLUE, ORANGE, INK, GRID = "#257de0", "#f47230", "#333333", "#e6e6e6"
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#999999", "pdf.fonttype": 42})

# 1. trois journées réelles : mesure, arbres, réseau
K = ["station_id", "date"]
p = pd.read_parquet(f"{C}/train_pfeats.parquet"); q = pd.read_parquet(f"{C}/train_nnfeats.parquet")
h = pd.read_parquet(f"{C}/train_hourly.parquet", columns=K + ["hour", "h", "rr"])
w = h.pivot_table(index=K, columns="hour", values="h"); w.columns = [f"y_h{int(c):02d}" for c in w.columns]
rr = h.groupby(K).rr.sum().rename("rain")
m = p.merge(q, on=K).merge(w.dropna().reset_index(), on=K).merge(rr.reset_index(), on=K)
hh = [f"{i:02d}" for i in range(1, 25)]
Y, P, Q = (m[[f"{c}_h{i}" for i in hh]].values for c in "ypq")
m["obs"], m["ps"], m["qs"] = Y.sum(1), P.sum(1), Q.sum(1)
m["e"] = (np.abs(Y - P).mean(1) + np.abs(Y - Q).mean(1)) / 2
yr = m.date.dt.year
metro = ~m.station_id.str.startswith("97") & (yr >= 2021)
def typical(mask):      # journée dont l'erreur horaire est la médiane du groupe : ni la meilleure, ni la pire
    g = m[mask & metro].sort_values("e"); return g.index[len(g) // 2]
days = [("Nuit de rosée, sans pluie", typical((m.rain == 0) & m.obs.between(7, 11) & (Y[:, 10:16].sum(1) == 0))),
        ("Journée pluvieuse", typical((m.rain > 8) & m.obs.between(12, 20))),
        ("Capteur à zéro toute la journée", typical((m.obs == 0) & (m.ps > 6) & (m.qs > 6)))]
fig, ax = plt.subplots(1, 3, figsize=(6.9, 2.4), sharey=True)
for a, (t, i) in zip(ax, days):
    x = np.arange(1, 25)
    a.fill_between(x, Y[i], step="mid", color="#d5d5d5", lw=0, label="Mesure du capteur")
    a.plot(x, P[i], color=BLUE, lw=1.8, label="Arbres horaires"); a.plot(x, Q[i], color=ORANGE, lw=1.8, label="Réseau de neurones")
    a.set_title(f"{t}\nmesure {m.obs[i]:.1f} h\narbres {m.ps[i]:.1f} h, réseau {m.qs[i]:.1f} h".replace(".", ","), fontsize=7.5, color=INK)
    a.set_xlim(1, 24); a.set_ylim(0, 1.03); a.set_yticks([0, .5, 1], ["0", "0,5", "1"]); a.set_xticks([1, 6, 12, 18, 24]); a.set_xlabel("Heure (UTC)"); a.grid(axis="y", color=GRID, lw=.6); a.set_axisbelow(True)
    print(t, m.station_id[i], m.date[i].date(), "pluie", round(float(m.rain[i]), 1))
ax[0].set_ylabel("Part de l'heure mouillée")
fig.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False, fontsize=8)
fig.tight_layout(rect=(0, .09, 1, 1)); fig.savefig(f"{HERE}/journees.pdf"); plt.close(fig)

# 2. les versions par période
runs = [("v1", "cv_full"), ("v2", "cv_v2"), ("v3 sans pondération", "cv_v3_no_weighting"), ("v3", "cv_v3"), ("v4", "cv_v4")]
res = {}
for n, f in runs:
    o = pd.read_csv(f"{S}/{f}.csv", dtype={"station_id": str}); o = o[~o.station_id.str.startswith("97")]; y = o.date.str[:4].astype(int)
    res[n] = [o[k].groupby("station_id").err.mean().mean() for k in (y > 0, y <= 2018, y >= 2021)]
    print(n, np.round(res[n], 3))
fig, ax = plt.subplots(1, 3, figsize=(6.9, 2.05), sharey=True)
for j, (a, t) in enumerate(zip(ax, ("Toutes les années", "2015–2018 (capteurs peu fiables)", "2021–2025 (proches du test)"))):
    v = [res[n][j] for n, _ in runs]; best = int(np.argmin(v))
    a.barh(range(len(v)), v, height=.62, color=[BLUE if i == best else "#b9cfe8" for i in range(len(v))])
    for i, x in enumerate(v): a.text(x + .05, i, f"{x:.2f}".replace(".", ","), va="center", fontsize=8, color=INK, fontweight="bold" if i == best else "normal")
    a.set_title(t, fontsize=8, color=INK); a.set_xlim(0, 4.3); a.set_xlabel("MAE (h/jour)"); a.tick_params(axis="y", length=0)
ax[0].set_yticks(range(len(runs)), [n for n, _ in runs]); ax[0].invert_yaxis()
fig.tight_layout(); fig.savefig(f"{HERE}/versions.pdf")
