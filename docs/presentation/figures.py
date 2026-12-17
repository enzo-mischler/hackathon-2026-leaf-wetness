"""Figures du diaporama. Contour de la France : github.com/gregoiredavid/france-geojson (IGN, licence ouverte)."""
import json, os
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..", ".."); OUT = os.path.join(HERE, "figures")
T = "/System/Library/Fonts/Supplemental/STIXTwoText.ttf"
fam = "STIXGeneral"
if os.path.exists(T): fm.fontManager.addfont(T); fam = "STIX Two Text"
INK, GREY, LIGHT, BLUE, ORANGE, PALE = "#16181d", "#6b7178", "#e2e5ea", "#1f5fd0", "#d9601a", "#b5c9ee"
plt.rcParams.update({"font.family": fam, "mathtext.fontset": "stix", "font.size": 15, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.edgecolor": "#9aa0a8", "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .8, "savefig.dpi": 220, "axes.axisbelow": True})
fr = lambda x, n=2: f"{x:.{n}f}".replace(".", ",")
def save(f, n): f.savefig(os.path.join(OUT, n + ".png"), facecolor="white"); plt.close(f)
def metro(o): return o[~o.station_id.str.startswith("97")].copy()
def cv(n): o = metro(pd.read_csv(f"{ROOT}/submissions/{n}.csv", dtype={"station_id": str})); o["y"] = o.date.str[:4].astype(int); return o
def mae(o): return o.groupby("station_id").err.mean().mean()

# 1. carte
g = json.load(open(f"{HERE}/france.geojson")); g = g["features"][0]["geometry"] if "features" in g else g["geometry"]
polys = g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]
tr = metro(pd.read_csv(f"{ROOT}/data/train/stations.csv", dtype={"station_id": str})); al = pd.read_csv(f"{ROOT}/data/test/stations.csv", dtype={"station_id": str})
sub = pd.read_csv(f"{ROOT}/data/sample_submission.csv", dtype=str).id.str[:8].unique(); te = al[al.station_id.isin(sub)]
assert len(te) == 14 and not set(te.station_id) & set(tr.station_id); print("stations", len(tr), len(te))
f, a = plt.subplots(figsize=(5.6, 5.6))
for p in polys: r = np.array(p[0]); a.fill(r[:, 0], r[:, 1], fc="#f4f5f7", ec="#b4b9c1", lw=.8)
a.scatter(tr.longitude, tr.latitude, s=62, c=BLUE, ec="white", lw=.8, label=f"Apprentissage ({len(tr)} en métropole)", zorder=3)
a.scatter(te.longitude, te.latitude, s=88, c=ORANGE, marker="^", ec="white", lw=.8, label="Test (14), jamais vues", zorder=4)
a.set_aspect(1 / np.cos(np.radians(46.5))); a.axis("off"); a.legend(loc="upper center", bbox_to_anchor=(.5, .04), ncol=2, frameon=False, fontsize=13, handletextpad=.1, columnspacing=1)
f.subplots_adjust(0, .07, 1, 1); save(f, "carte")

# 2. cycle horaire, jours sans pluie / jours de pluie
h = metro(pd.read_parquet(f"{ROOT}/data/cache/train_hourly.parquet", columns=["station_id", "date", "hour", "h", "rr"])); h = h[h.date.dt.year >= 2019]
s = h.groupby(["station_id", "date"]).rr.transform("sum"); c = h.assign(r=s >= 1).dropna(subset=["h"]); dry = c[s.loc[c.index] == 0].groupby("hour").h.mean(); wet = c[c.r].groupby("hour").h.mean()
print("jours secs %.1f h, pluie %.1f h" % (dry.sum(), wet.sum()))
f, a = plt.subplots(figsize=(6.9, 4.3))
for v, col, l in ((wet, BLUE, "Jours de pluie\n(1 mm et plus)"), (dry, ORANGE, "Jours sans pluie :\nla rosée")):
    a.plot(v.index, v * 100, color=col, lw=2.6); a.text(24.4, v.iloc[-1] * 100, l, color=INK, va="center", fontsize=14)
a.set_xlim(1, 24); a.set_ylim(0, 75); a.set_xticks([1, 6, 12, 18, 24]); a.set_xlabel("Heure de la journée (UTC)"); a.set_ylabel("Part du temps mouillé (%)"); a.grid(axis="y", color=LIGHT, lw=.8)
f.subplots_adjust(.11, .16, .74, .97); save(f, "cycle_horaire")

# 3. panne de capteur (Naizin)
o = cv("cv_v3"); n = o[o.station_id == "56144001"].copy(); n["m"] = pd.to_datetime(n.date).dt.to_period("M").dt.to_timestamp()
m = n.groupby("m")[["truth", "dh"]].mean(); m = m.reindex(pd.date_range(m.index.min(), m.index.max(), freq="MS")); m = m[m.index < "2020-01-01"]; dead = m[m.truth < .3]; print("Naizin mois à zéro", len(dead), dead.index.min(), dead.index.max())
f, a = plt.subplots(figsize=(6.9, 4.3))
a.plot(m.index, m.dh, color=ORANGE, lw=2.4); a.plot(m.index, m.truth, color=BLUE, lw=2.4); a.set_ylim(0, None); a.set_ylabel("Humectation moyenne (h/jour)"); a.grid(axis="y", color=LIGHT, lw=.8)
a.lines[0].set_label("Attendu d'après les autres stations"); a.lines[1].set_label("Mesuré"); a.legend(loc="lower center", bbox_to_anchor=(.5, .99), ncol=2, frameon=False, fontsize=14); a.set_yticks([0, 5, 10, 15])
a.text(dead.index[len(dead) // 2], .7, f"0 h pendant {len(dead)} mois", ha="center", fontsize=14, bbox=dict(fc="white", ec="none", pad=1.5))
f.subplots_adjust(.11, .1, .98, .9); save(f, "panne_capteur")

# 4. progression
y0 = pd.read_parquet(f"{ROOT}/data/cache/train_daily.parquet", columns=["station_id", "date", "dh", "u9"]); y0 = metro(y0[y0.dh.notna()]); y0["y"] = y0.date.dt.year
def base(p): z = y0.assign(err=(y0.dh - p).abs()); return mae(z), mae(z[z.y >= 2021])
# médiane et règle : valeurs du rapport (médiane apprise sans les stations validées) ; v4 à v6 : second découpage
R = [("Toujours la médiane", 5.71, 5.81), ("Heures à plus de 90 % d'humidité", 4.06, 3.54), ("Modèle du kit", 3.47, 3.06)]
for l, n in (("v1 : étage horaire à arbres", "cv_full"), ("v2 : + réseau de neurones", "cv_v2"), ("v3 : + physique, années récentes", "cv_v3") ): o = cv(n); R.append((l, mae(o), mae(o[o.y >= 2021])))
R += [("v4 : + mélange de trois modèles", 2.907, 2.356), ("v5 : + capteur simulé", 2.898, 2.333), ("v6 : + contexte de la station", 2.878, 2.311)]
for r in R: print(r)
f, a = plt.subplots(figsize=(11.4, 4.5)); yy = np.arange(len(R))[::-1]
for k, (l, al_, rc) in zip(yy, R):
    a.plot([rc, al_], [k, k], color=LIGHT, lw=3, zorder=1); a.scatter(al_, k, s=95, fc="white", ec=GREY, lw=1.8, zorder=3); a.scatter(rc, k, s=110, c=BLUE, zorder=3)
    lo = rc <= al_; a.text(rc + (-.09 if lo else .09), k, fr(rc), ha="right" if lo else "left", va="center", color=BLUE, fontsize=16); a.text(al_ + (.09 if lo else -.09), k, fr(al_), ha="left" if lo else "right", va="center", color=GREY, fontsize=15)
a.set_yticks(yy, [r[0] for r in R], fontsize=16); a.tick_params(axis="y", length=0); a.spines["left"].set_visible(False); a.set_xlim(1.9, 6.2); a.set_ylim(-.6, len(R) - .4); a.xaxis.set_major_formatter(lambda x, _: f"{x:g}".replace(".", ",")); a.set_xlabel("MAE de validation (h/jour), stations jamais vues"); a.grid(axis="x", color=LIGHT, lw=.8)
a.scatter([], [], s=110, c=BLUE, label="2021–2025, proches du test"); a.scatter([], [], s=95, fc="white", ec=GREY, lw=1.8, label="Toutes les années"); a.legend(loc="lower right", frameon=False, fontsize=14)
f.subplots_adjust(.3, .16, .99, .99); save(f, "progression")

# 5. erreur par année, v4
o = cv("cv_v4"); e = o.groupby("y").apply(mae, include_groups=False); z = (o.truth == 0) & (o.dh >= 6); print("v4 zéros suspects %.1f %% des jours, %.1f %% de l'erreur" % (100 * z.mean(), 100 * o.err[z].sum() / o.err.sum()))
r = o[o.y >= 2021]; zr = (r.truth == 0) & (r.dh >= 6); print("2021+ : %.1f %%, %.1f %%" % (100 * zr.mean(), 100 * r.err[zr].sum() / r.err.sum())); print(e.round(2).to_dict())
f, a = plt.subplots(figsize=(6.9, 4.3)); xs = [str(y) for y in range(2015, 2026)]; v = [e.get(y, np.nan) for y in range(2015, 2026)]
a.bar(xs, np.nan_to_num(v), width=.68, color=[PALE if int(x) < 2019 else BLUE for x in xs])
for i, q in enumerate(v): a.text(i, (q if q == q else 0) + .07, fr(q, 1) if q == q else "test", ha="center", fontsize=13.5, color=INK if q == q else GREY)
a.set_ylim(0, 4.6); a.set_ylabel("MAE de la v4 (h/jour)"); a.tick_params(axis="x", length=0, labelsize=13); a.grid(axis="y", color=LIGHT, lw=.8); f.subplots_adjust(.1, .09, .99, .98); save(f, "erreur_par_annee")

# 6. trois journées (même sélection que la note explicative)
K = ["station_id", "date"]; D = [("49249001", "2021-08-22", "Nuit de rosée"), ("12232002", "2025-10-23", "Journée pluvieuse"), ("78646005", "2025-12-13", "Capteur resté à zéro")]
p = pd.read_parquet(f"{ROOT}/data/cache/train_pfeats.parquet").set_index(K); q = pd.read_parquet(f"{ROOT}/data/cache/train_nnfeats.parquet").set_index(K); H = h.set_index(K).sort_index(); hh = [f"{i:02d}" for i in range(1, 25)]
f, ax = plt.subplots(1, 3, figsize=(11.8, 4.1), sharey=True)
for a, (sid, d, t) in zip(ax, D):
    k = (sid, pd.Timestamp(d)); w = H.loc[k].sort_values("hour"); x = np.arange(1, 25)
    a.fill_between(x, w.h, step="mid", color="#d3d6db", lw=0, label="Mesure du capteur"); P = p.loc[k, ["p_h" + i for i in hh]].values.astype(float); Q = q.loc[k, ["q_h" + i for i in hh]].values.astype(float)
    a.plot(x, P, color=BLUE, lw=2.4, label="Arbres horaires"); a.plot(x, Q, color=ORANGE, lw=2.4, label="Réseau de neurones"); a.set_title(f"{t}\nmesure {fr(w.h.sum(),1)} h, arbres {fr(P.sum(),1)} h, réseau {fr(Q.sum(),1)} h", fontsize=13)
    a.set_xlim(1, 24); a.set_ylim(0, 1.03); a.set_xticks([1, 6, 12, 18, 24]); a.set_yticks([0, .5, 1], ["0", "0,5", "1"]); a.set_xlabel("Heure (UTC)"); a.grid(axis="y", color=LIGHT, lw=.8)
ax[0].set_ylabel("Part de l'heure mouillée"); f.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False, fontsize=14); f.subplots_adjust(.07, .26, .99, .86, wspace=.12); save(f, "trois_journees")
print("jours d'apprentissage", pd.read_parquet(f"{ROOT}/data/cache/train_daily.parquet", columns=["dh"]).dh.notna().sum())
