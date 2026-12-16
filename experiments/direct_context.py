"""Direct daily network with more inputs (the rest of the model does not change).

gs: simulated sensor; gc: gs + humidity relative to the ceiling of the station's sensor;
gp: gc + hourly predictions of the trees and of the network over the 120 hours (stacking).
    BENCH=folder python experiments/direct_context.py gs gc gp       -> g_NAME.parquet
"""
import os, pickle, shutil, sys, time
names, quick = [a for a in sys.argv[1:] if a != "quick"], "quick" in sys.argv
sys.argv = ["x", "run", "sim"]
import numpy as np
import pandas as pd
import bench as B
import model as M
import neural

K, BASE = B.K, list(M.direct.CHANNELS)
MORE = {"gs": [], "gc": ["u_rel", "u_top"], "gp": ["u_rel", "u_top", "p_hat", "q_hat"]}


def channels(h, p, q):
    top = h.groupby(K).u.max().reset_index()
    out = []
    for sid, g in top.groupby("station_id"):
        s = g.set_index("date").u
        s = s.reindex(pd.date_range(s.index.min(), s.index.max(), freq="D"))
        out.append(s.rolling(365, center=True, min_periods=60).quantile(.95).rename("u_top").rename_axis("date").reset_index().assign(station_id=sid))
    h = h.assign(p_hat=p).merge(pd.concat(out), on=K, how="left")
    h["u_rel"] = h.u - h.u_top
    keys = h.groupby(K, sort=True).size().index.to_frame(index=False)          # same order as build_windows
    w = pd.DataFrame(q, columns=range(1, 25)).assign(**keys).melt(K, var_name="hour", value_name="q_hat")
    return h.merge(w.astype({"hour": h.hour.dtype}), on=K + ["hour"], how="left")


out = {n: [] for n in names}
for i, dtr, htr, dte, hte in B.tables():
    ref = pickle.load(open(B.path(i, "ref.pkl"), "rb"))
    z = {k: np.load(B.path(i, f"{k}_s0.npz")) for k in ("psim", "qsim")}
    htr, hte = channels(htr, z["psim"]["oof"], z["qsim"]["oof"]), channels(hte, z["psim"]["test"][0], z["qsim"]["test"][0])
    w, keep = ref["w"], ref["keep"]
    if quick:
        a = (dtr.date.dt.year == 2023).values
        dtr, w, keep = dtr[a].reset_index(drop=True), w[a], keep[a]
        htr, hte = htr[htr.date.dt.year == 2023].reset_index(drop=True), hte[hte.date.dt.year == 2023].reset_index(drop=True)
    print("missing", htr[["u_rel", "p_hat", "q_hat"]].isna().mean().round(3).to_dict(), flush=True)
    for n in names:
        t = time.time()
        M.direct.CHANNELS = BASE + MORE[n]
        m = M.Model(simulated_networks=True)
        m._fit_direct(htr, dtr, dtr.dh.values, w, keep)
        xn, _, keys = M.direct.build_windows(hte)
        np.save(os.path.join(m.direct_dir_, "X.npy"), xn); M.direct.run_worker("predict", m.direct_dir_)
        keys["g"] = np.load(os.path.join(m.direct_dir_, "pred.npy")); shutil.rmtree(m.direct_dir_)
        e = dte[K + ["dh"]].merge(keys, on=K, how="inner").dropna()
        out[n].append(e); print(f"fold {i} {n} {xn.shape}: {(e.g - e.dh).abs().mean():.4f} ({time.time() - t:.0f} s)", flush=True)
        if not quick:
            pd.concat(out[n]).to_parquet(os.path.join(B.OUT, f"g_{n}.parquet"))
    if quick:
        break
