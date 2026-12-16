"""Sequence model of the daily wetness duration (1D convolutions + bidirectional GRU).

For each station-day, the network reads 120 hours of inputs (two days before, the day, two days
after) and predicts the duration of the day directly, with the competition metric (absolute error)
as loss. The hourly wet fractions of the day are an auxiliary target. It is trained on fewer, rawer
variables than the trees, so its errors differ from theirs, which is what makes the average useful.

As in neural.py, the training runs in a separate process (LightGBM and PyTorch each bring their own
OpenMP runtime).

    python direct.py train <workdir>     reads X.npy, H.npy, y.npy, w.npy, conf.npy ; writes model.pt
    python direct.py predict <workdir>   reads X.npy and model.pt ; writes pred.npy
"""
import os
import subprocess
import sys

import numpy as np
import pandas as pd

from neural import SIMULATED, _device

CHANNELS = ["u", "t", "rr", "rg", "vx", "vt", "u8", "u9", "i5", "dpd", "t_i5",
            "i5_td", "kt_prev", "rn_est", "le_pm"]      # the last four need physical_features
HOURS, OFFSET, N_CLOCK = 120, 48, 5
EPOCHS, EMA_EPOCHS, BATCH, HIDDEN = 10, 3, 512, 128


# ----------------------------------------------------------------------------- data (no torch here)

def build_windows(ht):
    """120-hour windows, one per station-day of the hourly table.

    Returns X (n, 120, channels) in half precision, H (n, 24) with the hourly wet fraction (NaN if
    unknown), and the keys (station_id, date) of the n rows.
    """
    ch = [c for c in CHANNELS + SIMULATED if c in ht]
    nc = len(ch)
    Xs, Hs, keys = [], [], []
    for sid, g in ht.groupby("station_id", sort=True):
        d0 = g.date.min()
        nd = (g.date.max() - d0).days + 1
        pos = (g.date - d0).dt.days.values * 24 + g.hour.values.astype(int) - 1
        a = np.full((nd * 24, nc), np.nan, dtype=np.float32)
        a[pos] = g[ch].values
        a[:, ch.index("rr")] = np.log1p(np.clip(a[:, ch.index("rr")], 0, None))
        h = np.full(nd * 24, np.nan, dtype=np.float32)
        h[pos] = g.h.values
        days = d0 + pd.to_timedelta(np.arange(nd), "D")
        hod, doy = np.tile(np.arange(24), nd), np.repeat(days.day_of_year.values, 24)
        clock = np.stack([np.sin(2 * np.pi * hod / 24), np.cos(2 * np.pi * hod / 24),
                          np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25),
                          np.isnan(a[:, 0])], 1).astype(np.float32)
        f = np.concatenate([a, clock], 1)
        pad = np.zeros((OFFSET, f.shape[1]), np.float32)
        pad[:, :nc], pad[:, -1] = np.nan, 1
        f = np.concatenate([pad, f, pad])
        w = np.lib.stride_tricks.sliding_window_view(f, HOURS, axis=0)[::24].transpose(0, 2, 1)
        present = np.zeros(nd, bool)
        present[np.unique(pos // 24)] = True
        Xs.append(w[present].astype(np.float16))
        Hs.append(h.reshape(nd, 24)[present])
        keys.append(pd.DataFrame({"station_id": sid, "date": days[present]}))
    return np.concatenate(Xs), np.concatenate(Hs), pd.concat(keys, ignore_index=True)


def run_worker(mode, workdir):
    """Run this file as a separate process."""
    subprocess.run([sys.executable, os.path.abspath(__file__), mode, workdir], check=True)


# ----------------------------------------------------------------------------- worker (torch)

def _net(torch, channels):
    nn = torch.nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            h = HIDDEN
            self.inp = nn.Conv1d(channels, h, 5, padding=2)
            self.convs = nn.ModuleList([nn.Conv1d(h, h, 5, padding=2 * d, dilation=d) for d in (1, 2, 4, 8)])
            self.gru = nn.GRU(h, h, batch_first=True, bidirectional=True)
            self.hourly = nn.Linear(2 * h, 1)
            self.daily = nn.Sequential(nn.Linear(4 * h + 25, 128), nn.GELU(), nn.Dropout(0.2), nn.Linear(128, 1))
            self.act, self.drop = nn.GELU(), nn.Dropout(0.2)

        def forward(self, x):
            z = self.act(self.inp(x.transpose(1, 2)))
            for c in self.convs:
                z = z + self.drop(self.act(c(z)))
            z = self.gru(z.transpose(1, 2))[0][:, OFFSET:OFFSET + 24]      # the 24 hours of the day
            logit = self.hourly(z).squeeze(-1)
            p = torch.sigmoid(logit)
            s = p.sum(1, keepdim=True)
            # duration = sum of the hourly fractions + a learned correction
            return logit, s.squeeze(1) + 6 * self.daily(torch.cat([z.mean(1), z.amax(1), p, s / 24], 1)).squeeze(1)

    return Net()


def _batch(torch, X, ix, mu, sd, dev):
    nc = len(mu)
    a = X[ix].astype(np.float32)
    a[:, :, :nc] = np.clip((a[:, :, :nc] - mu) / sd, -8, 8)
    return torch.from_numpy(np.nan_to_num(a)).to(dev)


def _fit(torch, X, H, y, w, seed):
    """Train on the rows with a known duration y. Returns (net, mu, sd)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev, nc = _device(torch), X.shape[2] - N_CLOCK
    tr = np.where(np.isfinite(y))[0]
    flat = X[tr[::6], OFFSET:OFFSET + 24, :nc].astype(np.float32).reshape(-1, nc)
    mu, sd = np.nanmean(flat, 0), np.nanstd(flat, 0) + 1e-6
    net = _net(torch, X.shape[2]).to(dev)
    n = max(1, len(tr) // BATCH)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=EPOCHS * n)
    bce_fn = torch.nn.functional.binary_cross_entropy_with_logits
    ema = None
    for ep in range(EPOCHS):
        net.train()
        perm = np.random.permutation(tr)
        for j in range(n):
            ix = perm[j * BATCH:(j + 1) * BATCH]
            logit, p = net(_batch(torch, X, ix, mu, sd, dev))
            ww, yy = torch.from_numpy(w[ix]).to(dev), torch.from_numpy(y[ix]).to(dev)
            m = torch.from_numpy(np.isfinite(H[ix]).astype(np.float32)).to(dev)
            hh = torch.from_numpy(np.nan_to_num(H[ix])).to(dev)
            bce = (bce_fn(logit, hh, reduction="none") * m).sum(1) / m.sum(1).clamp(min=1)
            loss = (ww * ((p - yy).abs() / 4 + bce)).sum() / ww.sum()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            if ema is not None:                      # moving average of the weights, last epochs
                with torch.no_grad():
                    for k, v in net.state_dict().items():
                        ema[k].mul_(0.998).add_(v, alpha=0.002)
        if ep == EPOCHS - EMA_EPOCHS - 1:
            ema = {k: v.detach().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(ema)
    return net, mu, sd


def _predict(torch, net, mu, sd, X):
    dev = _device(torch)
    net.eval()
    with torch.no_grad():
        out = [net(_batch(torch, X, np.arange(i, min(i + 2048, len(X))), mu, sd, dev))[1].cpu().numpy()
               for i in range(0, len(X), 2048)]
    return np.clip(np.concatenate(out), 0, 24) if out else np.zeros(0, np.float32)


def _main(mode, workdir):
    import torch
    X = np.load(os.path.join(workdir, "X.npy"))
    if mode == "train":
        H, y, w = (np.load(os.path.join(workdir, f)) for f in ("H.npy", "y.npy", "w.npy"))
        seed, n_seeds = np.load(os.path.join(workdir, "conf.npy"))
        nets = []
        for s in range(int(n_seeds)):
            net, mu, sd = _fit(torch, X, H, y, w, int(seed) + s)
            nets.append({"state": {k: v.cpu() for k, v in net.state_dict().items()}, "mu": mu, "sd": sd})
            print(f"direct daily network: seed {s} done", flush=True)
        torch.save({"nets": nets, "channels": X.shape[2]}, os.path.join(workdir, "model.pt"))
    else:
        ck = torch.load(os.path.join(workdir, "model.pt"), weights_only=False)
        p = []
        for c in ck["nets"]:
            net = _net(torch, ck["channels"]).to(_device(torch))
            net.load_state_dict(c["state"])
            p.append(_predict(torch, net, c["mu"], c["sd"], X))
        np.save(os.path.join(workdir, "pred.npy"), np.mean(p, axis=0))


if __name__ == "__main__":
    _main(sys.argv[1], sys.argv[2])
