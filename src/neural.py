"""Sequence model of the hourly wet fraction (1D convolutions + bidirectional GRU).

For each station-day, the network reads the hourly inputs of the previous day, the day and the next
day (72 hours) and predicts the wet fraction of the 24 hours of the day.

The training runs in a separate process (this file is also a command-line worker): LightGBM and
PyTorch each bring their own OpenMP runtime, and using both in one process can hang.

    python neural.py train <workdir>     reads X.npy, Y.npy, fold.npy ; writes oof.npy and model.pt
    python neural.py predict <workdir>   reads X.npy and model.pt ; writes pred.npy
"""
import os
import subprocess
import sys

import numpy as np
import pandas as pd

CHANNELS = ["u", "t", "rr", "rg", "vx", "vt", "u8", "u9", "i5", "dpd", "t_i5"]
SIMULATED = ["sim_ion", "sim_film", "sim_current"]      # read when present (features.simulated_sensor)
N_CLOCK = 5
NIGHT = list(range(7)) + [21, 22, 23]
EPOCHS, BATCH, HIDDEN = 8, 512, 96


# ----------------------------------------------------------------------------- data (no torch here)

def build_windows(ht):
    """72-hour windows, one per station-day present in the hourly table.

    Returns X (n, 72, channels), Y (n, 24) with the hourly wet fraction (NaN if unknown), and the
    keys (station_id, date) of the n rows.
    """
    ch = CHANNELS + [c for c in SIMULATED if c in ht]
    nc = len(ch)
    Xs, Ys, keys = [], [], []
    for sid, g in ht.groupby("station_id", sort=True):
        d0 = g.date.min()
        nd = (g.date.max() - d0).days + 1
        pos = (g.date - d0).dt.days.values * 24 + g.hour.values.astype(int) - 1
        a = np.full((nd * 24, nc), np.nan, dtype=np.float32)
        a[pos] = g[ch].values
        a[:, CHANNELS.index("rr")] = np.log1p(np.clip(a[:, CHANNELS.index("rr")], 0, None))
        y = np.full(nd * 24, np.nan, dtype=np.float32)
        y[pos] = g.h.values
        days = d0 + pd.to_timedelta(np.arange(nd), "D")
        hod, doy = np.tile(np.arange(24), nd), np.repeat(days.dayofyear.values, 24)
        clock = np.stack([np.sin(2 * np.pi * hod / 24), np.cos(2 * np.pi * hod / 24),
                          np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)], 1)
        missing = np.isnan(a[:, [0]])
        f = np.concatenate([a, clock.astype(np.float32), missing.astype(np.float32)], 1)
        pad = np.zeros((24, f.shape[1]), np.float32)
        pad[:, :nc], pad[:, -1] = np.nan, 1
        f = np.concatenate([pad, f, pad])
        w = np.lib.stride_tricks.sliding_window_view(f, 72, axis=0)[::24].transpose(0, 2, 1)
        present = np.zeros(nd, bool)
        present[np.unique(pos // 24)] = True
        Xs.append(w[present])
        Ys.append(y.reshape(nd, 24)[present])
        keys.append(pd.DataFrame({"station_id": sid, "date": days[present]}))
    return np.concatenate(Xs), np.concatenate(Ys), pd.concat(keys, ignore_index=True)


def daily_outputs(keys, p):
    """Daily variables built from the predicted hourly wet fractions p (n, 24)."""
    out = keys.reset_index(drop=True).copy()
    out["q_sum"], out["q_night"], out["q_max"] = p.sum(1), p[:, NIGHT].sum(1), p.max(1)
    out["q_n50"] = (p > 0.5).sum(1).astype(np.float32)
    for j in range(24):
        out[f"q_h{j + 1:02d}"] = p[:, j]
    return out


def run_worker(mode, workdir):
    """Run this file as a separate process."""
    subprocess.run([sys.executable, os.path.abspath(__file__), mode, workdir], check=True)


# ----------------------------------------------------------------------------- worker (torch)

def _device(torch):
    if torch.cuda.is_available():
        # Left alone, cuDNN reserves 13 GB for the dilated convolutions and picks an algorithm ten
        # times slower on a T4 (425 against 43 ms per step): time the algorithms, cap the memory.
        torch.backends.cudnn.benchmark = True
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, 4 * 2**30 / total))
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _net(torch, channels):
    nn = torch.nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = nn.Conv1d(channels, HIDDEN, 5, padding=2)
            self.convs = nn.ModuleList([nn.Conv1d(HIDDEN, HIDDEN, 5, padding=2 * d, dilation=d)
                                        for d in (1, 2, 4, 8)])
            self.gru = nn.GRU(HIDDEN, HIDDEN, batch_first=True, bidirectional=True)
            self.out = nn.Linear(2 * HIDDEN, 1)
            self.act, self.drop = nn.GELU(), nn.Dropout(0.1)

        def forward(self, x):
            z = self.act(self.inp(x.transpose(1, 2)))
            for c in self.convs:
                z = z + self.drop(self.act(c(z)))
            z, _ = self.gru(z.transpose(1, 2))
            return self.out(z).squeeze(-1)[:, 24:48]      # the 24 hours of the day

    return Net()


def _normalise(X, mu, sd):
    nc = len(mu)
    X = X.copy()
    X[:, :, :nc] = (X[:, :, :nc] - mu) / sd
    return np.nan_to_num(X, nan=0.0)


def _fit(torch, X, Y, seed, daily_loss=0.0):
    """Train on (X, Y); the normalisation is learned on X. Returns (net, mu, sd).

    daily_loss is the weight of the absolute error on the sum of the 24 hours (complete days only)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev, nc = _device(torch), X.shape[2] - N_CLOCK
    flat = X[:, :, :nc].reshape(-1, nc)
    mu, sd = np.nanmean(flat, 0), np.nanstd(flat, 0) + 1e-6
    keep = np.isfinite(Y).any(1)
    Xn, Y = _normalise(X[keep], mu, sd), Y[keep]
    xt = torch.from_numpy(Xn)
    yt = torch.from_numpy(np.nan_to_num(Y, nan=0.0))
    mt = torch.from_numpy(np.isfinite(Y).astype(np.float32))
    net = _net(torch, X.shape[2]).to(dev)
    steps = EPOCHS * (len(xt) // BATCH + 1)
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=steps)
    loss_fn = torch.nn.BCEWithLogitsLoss(reduction="none")
    for _ in range(EPOCHS):
        net.train()
        perm = torch.randperm(len(xt))
        for i in range(0, len(xt), BATCH):
            b = perm[i:i + BATCH]
            x, y, m = xt[b].to(dev), yt[b].to(dev), mt[b].to(dev)
            z = net(x)
            loss = (loss_fn(z, y) * m).sum() / m.sum().clamp(min=1)
            if daily_loss > 0:
                full = (m.sum(1) == 24).float()
                loss = loss + daily_loss * ((torch.sigmoid(z).sum(1) - y.sum(1)).abs() * full).sum() / full.sum().clamp(min=1)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    return net, mu, sd


def _predict(torch, net, mu, sd, X):
    dev = _device(torch)
    net.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), 2048):
            x = torch.from_numpy(_normalise(X[i:i + 2048], mu, sd)).to(dev)
            out.append(torch.sigmoid(net(x)).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 24), np.float32)


def _main(mode, workdir):
    import torch
    X = np.load(os.path.join(workdir, "X.npy"))
    if mode == "train":
        Y, fold = np.load(os.path.join(workdir, "Y.npy")), np.load(os.path.join(workdir, "fold.npy"))
        seed = int(np.load(os.path.join(workdir, "seed.npy")))
        n_seeds, daily_loss = np.load(os.path.join(workdir, "conf.npy"))
        seeds = [seed + j for j in range(int(n_seeds))]
        oof = np.full((len(X), 24), np.nan, dtype=np.float32)
        nets = []                                   # complete models first, then the fold models
        for i in np.unique(fold[fold >= 0]):
            out = []
            for sd_ in seeds:
                nets.append(_fit(torch, X[fold != i], Y[fold != i], sd_, daily_loss))
                out.append(_predict(torch, *nets[-1], X[fold == i]))
            oof[fold == i] = np.mean(out, axis=0)
            print(f"neural hourly model: fold {i} done", flush=True)
        np.save(os.path.join(workdir, "oof.npy"), oof)
        nets = [_fit(torch, X, Y, sd_, daily_loss) for sd_ in seeds] + nets
        torch.save({"nets": [{"state": {k: v.cpu() for k, v in net.state_dict().items()}, "mu": mu, "sd": sd}
                             for net, mu, sd in nets], "channels": X.shape[2]}, os.path.join(workdir, "model.pt"))
    else:
        ck = torch.load(os.path.join(workdir, "model.pt"), weights_only=False)
        out = []
        for c in ck["nets"]:
            net = _net(torch, ck["channels"]).to(_device(torch))
            net.load_state_dict(c["state"])
            out.append(_predict(torch, net, c["mu"], c["sd"], X))
        np.save(os.path.join(workdir, "pred.npy"), np.stack(out))


if __name__ == "__main__":
    _main(sys.argv[1], sys.argv[2])
