#!/usr/bin/env python3
"""
==========================================================================
 ML-Aided Transmit Antenna Selection for MIMO under Mobility & CSI Aging
==========================================================================

The problem
-----------
A base station (gNB) has Nt transmit antennas but only K RF chains, so in every
slot it must pick which K antennas to use. The best subset depends on the
channel H. In practice the gNB only sees a *noisy* channel estimate that is
*D slots old* (feedback / processing delay). When the user moves, the channel
changes during that delay, so a choice that was best on old CSI is often wrong now.

What we compare
---------------
  Oracle          exhaustive search on the TRUE current channel (upper bound)
  Exhaustive-old  exhaustive search on the latest (stale, noisy) estimate
                  -> what a conventional system does
  Max-norm-old    pick the K strongest columns of the stale estimate (cheap rule)
  LMMSE-pred      linear channel predictor learned from data, then exhaustive
  DNN (ours)      a hypernetwork that reads the Doppler signature of the CSI
                  history and outputs a prediction filter tailored to THIS
                  user's speed, then runs exhaustive search on the predicted
                  channel. It is never told the speed.
  Random          lower bound

Channel model
-------------
  * Clarke/Jakes sum-of-sinusoids Rayleigh fading (realistic Doppler spectrum)
  * Kronecker spatial correlation at Tx and Rx (exponential model)
  * Pilot-based estimation error with variance 1/SNR_pilot
  * 5G NR-like timing: fc = 3.5 GHz, slot = 0.5 ms

Metrics
-------
  ergodic capacity, % of oracle, selection accuracy, outage probability /
  block error (a packet at rate R fails if C < R), goodput, confusion matrix,
  and sweeps across UE speed and SNR.

Run
---
  pip install numpy scipy matplotlib scikit-learn torch

  Terminal:
    python mimo_ml_antenna_selection.py            # full run (~1-2 min on CPU)
    python mimo_ml_antenna_selection.py --quick    # smoke test (~15 s)
    python mimo_ml_antenna_selection.py --speed 80 --snr 20 --delay 3

  Colab / Jupyter (kernel arguments such as "-f kernel.json" are ignored):
    main(["--quick"])
    main([])
    main(["--speed", "80", "--snr", "20", "--delay", "3"])

All figures are saved to ./results/ (and shown inline in notebooks).
"""

from __future__ import annotations

import argparse
import itertools
import math
import os
import sys
import time
from dataclasses import dataclass, field, replace

import numpy as np
import matplotlib

matplotlib.use("Agg")  # works headless; figures are saved to disk
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

import torch
import torch.nn as nn


# =========================================================================
# 1. Configuration
# =========================================================================
@dataclass
class Config:
    # --- antenna system ---
    n_tx: int = 8                 # transmit antennas at gNB
    n_rx: int = 2                 # receive antennas at UE
    k_rf: int = 2                 # RF chains -> antennas selected per slot
    rho_tx: float = 0.3           # Tx spatial correlation (exponential model)
    rho_rx: float = 0.3           # Rx spatial correlation

    # --- radio / timing (5G NR numerology 1) ---
    fc_hz: float = 3.5e9
    slot_s: float = 0.5e-3
    n_sinusoids: int = 16         # paths per link in the Jakes model

    # --- link ---
    snr_db: float = 15.0          # data SNR per Rx antenna
    pilot_snr_db: float = 15.0    # pilot SNR -> estimation error 1/SNR
    delay_slots: int = 2          # CSI feedback delay D (1 ms)
    window: int = 8               # past estimates the ML model sees
    rate_target: float = 8.0      # bits/s/Hz; packet fails if C < rate

    # --- mobility ---
    speed_train_kmh: tuple = (3.0, 100.0)   # training speeds (uniform)
    pilot_snr_train_db: tuple = (8.0, 25.0) # training pilot SNRs (uniform)
    speed_eval_kmh: float = 40.0            # headline evaluation speed
    speed_sweep_kmh: tuple = (3, 10, 20, 30, 40, 50, 60, 80, 100)
    snr_sweep_db: tuple = (8, 10, 12, 14, 16, 18, 20, 22)

    # --- dataset sizes ---
    traj_len: int = 200           # slots per trajectory
    n_traj_train: int = 600
    n_traj_val: int = 100
    n_traj_test: int = 150

    # --- DNN training ---
    epochs: int = 40
    batch: int = 1024
    lr: float = 2e-3
    weight_decay: float = 1e-4
    patience: int = 6

    seed: int = 7
    out_dir: str = "results"

    # derived
    subsets: list = field(init=False)

    def __post_init__(self):
        self.subsets = list(itertools.combinations(range(self.n_tx), self.k_rf))

    @property
    def n_classes(self) -> int:
        return len(self.subsets)

    def doppler_hz(self, speed_kmh: float) -> float:
        return (speed_kmh / 3.6) * self.fc_hz / 3e8


def db2lin(x_db):
    return 10.0 ** (np.asarray(x_db) / 10.0)


def seed_everything(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)


# =========================================================================
# 2. Channel model
# =========================================================================
def exp_corr_sqrt(n: int, rho: float) -> np.ndarray:
    """Matrix square root of the exponential correlation matrix R_ij = rho^|i-j|."""
    idx = np.arange(n)
    R = rho ** np.abs(idx[:, None] - idx[None, :])
    w, V = np.linalg.eigh(R)
    return (V * np.sqrt(np.clip(w, 0, None))) @ V.conj().T


class MimoChannel:
    """Time-correlated, spatially-correlated Rayleigh MIMO channel."""

    def __init__(self, cfg: Config, rng: np.random.Generator):
        self.cfg, self.rng = cfg, rng
        self.Rr = exp_corr_sqrt(cfg.n_rx, cfg.rho_rx)
        self.Rt = exp_corr_sqrt(cfg.n_tx, cfg.rho_tx)

    def trajectory(self, speed_kmh: float, T: int) -> np.ndarray:
        """Return true channel H of shape (T, Nr, Nt) for one user trajectory."""
        c, M = self.cfg, self.cfg.n_sinusoids
        fd = c.doppler_hz(speed_kmh)
        shape = (c.n_rx, c.n_tx, M)
        # Jakes / Clarke: random arrival angles and phases per path
        theta = self.rng.uniform(0, 2 * np.pi, shape)
        phi = self.rng.uniform(0, 2 * np.pi, shape)
        t = np.arange(T)[:, None, None, None] * c.slot_s
        Hw = np.exp(1j * (2 * np.pi * fd * np.cos(theta) * t + phi)).sum(-1) / np.sqrt(M)
        # Kronecker spatial correlation: H = Rr^1/2 Hw Rt^1/2
        return self.Rr @ Hw @ self.Rt

    def estimate(self, H: np.ndarray, pilot_snr_db: float) -> np.ndarray:
        """Noisy pilot-based estimate: H_hat = H + E, E ~ CN(0, 1/SNR_pilot)."""
        s2 = 1.0 / db2lin(pilot_snr_db)
        E = (self.rng.standard_normal(H.shape) + 1j * self.rng.standard_normal(H.shape))
        return H + np.sqrt(s2 / 2) * E


# =========================================================================
# 3. Capacity of every antenna subset (fully vectorised)
# =========================================================================
def subset_capacities(H: np.ndarray, cfg: Config, snr_lin: float) -> np.ndarray:
    """
    H: (..., Nr, Nt) complex  ->  (..., n_subsets) capacities in bits/s/Hz
    C_S = log2 det(I_K + snr/K * H_S^H H_S), equal power on the K active antennas.
    """
    K = cfg.k_rf
    eye = np.eye(K)
    out = []
    for S in cfg.subsets:
        Hs = H[..., list(S)]
        G = np.swapaxes(Hs.conj(), -1, -2) @ Hs
        _, logdet = np.linalg.slogdet(eye + (snr_lin / K) * G)
        out.append(logdet / np.log(2))
    return np.stack(out, axis=-1).real


def maxnorm_choice(H: np.ndarray, cfg: Config) -> np.ndarray:
    """Pick the K columns with the largest energy, map to subset index."""
    norms = np.sum(np.abs(H) ** 2, axis=-2)            # (..., Nt)
    top = np.sort(np.argsort(-norms, axis=-1)[..., : cfg.k_rf], axis=-1)
    lut = {S: i for i, S in enumerate(cfg.subsets)}
    flat = top.reshape(-1, cfg.k_rf)
    return np.array([lut[tuple(r)] for r in flat]).reshape(top.shape[:-1])


# =========================================================================
# 4. Dataset: windows of stale estimates -> capacities at transmit time
# =========================================================================
@dataclass
class Split:
    win: np.ndarray        # past noisy estimates    (N, L, Nr, Nt) complex
    H_true: np.ndarray     # true channel at time t  (N, Nr, Nt)
    cap_true: np.ndarray   # true subset capacities  (N, n_subsets)
    speed: np.ndarray      # UE speed per sample     (N,)
    traj_id: np.ndarray    # trajectory id           (N,)
    X: np.ndarray = None   # DNN features            (N, F)
    base: np.ndarray = None  # LMMSE-predicted subset capacities (N, n_subsets)


def make_split(cfg: Config, n_traj: int, rng: np.random.Generator,
               speed_kmh: float | None = None, train: bool = False) -> Split:
    """Simulate n_traj users; slice every trajectory into (window -> target) samples."""
    ch = MimoChannel(cfg, rng)
    snr_lin = float(db2lin(cfg.snr_db))
    L, D, T = cfg.window, cfg.delay_slots, cfg.traj_len
    t_idx = np.arange(L + D - 1, T)                       # transmit slots
    w_idx = t_idx[:, None] - D - np.arange(L)[::-1]       # slots of the estimates we have

    wins, Hs, spd, tid = [], [], [], []
    for k in range(n_traj):
        v = rng.uniform(*cfg.speed_train_kmh) if speed_kmh is None else speed_kmh
        p_snr = rng.uniform(*cfg.pilot_snr_train_db) if train else cfg.pilot_snr_db
        H = ch.trajectory(v, T)
        Hhat = ch.estimate(H, p_snr)
        wins.append(Hhat[w_idx]); Hs.append(H[t_idx])
        spd.append(np.full(len(t_idx), v)); tid.append(np.full(len(t_idx), k))

    H_true = np.concatenate(Hs)
    return Split(win=np.concatenate(wins), H_true=H_true,
                 cap_true=subset_capacities(H_true, cfg, snr_lin).astype(np.float32),
                 speed=np.concatenate(spd), traj_id=np.concatenate(tid))


# =========================================================================
# 5. Classical baseline: data-driven LMMSE channel predictor
# =========================================================================
class LinearPredictor:
    """
    Predict h(t) from the last L estimates of the same antenna pair:
        h_pred(t) = sum_l w_l * h_est(t-D-l)
    Weights are learned by regularised least squares (a Wiener/LMMSE filter
    shared across all antenna pairs). This is the strong classical competitor.
    """

    def __init__(self, ridge: float = 1e-4):
        self.ridge, self.w = ridge, None

    def fit(self, win: np.ndarray, H_true: np.ndarray):
        L = win.shape[1]
        A = np.moveaxis(win, 1, -1).reshape(-1, L)        # (N*Nr*Nt, L)
        y = H_true.reshape(-1)
        AhA = A.conj().T @ A + self.ridge * len(y) * np.eye(L)
        self.w = np.linalg.solve(AhA, A.conj().T @ y)
        return self

    def predict(self, win: np.ndarray) -> np.ndarray:
        return np.moveaxis(win, 1, -1) @ self.w             # (N, Nr, Nt)


def doppler_features(win: np.ndarray) -> np.ndarray:
    """
    Compact 'Doppler signature' of the CSI history, averaged over all antenna pairs:
      * normalised complex autocorrelation at lags 1..L-1   (how fast the channel turns)
      * normalised power at each slot                       (fading envelope)
      * log mean power                                      (noise vs signal level)
    It is independent of antenna count, so the network sees physics, not raw numbers.
    """
    N, L = win.shape[:2]
    x = win.reshape(N, L, -1)                                 # (N, L, Nr*Nt)
    p0 = np.mean(np.abs(x) ** 2, axis=(1, 2)) + 1e-9          # (N,)
    ac = [np.mean(x[:, k:] * x[:, :-k].conj(), axis=(1, 2)) / p0 for k in range(1, L)]
    ac = np.stack(ac, 1)
    pw = np.mean(np.abs(x) ** 2, axis=2) / p0[:, None]
    return np.concatenate([ac.real, ac.imag, pw, np.log(p0)[:, None]], 1).astype(np.float32)


def featurize(sp: Split, cfg: Config, lin: LinearPredictor, snr_lin: float) -> Split:
    sp.base = subset_capacities(lin.predict(sp.win), cfg, snr_lin).astype(np.float32)
    sp.X = doppler_features(sp.win)
    return sp


# =========================================================================
# 6. DNN: speed-adaptive neural channel predictor (hypernetwork)
# =========================================================================
class TapNet(nn.Module):
    """
    Reads the Doppler signature of the CSI window and outputs L complex
    prediction taps for THIS user right now. A fixed Wiener/LMMSE filter is a
    compromise across all speeds; this network effectively picks the right
    filter per user without ever being told the speed.

    Output layer starts at zero with bias = LMMSE taps, so training begins
    exactly at the classical solution and can only learn to improve on it.
    """

    def __init__(self, d_in: int, L: int, w_init: np.ndarray, width: int = 256, p: float = 0.05):
        super().__init__()
        self.L = L
        self.body = nn.Sequential(
            nn.Linear(d_in, width), nn.GELU(), nn.LayerNorm(width),
            nn.Linear(width, width), nn.GELU(), nn.Dropout(p),
            nn.Linear(width, width), nn.GELU(),
        )
        self.head = nn.Linear(width, 2 * L)
        nn.init.zeros_(self.head.weight)
        with torch.no_grad():
            self.head.bias.copy_(torch.tensor(np.concatenate([w_init.real, w_init.imag]),
                                              dtype=torch.float32))

    def forward(self, feats, win_re, win_im):
        t = self.head(self.body(feats))                       # (B, 2L)
        wr, wi = t[:, :self.L], t[:, self.L:]
        # complex multiply-accumulate over the window: sum_l w_l * h_l
        pr = torch.einsum("bl,blk->bk", wr, win_re) - torch.einsum("bl,blk->bk", wi, win_im)
        pi = torch.einsum("bl,blk->bk", wr, win_im) + torch.einsum("bl,blk->bk", wi, win_re)
        return pr, pi


class DnnSelector:
    """
    Trained to predict the channel at transmit time (MSE on H). Antenna
    selection = exhaustive search on the predicted H. Model selection uses
    the capacity actually achieved on the validation set.
    """

    def __init__(self, cfg: Config, d_in: int, lin: LinearPredictor):
        self.cfg = cfg
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.net = TapNet(d_in, cfg.window, lin.w).to(self.dev)
        self.mu = self.sd = None
        self.snr_lin = float(db2lin(cfg.snr_db))
        self.history = {"train": [], "val": [], "val_acc": []}

    def _t(self, sp: Split, idx=None):
        X = sp.X if idx is None else sp.X[idx]
        W = sp.win if idx is None else sp.win[idx]
        W = W.reshape(len(W), W.shape[1], -1)
        f = torch.from_numpy(((X - self.mu) / self.sd).astype(np.float32))
        return (f.to(self.dev),
                torch.from_numpy(W.real.astype(np.float32)).to(self.dev),
                torch.from_numpy(W.imag.astype(np.float32)).to(self.dev))

    @torch.no_grad()
    def predict_channel(self, sp: Split) -> np.ndarray:
        self.net.eval()
        out = []
        for i in range(0, len(sp.X), 16384):
            idx = slice(i, i + 16384)
            pr, pi = self.net(*self._t(sp, idx))
            out.append((pr + 1j * pi).cpu().numpy())
        return np.concatenate(out).reshape(sp.H_true.shape)

    def predict(self, sp: Split, snr_lin: float | None = None) -> np.ndarray:
        s = self.snr_lin if snr_lin is None else snr_lin
        return subset_capacities(self.predict_channel(sp), self.cfg, s).argmax(1)

    def fit(self, tr: Split, va: Split):
        c = self.cfg
        self.mu = tr.X.mean(0, keepdims=True)
        self.sd = tr.X.std(0, keepdims=True) + 1e-6
        Ht = tr.H_true.reshape(len(tr.H_true), -1)
        Yr = torch.from_numpy(Ht.real.astype(np.float32))
        Yi = torch.from_numpy(Ht.imag.astype(np.float32))

        opt = torch.optim.AdamW(self.net.parameters(), lr=c.lr, weight_decay=c.weight_decay)
        steps = c.epochs * math.ceil(len(Ht) / c.batch)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=c.lr, total_steps=steps)

        def val_metrics():
            Hp = self.predict_channel(va)
            nmse = np.mean(np.abs(Hp - va.H_true) ** 2) / np.mean(np.abs(va.H_true) ** 2)
            pick = subset_capacities(Hp, c, self.snr_lin).argmax(1)
            cap = va.cap_true[np.arange(len(pick)), pick].mean()
            acc = (pick == va.cap_true.argmax(1)).mean()
            return nmse, cap, acc

        n0, c0, _ = val_metrics()
        print(f"  start (= LMMSE taps): val NMSE {10 * np.log10(n0):.2f} dB  val-cap {c0:.3f}")
        best, best_state, wait = c0, {k: v.clone() for k, v in self.net.state_dict().items()}, 0
        for ep in range(c.epochs):
            self.net.train()
            perm, tot = np.random.permutation(len(Ht)), 0.0
            for i in range(0, len(Ht), c.batch):
                b = np.sort(perm[i:i + c.batch])
                pr, pi = self.net(*self._t(tr, b))
                yr, yi = Yr[b].to(self.dev), Yi[b].to(self.dev)
                loss = ((pr - yr) ** 2 + (pi - yi) ** 2).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                opt.step(); sched.step()
                tot += loss.item() * len(b)

            nmse, vcap, vacc = val_metrics()
            self.history["train"].append(tot / len(Ht))
            self.history["val"].append(nmse)
            self.history["val_acc"].append(vacc)
            print(f"  epoch {ep + 1:02d}/{c.epochs}  train MSE {tot / len(Ht):.4f}  "
                  f"val NMSE {10 * np.log10(nmse):6.2f} dB  val-acc {vacc * 100:5.1f}%  val-cap {vcap:.3f}")
            if vcap > best + 1e-4:
                best, wait = vcap, 0
                best_state = {k: v.detach().clone() for k, v in self.net.state_dict().items()}
            else:
                wait += 1
                if wait >= c.patience:
                    print("  early stopping")
                    break
        self.net.load_state_dict(best_state)
        return self


# =========================================================================
# 7. Evaluation
# =========================================================================
METHODS = ["Oracle", "DNN (ours)", "LMMSE-pred", "Exhaustive-old", "Max-norm-old", "Random"]
COLORS = {
    "Oracle": "#222222", "DNN (ours)": "#E4572E", "LMMSE-pred": "#2E86AB",
    "Exhaustive-old": "#76B041", "Max-norm-old": "#A267AC", "Random": "#A0A0A0",
}


def choose_all(sp: Split, cfg: Config, dnn: DnnSelector, lin: LinearPredictor,
               snr_lin: float, rng: np.random.Generator) -> dict:
    last = sp.win[:, -1]                                  # most recent (stale) estimate
    return {
        "Oracle": sp.cap_true.argmax(1),
        "DNN (ours)": dnn.predict(sp, snr_lin),
        "LMMSE-pred": sp.base.argmax(1),
        "Exhaustive-old": subset_capacities(last, cfg, snr_lin).argmax(1),
        "Max-norm-old": maxnorm_choice(last, cfg),
        "Random": rng.integers(0, cfg.n_classes, len(sp.X)),
    }


def score(sp: Split, choices: dict, cfg: Config) -> dict:
    oracle = sp.cap_true.argmax(1)
    res = {}
    for m, ch in choices.items():
        cap = sp.cap_true[np.arange(len(ch)), ch]
        outage = (cap < cfg.rate_target).mean()
        res[m] = {
            "cap": cap,
            "mean_cap": cap.mean(),
            "pct_oracle": 100 * cap.mean() / sp.cap_true.max(1).mean(),
            "acc": 100 * (ch == oracle).mean(),
            "outage": outage,
            "goodput": cfg.rate_target * (1 - outage),
            "choice": ch,
        }
    return res


def print_table(res: dict, title: str):
    print(f"\n{title}")
    print("-" * 78)
    print(f"{'Method':<16}{'Capacity':>10}{'% Oracle':>10}{'Accuracy':>10}"
          f"{'BLER':>10}{'Goodput':>10}")
    print(f"{'':<16}{'b/s/Hz':>10}{'':>10}{'':>10}{'(C<R)':>10}{'b/s/Hz':>10}")
    print("-" * 78)
    for m in METHODS:
        r = res[m]
        print(f"{m:<16}{r['mean_cap']:>10.3f}{r['pct_oracle']:>9.2f}%{r['acc']:>9.1f}%"
              f"{r['outage']:>10.4f}{r['goodput']:>10.3f}")
    print("-" * 78)


# =========================================================================
# 8. Figures
# =========================================================================
def style():
    plt.rcParams.update({
        "figure.dpi": 130, "savefig.dpi": 200, "font.size": 10,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.6,
        "axes.titleweight": "bold", "axes.titlesize": 11, "legend.frameon": False,
    })


def fig_dashboard(cfg, res, test, sweep_v, sweep_snr, dnn, path):
    fig = plt.figure(figsize=(16, 10.5))
    gs = GridSpec(3, 3, figure=fig, hspace=0.55, wspace=0.28)
    fig.suptitle(
        f"ML-aided transmit antenna selection  |  {cfg.n_tx}x{cfg.n_rx} MIMO, "
        f"{cfg.k_rf} RF chains, {cfg.fc_hz / 1e9:.1f} GHz, CSI delay "
        f"{cfg.delay_slots * cfg.slot_s * 1e3:.1f} ms, SNR {cfg.snr_db:.0f} dB",
        fontsize=13, fontweight="bold", y=0.985)

    # (a) Capacity vs speed — the key result
    ax = fig.add_subplot(gs[0, :2])
    speeds = sweep_v["speeds"]
    for m in METHODS:
        ax.plot(speeds, sweep_v[m], "-o", ms=4, lw=2.2 if m == "DNN (ours)" else 1.5,
                color=COLORS[m], label=m, zorder=5 if m == "DNN (ours)" else 2)
    ax.set_xlabel("UE speed (km/h)"); ax.set_ylabel("Capacity (% of oracle)")
    ax.set_title("(a) Robustness to mobility: capacity retained vs UE speed")
    ax.legend(ncol=3, fontsize=9, loc="lower left")
    ax2 = ax.twiny()
    ax2.set_xlim(ax.get_xlim())
    ax2.set_xticks(speeds[::2])
    ax2.set_xticklabels([f"{cfg.doppler_hz(v):.0f}" for v in speeds[::2]], fontsize=8)
    ax2.set_xlabel("Max Doppler (Hz)", fontsize=8); ax2.grid(False)

    # (b) KPI bars at the headline speed
    ax = fig.add_subplot(gs[0, 2])
    ms = METHODS[1:]
    vals = [res[m]["pct_oracle"] for m in ms]
    bars = ax.barh(ms[::-1], vals[::-1], color=[COLORS[m] for m in ms[::-1]])
    for b, v in zip(bars, vals[::-1]):
        ax.text(v + 0.4, b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center", fontsize=9)
    ax.set_xlim(min(vals) - 8, 103); ax.set_xlabel("% of oracle capacity")
    ax.set_title(f"(b) Capacity @ {cfg.speed_eval_kmh:.0f} km/h"); ax.grid(axis="y", alpha=0)

    # (c) time series for one test trajectory
    ax = fig.add_subplot(gs[1, :2])
    sel = test.traj_id == 0
    n = min(sel.sum(), 120)
    t_ms = np.arange(n) * cfg.slot_s * 1e3
    for m in ["Oracle", "DNN (ours)", "Exhaustive-old"]:
        ax.plot(t_ms, res[m]["cap"][sel][:n], lw=1.8 if m != "Oracle" else 2.4,
                color=COLORS[m], label=m, alpha=0.95 if m != "Exhaustive-old" else 0.8,
                ls="--" if m == "Oracle" else "-")
    ax.axhline(cfg.rate_target, color="#C0392B", lw=1, ls=":", label=f"Target rate R={cfg.rate_target:g}")
    ax.set_xlabel("Time (ms)"); ax.set_ylabel("Capacity (bits/s/Hz)")
    ax.set_title(f"(c) Time-series on one trajectory @ {cfg.speed_eval_kmh:.0f} km/h "
                 f"(dips below R = lost packets)")
    ax.legend(ncol=4, fontsize=9, loc="lower right")

    # (d) confusion matrix DNN vs oracle
    ax = fig.add_subplot(gs[1, 2])
    K = cfg.n_classes
    cm = np.zeros((K, K))
    np.add.at(cm, (res["Oracle"]["choice"], res["DNN (ours)"]["choice"]), 1)
    cmn = cm / cm.sum(1, keepdims=True).clip(1)
    ax.imshow(cmn, cmap="Oranges", vmin=0, vmax=1)
    labels = ["".join(str(i) for i in S) for S in cfg.subsets]
    fs = 8 if K <= 10 else 5.5
    ax.set_xticks(range(K)); ax.set_xticklabels(labels, fontsize=fs, rotation=90)
    ax.set_yticks(range(K)); ax.set_yticklabels(labels, fontsize=fs)
    if K <= 10:
        for i in range(K):
            for j in range(K):
                ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", fontsize=7.5,
                        color="white" if cmn[i, j] > 0.55 else "#333")
    ax.set_xlabel("DNN choice (active TX pair)"); ax.set_ylabel("Oracle best pair")
    ax.set_title(f"(d) Confusion matrix, {K} subsets\n(strong diagonal = correct picks)",
                 fontsize=10); ax.grid(False)

    # (e) BLER vs SNR
    ax = fig.add_subplot(gs[2, 0])
    for m in METHODS:
        y = np.clip(sweep_snr[m + "_bler"], 1e-4, 1)
        ax.semilogy(sweep_snr["snr"], y, "-o", ms=3.5, color=COLORS[m],
                    lw=2.2 if m == "DNN (ours)" else 1.4, label=m)
    ax.set_xlabel("SNR (dB)"); ax.set_ylabel(f"BLER  P(C < {cfg.rate_target:g})")
    ax.set_title(f"(e) Block error vs SNR @ {cfg.speed_eval_kmh:.0f} km/h")
    ax.legend(fontsize=7.5)

    # (f) CDF of capacity loss vs oracle
    ax = fig.add_subplot(gs[2, 1])
    orc = res["Oracle"]["cap"]
    for m in METHODS[1:]:
        loss = np.sort(orc - res[m]["cap"])
        ax.plot(loss, np.linspace(0, 1, len(loss)), color=COLORS[m],
                lw=2.2 if m == "DNN (ours)" else 1.4, label=m)
    ax.set_xlim(0, np.percentile(orc - res["Random"]["cap"], 97))
    ax.set_xlabel("Capacity loss vs oracle (bits/s/Hz)"); ax.set_ylabel("CDF")
    ax.set_title("(f) Distribution of regret (higher-left = better)")
    ax.legend(fontsize=7.5, loc="lower right")

    # (g) channel prediction error vs speed
    ax = fig.add_subplot(gs[2, 2])
    for key, lab, col in [("nmse_stale", "Stale estimate (no prediction)", COLORS["Exhaustive-old"]),
                          ("nmse_lin", "LMMSE predictor", COLORS["LMMSE-pred"]),
                          ("nmse_dnn", "DNN adaptive predictor", COLORS["DNN (ours)"])]:
        ax.plot(speeds, sweep_v[key], "-o", ms=3.5, color=col, label=lab,
                lw=2.2 if "DNN" in lab else 1.4)
    ax.set_xlabel("UE speed (km/h)"); ax.set_ylabel("NMSE (dB)")
    ax.set_title("(g) Channel prediction error"); ax.legend(fontsize=7.5)

    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def fig_training(dnn, path):
    h = dnn.history
    ep = np.arange(1, len(h["train"]) + 1)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.plot(ep, 10 * np.log10(np.array(h["val"])), "-o", ms=3, color="#E4572E", lw=1.8,
            label="Validation NMSE")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Validation NMSE (dB)")
    ax2 = ax.twinx()
    ax2.plot(ep, 100 * np.array(h["val_acc"]), "-s", ms=3, color="#2E86AB", lw=1.5,
             label="Selection accuracy")
    ax2.set_ylabel("Selection accuracy (%)"); ax2.grid(False)
    ax.set_title("DNN training: prediction error falls, picks get more accurate")
    fig.legend(loc="upper center", bbox_to_anchor=(0.5, 0.86), ncol=2, fontsize=8)
    fig.tight_layout(); fig.savefig(path, bbox_inches="tight"); plt.close(fig)


@torch.no_grad()
def learned_taps(dnn, sp: Split) -> np.ndarray:
    """Average complex taps the hypernetwork chooses for a set of samples."""
    dnn.net.eval()
    f = torch.from_numpy(((sp.X - dnn.mu) / dnn.sd).astype(np.float32)).to(dnn.dev)
    t = dnn.net.head(dnn.net.body(f)).cpu().numpy()
    L = dnn.cfg.window
    return (t[:, :L] + 1j * t[:, L:]).mean(0)


def fig_insight(cfg, res, taps_by_speed, lin, path):
    """What did the network learn? + does it use the antennas like the oracle?"""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw={"width_ratios": [1.25, 1]})

    ax = axes[0]
    speeds = list(taps_by_speed)
    M = np.array([np.abs(taps_by_speed[v]) for v in speeds])
    L = M.shape[1]
    im = ax.imshow(M, aspect="auto", cmap="magma_r")
    ax.set_xticks(range(L))
    ax.set_xticklabels([f"t-{cfg.delay_slots + L - 1 - i}" for i in range(L)], fontsize=8)
    ax.set_yticks(range(len(speeds))); ax.set_yticklabels([f"{v:g} km/h" for v in speeds])
    ax.set_xlabel("Past CSI estimate used (slot index; right = most recent)")
    ax.set_title("What the DNN learned: prediction-filter weight |w| per speed\n"
                 "slow users -> average many slots (denoise); fast users -> extrapolate from recent slots",
                 fontsize=10)
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02, label="|tap weight|")

    ax = axes[1]
    cnt = lambda ch: np.bincount(np.array([a for c in ch for a in cfg.subsets[c]]), minlength=cfg.n_tx)
    co, cd = cnt(res["Oracle"]["choice"]), cnt(res["DNN (ours)"]["choice"])
    x = np.arange(cfg.n_tx); w = 0.38
    ax.bar(x - w / 2, 100 * co / co.sum(), w, color="#444", label="Oracle")
    ax.bar(x + w / 2, 100 * cd / cd.sum(), w, color=COLORS["DNN (ours)"], label="DNN (ours)")
    ax.axhline(100 / cfg.n_tx, color="#999", ls=":", lw=1)
    ax.set_xticks(x); ax.set_xticklabels([f"TX{i}" for i in x])
    ax.set_ylabel("Share of activations (%)")
    ax.set_title("Per-antenna activation share: DNN tracks the oracle", fontsize=10)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    ax.set_ylim(0, 100 / cfg.n_tx * 1.5)
    fig.tight_layout(); fig.savefig(path, bbox_inches="tight"); plt.close(fig)


def show_figures(out_dir: str, names=("dashboard", "insight", "training")):
    """Display saved figures inline when running inside Jupyter / Colab."""
    try:
        from IPython import get_ipython
        if get_ipython() is None:
            return
        from IPython.display import Image, display
    except ImportError:
        return
    for n in names:
        p = os.path.join(out_dir, f"{n}.png")
        if os.path.exists(p):
            display(Image(filename=p))


# =========================================================================
# 9. Main
# =========================================================================
def main(argv=None):
    """argv=None reads sys.argv; unknown args (e.g. Jupyter's '-f kernel.json') are ignored."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="small run for a smoke test")
    ap.add_argument("--speed", type=float, help="headline evaluation speed (km/h)")
    ap.add_argument("--snr", type=float, help="data SNR (dB)")
    ap.add_argument("--delay", type=int, help="CSI delay in slots")
    args, _unknown = ap.parse_known_args(sys.argv[1:] if argv is None else argv)

    cfg = Config()
    if args.quick:
        cfg = replace(cfg, n_traj_train=150, n_traj_val=30, n_traj_test=40, epochs=8)
    if args.speed is not None: cfg = replace(cfg, speed_eval_kmh=args.speed)
    if args.snr is not None: cfg = replace(cfg, snr_db=args.snr)
    if args.delay is not None: cfg = replace(cfg, delay_slots=args.delay)

    os.makedirs(cfg.out_dir, exist_ok=True)
    seed_everything(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    style()
    snr_lin = float(db2lin(cfg.snr_db))
    t0 = time.time()

    print(f"Setup: {cfg.n_tx}x{cfg.n_rx} MIMO, choose {cfg.k_rf} of {cfg.n_tx} "
          f"({cfg.n_classes} subsets), fc={cfg.fc_hz / 1e9:.1f} GHz, slot={cfg.slot_s * 1e3} ms, "
          f"delay={cfg.delay_slots} slots, window={cfg.window}")

    # ---- data ----
    print("\n[1/5] Generating channel trajectories ...")
    tr = make_split(cfg, cfg.n_traj_train, rng, train=True)
    va = make_split(cfg, cfg.n_traj_val, rng, train=True)

    # ---- models ----
    print("\n[2/5] Fitting LMMSE channel predictor ...")
    lin = LinearPredictor().fit(tr.win, tr.H_true)
    print("  taps |w|:", np.round(np.abs(lin.w), 3))
    featurize(tr, cfg, lin, snr_lin); featurize(va, cfg, lin, snr_lin)
    print(f"  train {len(tr.X):,} samples | val {len(va.X):,} | features {tr.X.shape[1]}")

    print("\n[3/5] Training DNN selector ...")
    dnn = DnnSelector(cfg, tr.X.shape[1], lin).fit(tr, va)

    # ---- headline evaluation ----
    print(f"\n[4/5] Evaluating at {cfg.speed_eval_kmh:.0f} km/h "
          f"(Doppler {cfg.doppler_hz(cfg.speed_eval_kmh):.0f} Hz) ...")
    test = featurize(make_split(cfg, cfg.n_traj_test, rng, speed_kmh=cfg.speed_eval_kmh),
                     cfg, lin, snr_lin)
    res = score(test, choose_all(test, cfg, dnn, lin, snr_lin, rng), cfg)
    print_table(res, f"Results @ {cfg.speed_eval_kmh:.0f} km/h, SNR {cfg.snr_db:.0f} dB, "
                     f"target rate R = {cfg.rate_target:g} bits/s/Hz")

    # ---- sweeps ----
    print("\n[5/5] Sweeping speed and SNR ...")
    n_sw = max(cfg.n_traj_test // 2, 20)
    sweep_v = {"speeds": np.array(cfg.speed_sweep_kmh, float)}
    for m in METHODS + ["nmse_stale", "nmse_lin", "nmse_dnn"]: sweep_v[m] = []
    nmse_db = lambda Hp, H: 10 * np.log10(np.mean(np.abs(Hp - H) ** 2) / np.mean(np.abs(H) ** 2))
    for v in cfg.speed_sweep_kmh:
        sp = featurize(make_split(cfg, n_sw, rng, speed_kmh=v), cfg, lin, snr_lin)
        r = score(sp, choose_all(sp, cfg, dnn, lin, snr_lin, rng), cfg)
        for m in METHODS: sweep_v[m].append(r[m]["pct_oracle"])
        sweep_v["nmse_stale"].append(nmse_db(sp.win[:, -1], sp.H_true))
        sweep_v["nmse_lin"].append(nmse_db(lin.predict(sp.win), sp.H_true))
        sweep_v["nmse_dnn"].append(nmse_db(dnn.predict_channel(sp), sp.H_true))
        print(f"  {v:>5.0f} km/h | " + "  ".join(f"{m.split()[0]} {r[m]['pct_oracle']:.1f}%" for m in METHODS[1:]))

    # SNR sweep: models are trained once; the data SNR used for the subset-capacity
    # decision and scoring is set to the sweep value (pilot SNR follows it too).
    sweep_snr = {"snr": np.array(cfg.snr_sweep_db, float)}
    for m in METHODS: sweep_snr[m + "_bler"] = []
    for s in cfg.snr_sweep_db:
        c_s = replace(cfg, snr_db=float(s), pilot_snr_db=float(s))
        s_lin = float(db2lin(s))
        sp = make_split(c_s, n_sw, rng, speed_kmh=cfg.speed_eval_kmh)
        featurize(sp, c_s, lin, s_lin)  # LMMSE-pred capacities evaluated at the sweep SNR
        r = score(sp, choose_all(sp, c_s, dnn, lin, s_lin, rng), c_s)
        for m in METHODS: sweep_snr[m + "_bler"].append(r[m]["outage"])
        print(f"  {s:>3} dB | " + "  ".join(f"{m.split()[0]} {r[m]['outage']:.3f}" for m in METHODS))

    # ---- figures ----
    fig_dashboard(cfg, res, test, sweep_v, sweep_snr, dnn, os.path.join(cfg.out_dir, "dashboard.png"))
    taps = {v: learned_taps(dnn, featurize(make_split(cfg, 10, rng, speed_kmh=v), cfg, lin, snr_lin))
            for v in (3, 20, 40, 60, 100)}
    fig_insight(cfg, res, taps, lin, os.path.join(cfg.out_dir, "insight.png"))
    fig_training(dnn, os.path.join(cfg.out_dir, "training.png"))

    d, e = res["DNN (ours)"], res["Exhaustive-old"]
    print(f"\nHeadline: at {cfg.speed_eval_kmh:.0f} km/h the DNN retains {d['pct_oracle']:.1f}% of oracle "
          f"capacity vs {e['pct_oracle']:.1f}% for conventional selection on stale CSI, and cuts "
          f"block errors from {e['outage'] * 100:.2f}% to {d['outage'] * 100:.2f}%.")
    print(f"Figures saved to ./{cfg.out_dir}/   (total {time.time() - t0:.0f} s)")
    show_figures(cfg.out_dir)
    return res


if __name__ == "__main__":
    main()