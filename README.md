<div align="center">

# ML-Aided MIMO Antenna Selection under Mobility

**A speed-adaptive neural channel predictor that keeps 5G antenna selection accurate when users move.**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![5G NR](https://img.shields.io/badge/5G%20NR-3.5%20GHz-0A66C2)
![License](https://img.shields.io/badge/License-MIT-green)

</div>

<p align="center">
  <img src="results/dashboard.png" alt="Results dashboard" width="100%">
</p>

---

## TL;DR

A base station with **8 antennas but only 2 RF chains** must pick the best antenna pair every slot (0.5 ms). It only sees channel estimates that are **noisy and 1 ms old**, and for a moving user the channel has changed by then, so conventional selection picks the wrong pair more and more often as speed rises.

This project trains a small **hypernetwork** that reads the Doppler signature of the recent CSI history and outputs a **prediction filter tailored to that user's speed**, without ever being told the speed. Antennas are then chosen on the *predicted* channel.

| At 40 km/h, SNR 15 dB | Conventional (stale CSI) | **This work** |
|---|---|---|
| Capacity retained vs. oracle | 91.5% | **97.2%** |
| Block error rate (C < 8 bits/s/Hz) | 10.2% | **1.7%** |
| Correct antenna pair picked | 26.5% | **49.6%** |

It outperforms every baseline at every speed from 3 to 100 km/h, including a trained LMMSE (Wiener) channel predictor.

---

## Table of contents

- [The problem](#the-problem)
- [Approach](#approach)
- [Results](#results)
- [What the network learned](#what-the-network-learned)
- [Quick start](#quick-start)
- [System model](#system-model)
- [Project structure](#project-structure)
- [Limitations](#limitations)
- [Roadmap](#roadmap)
- [References](#references)

---

## The problem

**Transmit antenna selection** cuts the cost and power of MIMO: instead of one expensive RF chain per antenna, the base station (gNB) keeps a few RF chains and switches them to the best antennas. Choosing K = 2 of N = 8 antennas gives **28 candidate pairs**, and the best one changes as the channel fades.

The catch is **channel aging**:

```
slot t-2          slot t-1          slot t
  │                 │                 │
  ▼                 │                 ▼
UE sends pilots ──► gNB estimates ──► gNB transmits
  (channel H(t-2))   & decides         (channel is now H(t))
```

By the time the gNB transmits, the channel it measured is already **D = 2 slots (1 ms) stale**. At 3.5 GHz and 60 km/h the maximum Doppler shift is about 194 Hz, so the channel decorrelates considerably within that 1 ms. Picking antennas on stale CSI is like steering a car by looking in the rear-view mirror.

---

## Approach

```mermaid
flowchart LR
    A["Past 8 noisy CSI estimates<br/>Ĥ(t-9) … Ĥ(t-2)"] --> B["Doppler features<br/>autocorrelation at lags 1-7<br/>power profile, noise level"]
    B --> C["Hypernetwork<br/>3-layer MLP"]
    C --> D["8 complex filter taps<br/>w₁ … w₈ (per user)"]
    A --> E["Prediction<br/>Ĥ(t) = Σ wₗ Ĥ(t-D-l)"]
    D --> E
    E --> F["Exhaustive search<br/>over 28 antenna pairs"]
    F --> G["Selected TX pair"]
```

**Key design choices**

1. **Predict the channel, then select.** Rather than a black-box classifier mapping CSI to an antenna index, the network outputs a *physical prediction filter*. This keeps the model small (about 140k parameters), interpretable, and data-efficient.
2. **Speed-adaptive without knowing speed.** A single fixed Wiener filter is a compromise across all speeds. The hypernetwork infers how fast the channel rotates from the autocorrelation of the CSI window and picks the right filter for each user.
3. **Starts at the classical solution.** The output layer is initialized so the network begins exactly at the trained LMMSE filter. Training can only improve on the classical baseline, never start below it.
4. **Model selection on what matters.** Checkpoints are chosen by the *capacity actually achieved* on the validation set, not by loss.

### Baselines

| Method | What it does |
|---|---|
| **Oracle** | Exhaustive search on the true current channel (upper bound) |
| **DNN (ours)** | Speed-adaptive neural prediction, then exhaustive search |
| **LMMSE-pred** | Linear Wiener predictor learned from data (shared across speeds), then exhaustive search |
| **Exhaustive-old** | Exhaustive search on the latest stale estimate (what a conventional system does) |
| **Max-norm-old** | Pick the 2 strongest columns of the stale estimate (cheap rule) |
| **Random** | Lower bound |

---

## Results

### Headline: 40 km/h, SNR 15 dB, target rate R = 8 bits/s/Hz

| Method | Capacity (bits/s/Hz) | % of Oracle | Selection accuracy | BLER | Goodput (bits/s/Hz) |
|---|---:|---:|---:|---:|---:|
| Oracle | 10.772 | 100.00% | 100.0% | 0.0008 | 7.994 |
| **DNN (ours)** | **10.466** | **97.16%** | **49.6%** | **0.0171** | **7.863** |
| LMMSE-pred | 10.040 | 93.21% | 31.3% | 0.0705 | 7.436 |
| Exhaustive-old | 9.855 | 91.49% | 26.5% | 0.1020 | 7.184 |
| Max-norm-old | 9.462 | 87.84% | 18.5% | 0.1698 | 6.642 |
| Random | 8.157 | 75.72% | 3.4% | 0.4558 | 4.353 |

> Selection accuracy looks modest because many antenna pairs are near-ties. Picking the second-best pair often costs almost nothing, which is why capacity is the metric that matters.

### Robustness to mobility (capacity as % of oracle)

| Speed (km/h) | 3 | 10 | 20 | 30 | 40 | 50 | 60 | 80 | 100 |
|---|---|---|---|---|---|---|---|---|---|
| Max Doppler (Hz) | 10 | 32 | 65 | 97 | 130 | 162 | 194 | 259 | 324 |
| **DNN (ours)** | **99.5** | **99.3** | **98.7** | **97.8** | **97.1** | **96.1** | **94.9** | **91.9** | **88.6** |
| LMMSE-pred | 94.7 | 95.1 | 94.9 | 94.3 | 93.2 | 92.0 | 91.6 | 90.2 | 83.6 |
| Exhaustive-old | 99.0 | 98.6 | 97.1 | 94.7 | 91.5 | 87.9 | 84.7 | 79.0 | 76.7 |
| Max-norm-old | 92.1 | 91.9 | 91.1 | 89.7 | 87.9 | 85.4 | 83.5 | 78.8 | 76.6 |

**Reading the table:**
- **Slow users:** stale CSI is still nearly fresh, so the conventional method does well. The DNN matches it, and slightly beats it by averaging out estimation noise.
- **Fast users:** the conventional method collapses towards random (76.7% vs 75.6% at 100 km/h). The fixed LMMSE filter helps but is tuned for the "average" speed. The DNN adapts per user and leads at every speed.

### Block error rate vs SNR (40 km/h)

At a BLER of about 1%, the DNN needs about **3 dB less SNR** than conventional selection on stale CSI (roughly 15.5 dB vs 19 dB, interpolated from the sweep).

| SNR (dB) | 12 | 14 | 16 | 18 |
|---|---:|---:|---:|---:|
| Oracle | 0.139 | 0.008 | 0.000 | 0.000 |
| **DNN (ours)** | **0.316** | **0.055** | **0.004** | **0.000** |
| LMMSE-pred | 0.495 | 0.154 | 0.027 | 0.004 |
| Exhaustive-old | 0.480 | 0.182 | 0.056 | 0.017 |

> Each value is the fraction of slots in which the chosen antennas could not support R = 8 bits/s/Hz.

---

## What the network learned

<p align="center">
  <img src="results/insight.png" alt="Learned prediction filters per speed" width="100%">
</p>

The left heatmap shows the average magnitude of the filter taps the hypernetwork produces for users at different speeds:

- **3 km/h:** weight is spread across many past slots. The channel barely changes, so the best strategy is to **average** estimates to suppress noise.
- **100 km/h:** weight concentrates on the most recent slots with large magnitudes. The network is **extrapolating** the channel's rotation forward in time.

Nobody told the network this. It discovered the classic trade-off between denoising and tracking from data. On the right, the per-antenna activation share closely matches the oracle, so the model has no bias towards particular antennas.

<p align="center">
  <img src="results/training.png" alt="Training curve" width="70%">
</p>

---

## Quick start

```bash
git clone https://github.com/<your-username>/mimo-ml-antenna-selection.git
cd mimo-ml-antenna-selection
pip install -r requirements.txt

python mimo_ml_antenna_selection.py            # full run, ~1-2 min on a laptop CPU
python mimo_ml_antenna_selection.py --quick    # smoke test, ~15 s
```

Figures and the console log are written to `results/`. A GPU is used automatically if available, but it isn't needed.

### Command-line options

| Flag | Default | Description |
|---|---|---|
| `--quick` | off | Smaller dataset and fewer epochs for a fast check |
| `--speed` | 40 | Headline evaluation speed (km/h) |
| `--snr` | 15 | Data SNR per receive antenna (dB) |
| `--delay` | 2 | CSI feedback delay in slots (1 slot = 0.5 ms) |

```bash
python mimo_ml_antenna_selection.py --speed 80 --snr 20 --delay 3
```

Everything else (antenna counts, RF chains, carrier frequency, window length, dataset size, training hyperparameters) lives in the `Config` dataclass at the top of the script.

---

## System model

### Channel

Each link is Rayleigh fading generated with the **Clarke/Jakes sum-of-sinusoids** model (M = 16 paths), which reproduces the realistic U-shaped Doppler spectrum:

$$h_{ij}(t) = \frac{1}{\sqrt{M}} \sum_{m=1}^{M} e^{\,j\left(2\pi f_D \cos\theta_m\, t + \phi_m\right)}, \qquad f_D = \frac{v}{c} f_c$$

Spatial correlation follows the **Kronecker model** with exponential correlation matrices ($\rho_{tx} = \rho_{rx} = 0.3$):

$$\mathbf{H} = \mathbf{R}_{rx}^{1/2}\, \mathbf{H}_w\, \mathbf{R}_{tx}^{1/2}, \qquad [\mathbf{R}]_{ij} = \rho^{|i-j|}$$

### Imperfect CSI

Pilot-based estimates carry Gaussian error, and the gNB only has estimates up to slot $t - D$:

$$\hat{\mathbf{H}}(t) = \mathbf{H}(t) + \mathbf{E}(t), \qquad \mathbf{E} \sim \mathcal{CN}\!\left(0, \tfrac{1}{\text{SNR}_{\text{pilot}}}\right)$$

### Capacity of a selected subset

With equal power on the K active antennas:

$$C_{\mathcal{S}} = \log_2 \det\!\left(\mathbf{I}_K + \frac{\text{SNR}}{K}\, \mathbf{H}_{\mathcal{S}}^{H} \mathbf{H}_{\mathcal{S}}\right)$$

A packet transmitted at rate R fails when $C_{\mathcal{S}} < R$. This information-theoretic outage is used as the block error rate.

### Parameters

| Parameter | Value |
|---|---|
| Antennas (TX × RX) | 8 × 2 |
| RF chains / selected antennas | 2 (28 subsets) |
| Carrier frequency | 3.5 GHz (n78 band) |
| Slot duration | 0.5 ms (NR numerology 1) |
| CSI delay | 2 slots (1 ms) |
| CSI history window | 8 slots |
| Training speeds | uniform 3–100 km/h |
| Training pilot SNR | uniform 8–25 dB |
| Training data | 600 trajectories × 191 samples ≈ 115k samples |

---

## Project structure

```
mimo-ml-antenna-selection/
├── mimo_ml_antenna_selection.py   # everything: channel, baselines, model, evaluation, plots
├── requirements.txt
├── results/
│   ├── dashboard.png              # 7-panel results overview
│   ├── insight.png                # learned filters + antenna usage
│   ├── training.png               # training curve
│   └── run_log.txt                # full console output of the reference run
├── LICENSE
└── README.md
```

Inside the script:

| Section | Contents |
|---|---|
| 1. `Config` | All parameters in one dataclass |
| 2. `MimoChannel` | Jakes + Kronecker channel, noisy estimation |
| 3. `subset_capacities` | Vectorized capacity for every antenna subset |
| 4. `make_split` | Trajectory simulation → (CSI window, future channel) samples |
| 5. `LinearPredictor` | Data-driven LMMSE / Wiener baseline |
| 6. `TapNet`, `DnnSelector` | Hypernetwork and training loop |
| 7. Evaluation | Metrics and comparison table |
| 8. Figures | Dashboard and insight plots |

---

## Limitations

Being upfront about what this is and isn't:

- **Simplified channel.** Jakes + Kronecker is a standard textbook model, not the 3GPP CDL/TDL models (TR 38.901) used in industry evaluations.
- **Single user, flat fading.** There's no multi-user scheduling, no OFDM subcarrier frequency selectivity, and no inter-cell interference.
- **Simulation only.** It hasn't been validated on measured channels or over-the-air.
- **Small system.** With 28 subsets, exhaustive search is still cheap. The bigger payoff for ML comes in massive MIMO, where exhaustive search is impossible (see the roadmap).
- **Capacity is a Shannon bound.** No practical modulation, coding or HARQ is modelled.

---

## Roadmap

- [ ] Replace the channel with 3GPP TR 38.901 CDL models (e.g. via Sionna)
- [ ] Scale to massive MIMO (e.g. 8 of 64 antennas) with learned greedy selection
- [ ] Add a genie baseline: a Wiener filter that knows the true speed
- [ ] OFDM wideband channels with per-subband selection
- [ ] Generalization tests: train on one scenario (urban) and test on another (highway)
- [ ] Package as an O-RAN near-RT RIC xApp prototype

---

## References

1. W. C. Jakes, *Microwave Mobile Communications*, Wiley, 1974. (Doppler fading model)
2. A. F. Molisch, M. Z. Win, "MIMO systems with antenna selection," *IEEE Microwave Magazine*, 2004.
3. 3GPP TR 38.843, *Study on Artificial Intelligence (AI)/Machine Learning (ML) for NR air interface*, Release 18.
4. 3GPP TR 38.901, *Study on channel model for frequencies from 0.5 to 100 GHz*.
5. J.-X. Cai, R. Zhong, Y. Li, "Antenna selection for multiple-input multiple-output systems based on deep convolutional neural networks," *PLOS ONE*, 2019.

---

## License

MIT. See [LICENSE](LICENSE).

<div align="center">
<sub>Built with Python, PyTorch, and a healthy respect for Doppler.</sub>
</div>
