# Paper card — GraphINR-IDS

**Paper:** GraphINR-IDS: Graph-Topology-Aware implicit neural reconstruction for zero-day intrusion detection in encrypted network traffic (Deepanramkumar P. & Helen Sharmila A., *Journal of King Saud University — Computer and Information Sciences*, 2026) — https://doi.org/10.1007/s44443-026-01260-x
**Reference implementation:** https://github.com/Deepan777/GraphINR-IDS

## 1. Problem (one sentence, in the operator's words)
_"We need to detect zero-day network attacks from encrypted flow metadata alone—without payload inspection, fixed temporal windows, or attack labels during training or calibration."_

## 2. Input → output
| | |
|---|---|
| Input | Directed IP flow `(srcip, dstip, Stime, m)` where `m ∈ ℝ^d` (`d = 36` full UNSW-NB15 features, `31` TLS/TCP Tier A+B, `24` QUIC/tunnel Tier A) |
| Output | Continuous reconstruction `m_hat ∈ ℝ^d`, top-`κ` standardised anomaly score `A`, binary decision `A > τ`, and per-feature `z_k` attribution |
| Training / calibration data | Benign flows only (`D_fit`, `D_val`, `D_cal` mutually disjoint); all test attack families are unseen by construction |

## 3. Method
- **Spectral Graph Encoder (`PE`)**: Build symmetrised flow-count adjacency `A_s = 0.5 (A + A^T)` from `D_fit`, compute symmetric normalised Laplacian `L_G = I - D^{-1/2} A_s D^{-1/2}`, retain `K = 32` smallest non-trivial eigenvectors with sign disambiguation (`argmax |u_k|` positive). Node `v_0 = 0` is reserved for unseen OOV endpoints (`p(v_0) = 0`). Edge coordinate: `PE(v_i, v_j) = [p(v_i) || p(v_j) || p(v_i) ⊙ p(v_j)] ∈ ℝ^96`.
- **Temporal Encoder (`TE`)**: Min-max normalise `Stime` against `D_fit` (`t = (t_raw - t_min) / (t_max - t_min)`), map through `F = 16` log-spaced frequencies in `[1 Hz, 10 kHz]` -> `[sin(2π f_k t), cos(2π f_k t)] ∈ ℝ^32`.
- **SIREN Reconstruction Network (`f_θ`)**: Joint 164-d coordinate `[PE || TE || m_tilde]` -> 6 hidden sinusoidal layers (`width = 256`, `ω_0 = 30`) + linear output layer (`d` dims).
- **Optional Refinements**:
  - *Hierarchical Frequency Decomposition (HFD)*: Dual SIREN branches (`ω_L = 10`, `ω_H = 60`) fused per-feature via an input-conditioned 3-layer MLP gate (`width = 64`).
  - *Graph-Conditioned Modulation (GCM)*: 2-layer GAT (`width = 128`) over spectral embeddings generates bounded FiLM scale/shift (`γ = 1 + 0.1 tanh(·)`, `β = 0.1 tanh(·)`) per SIREN layer.
- **Loss & Scoring**:
  - `L = J_H(δ=1) + λ_W R_W(1e-4) + λ_C R_C(0.1)` (Huber + normalised Frobenius weight decay + batch error-variance compactness).
  - Standardise residuals on `D_val`: `z_k = (e_k - μ_k) / max(σ_k, 1e-6)`; score `A = mean(top_κ(z))` with `κ = ceil(d / 4) = 9`; threshold `τ = Q_{1-α}(D_cal)` at `α = 0.05`.

## 4. Training recipe
| Setting | Paper value | Our value | Why different? |
|---|---|---|---|
| SIREN width / depth / `ω_0` | 256 / 6 / 30.0 | 256 / 6 / 30.0 | Exact match (1,983,212 params full) |
| HFD `(ω_L, ω_H)` / gate | (10, 60) / 64 | (10, 60) / 64 | Exact match |
| GCM GNN layers / width | 2 / 128 (`η = 0.1`) | 2 / 128 (`η = 0.1`) | Exact match |
| Spectral `K` / Temporal `F` | 32 / 16 (`1 Hz–10 kHz`) | 32 / 16 (`1 Hz–10 kHz`) | Exact match |
| Epochs / batch size | 50 / 1,024 | 50 / 1,024 | Exact match |
| Optimiser / LR / schedule | AdamW (`5e-5`), cosine anneal, WD `1e-4`, clip `1.0` | AdamW (`5e-5`), cosine anneal, WD `1e-4`, clip `1.0` | Exact match |
| Top-`κ` / Target FPR `α` | `ceil(d/4) = 9` / `0.05` | `ceil(d/4)` / `0.05` | Exact match |

## 5. Numbers to reproduce
| Experiment / Protocol | Paper result | Our result | Gap | Notes |
|---|---|---|---|---|
| Protocol I (UNSW-NB15 random, 5 seeds) | F1 `99.06 ± 0.12%`, AUROC `99.66 ± 0.04%`, AUPRC `99.88 ± 0.02%`, FPR `5.13 ± 0.18%` | | | `exp1_main.py` |
| Protocol I w/o GCM / w/o HFD / backbone | F1 `99.06` / `98.75` / `98.65%` | | | `exp1_main.py` |
| Encryption Tiers (A 24f / A+B 31f / A+B+C 36f) | F1 `98.94` / `98.97` / `99.14%` | | | `exp10_encryption.py` |
| Protocol II (UNSW-NB15 cross-session, +26d) | F1 `92.25 / 92.54%`, FPR `32.67 / 31.62%` | | | `exp3_generalisation.py` |
| Protocol II + Burn-in Recalibration (stats + τ) | Recall `81.28–86.35%`, AUROC up to `91.81%` | | | `exp11_recalibration.py` |
| Protocol III (CIC-IDS2017 Mon → Tue–Fri) | F1 `61.78%`, AUROC `77.37%`, FPR `4.00%` | | | `exp3_generalisation.py` |

## 6. Key assumptions & limitations from the paper
- Endpoints unseen in `D_fit` map to `v_0` (zero spectral row), causing FPR to rise sharply under endpoint churn (>10% unseen endpoints).
- Temporal coordinate aliases/degrades outside `[t_min, t_max]` (`t ≈ 830` in Protocol II -> random phase `1/sqrt(2)`).
- Threshold calibration & burn-in recalibration assume the burn-in sample is unlabelled benign traffic (no poisoning).
- Neither UNSW-NB15 nor CIC-IDS2017 carries genuine TLS/QUIC packet captures; observability is audited via Tier A/AB/ABC and sensitivity perturbations.

## 7. MLOps & Production Adaptation Plan
- **Benchmark vs. Smoke data**: `data.source: unsw_nb15` (raw CSVs / Kaggle `mrwellplease/unsw-nb15` / HF `Mouwiya/UNSW-NB15`) and `cic_ids2017` (`c01dsnap/CIC-IDS2017`) reproduce the paper; `sample` generates synthetic UNSW-schema flows for CI (<1 min).
- **One-class baseline to beat / track**: Isolation Forest & Dense Autoencoder trained/calibrated on identical benign splits.
- **Serving architecture**: Train in PyTorch (`src/model.py`), export weights + eigenvectors + precomputed GCM node features to `models/weights.npz` for pure-NumPy serving (`src/predictor.py`, zero PyTorch in Docker).
- **Drift monitoring & remediation**: Evidently monitors flow features, `oov_endpoints`, and `anomaly_score`. When chronological or condition shift raises FPR, `monitoring/recalibrate.py` refreshes both `(μ_k, σ_k)` and `τ` from a benign burn-in window (per §6.4.1).
