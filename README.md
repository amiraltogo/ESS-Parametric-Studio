# ESS Parametric Design Studio

Interactive, zero-install browser interface and reproducible benchmarks for **Physics-Informed Pole-Warped Macromodeling (PWM)** of wideband dual-layer PIN-diode Energy Selective Surfaces (ESSs).

## Live Demo

**[Open ESS Parametric Design Studio →](https://amiraltogo.github.io/ESS-Parametric-Studio/)**

Runs **100% client-side in your browser** in `< 1 ms` per candidate — no installation, backend, or solver required.

- **Real Layer 3 ML Residual Calibration in the Browser:** Toggle directly in the header between:
  - **`L1+L2+L3 · Ensemble (Mat+GBDT+ET)`** *(default)* — exact exported weights of `GPR (Matérn-5/2 + White)` + `GradientBoostingRegressor` + `ExtraTreesRegressor` trained on the 73 in-domain CST runs (`0.002 MHz` parity with `scikit-learn`).
  - **`L1+L2 · Physics Only`** — pure five-landmark pole warping + embedded EM physics invariants (no local RBF fallback).
- Switch between **EN / TR** at the top right.
- Adjust all 7 geometric parameters `[a, b, s, r, w, D, h]` with live 4-view geometry and 0–5 GHz `S11`/`S21`/`SE` prediction.
- Run target-driven inverse synthesis and export CST parameter (`.par`), VBA macro (`.bas`), and S-parameter (`.csv`) files.

## Three-Layer Architecture (`L1 → L1+L2 → L1+L2+L3`)

1. **Layer 1 — Five-Landmark Spectral Pole Warping:** Aligns 62 one-at-a-time (OAT) CST sweeps across `[f_l3, f_r1, f_m, f_r2, f_h3]` prior to damped additive perturbation, eliminating fixed-grid resonance smearing.
2. **Layer 2 — Embedded EM Physics Invariants:** Applies effective side-cutout coupling (`r_eff`, `γ_r`), empirical pole-separation mid-band saddle guard (`S11,sad`), passive power conservation (`|S11|² + |S21|² ≤ 1`), and ON-state shielding offset calibrated from the 12 multi-parameter CST anchors.
3. **Layer 3 — Regularized Five-Landmark ML Residual Calibration:** Predicts the residual shift between uncalibrated OAT landmarks and full-wave CST landmarks using regularized `scikit-learn`, `XGBoost`, and `LightGBM` learners. *(Earlier distance-gated local Gaussian residual blending has been retired from both the engine and the browser studio.)*

## Benchmark Summary

| Regime | Variant | $f_{c,S11}$ MAE [MHz] | $S_{11}$ BW MAE [MHz] | PB $S_{11}$ MAE [dB] |
|---|---|---:|---:|---:|
| **In-Domain Blind (`A–D`, n=4)** | Unwarped OAT | 314.8 | 571.2 | 11.56 |
| **In-Domain Blind (`A–D`, n=4)** | L1 (Pole Warp Only) | 129.0 | 73.8 | 6.38 |
| **In-Domain Blind (`A–D`, n=4)** | L1+L2 (Physics Only) | 33.5 | **55.0** | 2.99 |
| **In-Domain Blind (`A–D`, n=4)** | **L1+L2+L3 (Ensemble: Mat+GBDT+ET)** | **31.2** | 57.5 | **2.54** |
| **All Blind incl. OOD (`A–F`, n=6)** | L1+L2 (Maxwell OOD, $\alpha_d=0.503$) | 51.5 | 100.0 | 3.68 |
| **All Blind incl. OOD (`A–F`, n=6)** | **L1+L2+L3 (Ensemble → OOD, $\alpha_d=0.535$)** | **44.3** | **86.7** | **3.30** |
| **LOAO-CV (Anchors 1–11, n=11)** | L1 (Pole Warp Only) | 92.7 | 85.5 | 5.75 |
| **LOAO-CV (Anchors 1–11, n=11)** | L1+L2 (10-Anchor Refit) | 63.6 | 71.8 | 4.15 |
| **LOAO-CV (Anchors 1–11, n=11)** | **L1+L2+L3 (`LightGBM` 4.7.0)** | **35.3** | 63.6 | **3.22** |
| **LOAO-CV (Anchors 1–11, n=11)** | **L1+L2+L3 (`XGBoost` 3.4.1)** | 37.5 | **57.3** | 3.48 |

## Repository Structure

```
ESS-Parametric-Studio/
├── index.html                               # Standalone client-side studio (EN default, live L3 Ensemble)
├── src/
│   └── ess_ml_engine.py                     # Three-layer PWM + L3 ML Ensemble engine (no RBF)
├── data/
│   ├── ESS2 Artifical New Data.csv          # 62-run OAT CST dataset (0–5 GHz)
│   └── models/
│       ├── ess_generative_surrogate.npz     # Pre-built OAT surrogate
│       └── l3_ensemble.json                 # Exact exported GPR Matérn-5/2 + GBDT + ExtraTrees weights
├── benchmarks/                              # PyTorch, scikit-learn, XGBoost, LightGBM scripts & logs
├── exports_templates/                       # Example CST .par / .bas templates
├── requirements.txt
├── LICENSE
└── README.md
```

## Reproducing Benchmarks

```bash
pip install -r requirements.txt
python3 benchmarks/train_and_evaluate_pwm_vs_pytorch.py
python3 benchmarks/benchmark_sklearn_xgb_lgbm.py
```

## Citation

Please cite the accompanying manuscript once published (BibTeX and DOI to be added upon acceptance).
