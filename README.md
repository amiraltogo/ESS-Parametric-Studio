# ESS Parametric Design Studio

Interactive, zero-install browser interface and reproducible benchmarks for **Physics-Informed Pole-Warped Macromodeling (PWM)** of wideband dual-layer PIN-diode Energy Selective Surfaces (ESSs).

## Live Demo

**[Open ESS Parametric Design Studio →](https://amiraltogo.github.io/ESS-Parametric-Studio/)**

Runs **100% client-side in your browser** in `< 1 ms` per candidate — no installation, backend, or solver required.

- **Real Layer 3 ML Residual Calibration in the Browser:** Toggle directly in the header between:
  - **`L1+L2+L3 · Ensemble`** *(default)* — exact exported weights of `Matérn-5/2 GPR + GBDT + ExtraTrees` trained on the 73 in-domain CST runs.
  - **`L1+L2 (No ML Calibration)`** — pure five-landmark pole warping + embedded EM physics invariants.
- **Automatic OOD Inverse Synthesis:** Queries outside the `1.95–3.15 GHz` in-domain band (e.g., `4.0 GHz` C-band) automatically activate OOD Maxwell scaling (`α_d = 0.535`) to synthesize scaled candidate geometries on target.
- Switch between **EN / TR** at the top right.
- Adjust all 7 geometric parameters `[a, b, s, r, w, D, h]` with live 4-view geometry and 0–5 GHz `S11`/`S21`/`SE` prediction.
- Run target-driven inverse synthesis and export CST parameter (`.par`), VBA macro (`.bas`), and S-parameter (`.csv`) files.

## Three-Layer Architecture (`L1 → L1+L2 → L1+L2+L3`)

1. **Layer 1 — Five-Landmark Spectral Pole Warping:** Aligns 62 one-at-a-time (OAT) CST sweeps across `[f_l3, f_r1, f_m, f_r2, f_h3]` prior to damped additive perturbation, eliminating fixed-grid resonance smearing.
2. **Layer 2 — Embedded EM Physics Invariants:** Applies effective side-cutout coupling (`r_eff`, `γ_r`), empirical pole-separation mid-band saddle guard (`S11,sad`), passive power conservation (`|S11|² + |S21|² ≤ 1`), and ON-state shielding offset calibrated from the 12 multi-parameter CST anchors.
3. **Layer 3 — Regularized Five-Landmark ML Residual Calibration:** Predicts the residual shift between uncalibrated OAT landmarks and full-wave CST landmarks using regularized tree and kernel learners (`LightGBM`, `XGBoost`, and equal-weight `Ensemble`).

## Benchmark Summary

| Regime | Variant | $f_{c,S11}$ MAE [MHz] | $S_{11}$ BW MAE [MHz] | PB $S_{11}$ MAE [dB] |
|---|---|---:|---:|---:|
| **LOAO-CV (Anchors 1–11, n=11)** | L1 | 92.7 | 85.5 | 5.75 |
| **LOAO-CV (Anchors 1–11, n=11)** | L1+L2 | 63.6 | 71.8 | 4.15 |
| **LOAO-CV (Anchors 1–11, n=11)** | **L1+L2+L3 (`LightGBM`)** | 35.3 | 63.6 | **3.22** |
| **LOAO-CV (Anchors 1–11, n=11)** | **L1+L2+L3 (`XGBoost`)** | 37.5 | **57.3** | 3.48 |
| **LOAO-CV (Anchors 1–11, n=11)** | **L1+L2+L3 (Ensemble)** | **32.9** | 63.6 | 3.57 |
| **In-Domain Blind (`A–D`, n=4)** | Unwarped OAT | 314.8 | 571.2 | 11.56 |
| **In-Domain Blind (`A–D`, n=4)** | `PCA(10) + Ridge` (compressed) | 92.5 | 112.5 | 5.86 |
| **In-Domain Blind (`A–D`, n=4)** | L1 | 129.0 | 73.8 | 6.38 |
| **In-Domain Blind (`A–D`, n=4)** | L1+L2 | 33.5 | **55.0** | 2.99 |
| **In-Domain Blind (`A–D`, n=4)** | **L1+L2+L3 (Ensemble)** | **31.2** | 57.5 | **2.54** |
| **All Blind incl. OOD (`A–F`, n=6)** | `PCA(10) + Ridge` (compressed) | 224.3 | 243.3 | 8.03 |
| **All Blind incl. OOD (`A–F`, n=6)** | L1+L2 | **32.3** | **43.3** | 3.58 |
| **All Blind incl. OOD (`A–F`, n=6)** | **L1+L2+L3 (Ensemble → OOD)** | 33.8 | 49.2 | **2.97** |

*(All OOD rows use the single fixed $\alpha_d = 0.535$, inverse-homothetic mapping with $D_{\mathrm{ref}} = 12.0$~mm, and local OAT $h$-axis boundary tangent when $h/\kappa > 4.00$~mm.)*

## Repository Structure

```
ESS-Parametric-Studio/
├── index.html                               # Standalone client-side studio (EN default, L3 toggle + OOD synthesis)
├── src/
│   └── ess_ml_engine.py                     # Three-layer PWM + L3 Ensemble engine (zero-hardcoding OOD)
├── data/
│   ├── ESS2_OAT_CST_Data.csv                # 62-run OAT CST dataset (0–5 GHz, OFF + ON)
│   ├── cst_validation/
│   │   ├── anchors/                         # 12 multi-parameter CST anchors (Anchor01–Anchor12)
│   │   └── blind_tests/                     # 6 unseen CST blind tests (DesignA–DesignF)
│   └── models/
│       ├── ess_generative_surrogate.npz     # Pre-built OAT surrogate
│       └── l3_ensemble.json                 # Exact exported Matérn-5/2 GPR + GBDT + ExtraTrees weights
├── benchmarks/                              # Reproducible ML benchmark scripts & logs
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
