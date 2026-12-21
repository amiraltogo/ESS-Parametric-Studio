# ESS Parametric Design Studio

Interactive, zero-install browser interface and reproducible benchmarks for **Physics-Informed Pole-Warped Macromodeling (PWM)** of wideband dual-layer PIN-diode Energy Selective Surfaces (ESSs).

## Live Demo

**[Open ESS Parametric Design Studio →](https://amiraltogo.github.io/ESS-Parametric-Studio/)**

No installation required — runs directly in your browser (or download the repository and open `index.html` locally).

- Switch between **EN / TR** at the top right.
- Adjust all 7 geometric parameters `[a, b, s, r, w, D, h]` with live 4-view geometry and 0–5 GHz `S11`/`S21` prediction (`< 1 ms`).
- Run target-driven inverse synthesis and export CST parameter (`.par`), VBA macro (`.bas`), and S-parameter (`.csv`) files.

## Repository Structure

```
ESS-Parametric-Studio/
├── index.html                          # Standalone client-side studio (default EN)
├── src/
│   └── ess_ml_engine.py                # Three-layer PWM engine
├── data/
│   ├── ESS2 Artifical New Data.csv     # 62-run OAT CST dataset (0–5 GHz)
│   └── models/ess_generative_surrogate.npz
├── benchmarks/                         # PyTorch, scikit-learn, XGBoost, LightGBM scripts & logs
├── exports_templates/                  # Example CST .par / .bas templates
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

## Privacy Note

This repository is completely standalone and contains only the files listed above.

## Citation

Please cite the accompanying manuscript once published (BibTeX and DOI to be added upon acceptance).
