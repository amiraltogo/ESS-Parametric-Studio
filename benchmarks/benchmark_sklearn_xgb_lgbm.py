#!/usr/bin/env python3
"""
Results/benchmark_sklearn_xgb_lgbm.py
=====================================
Gercek scikit-learn (1.10), XGBoost (3.4) ve LightGBM (4.7) kutuphaneleri ile
Hybrid 3-Katmanli PWM (OAT + [ML 5-Landmark Residual] + Layer 2 Fizik)
kapsamli regresor karsilastirmasi.

Kullanim:
    python3 Results/benchmark_sklearn_xgb_lgbm.py
"""
import sys
import warnings
from pathlib import Path
import numpy as np

warnings.filterwarnings("ignore")

from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVR
from sklearn.linear_model import Ridge, ElasticNet
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, Matern, WhiteKernel, ConstantKernel
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except Exception as _e:
    HAS_XGB = False
    print(f"[INFO] XGBoost yuklenemedi (OpenMP/libomp eksik): {type(_e).__name__}")
try:
    from lightgbm import LGBMRegressor
    HAS_LGB = True
except Exception as _e:
    HAS_LGB = False
    print(f"[INFO] LightGBM yuklenemedi (OpenMP/libomp eksik): {type(_e).__name__}")

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "SourceCode"))

from ess_ml_engine import ESSGenerativeMLEngine, PARAM_KEYS, PARAM_SPEC, BASELINE_DICT

eng = ESSGenerativeMLEngine()
f = eng.freqs
mins = np.array([p["min"] for p in PARAM_SPEC], dtype=float)
maxs = np.array([p["max"] for p in PARAM_SPEC], dtype=float)
span = maxs - mins
LM_KEYS = ["f_l3", "f_l1", "f_mid", "f_h1", "f_h3"]

def get_r_eff_gamma(p):
    p_c = {sp["key"]: max(sp["min"], min(sp["max"], float(p[sp["key"]]))) for sp in PARAM_SPEC}
    d_cut = p_c["r"] - 0.5 * p_c["D"]
    r_eff = float(np.clip(p_c["r"] - 0.5 * (p_c["D"] - 12.0), 6.20, 8.30))
    gamma_r = 1.0 if r_eff >= 6.2001 else float(np.clip(d_cut / 0.20, 0.0, 1.0))
    return p_c, r_eff, gamma_r

def feat_phys(pdict):
    """Physics-aware 7-D input vector using r_eff instead of raw r."""
    p_c, r_eff, _ = get_r_eff_gamma(pdict)
    p_eff = dict(p_c); p_eff["r"] = r_eff
    return np.array([(float(p_eff[k]) - mins[i]) / span[i] for i, k in enumerate(PARAM_KEYS)], dtype=float)

def lm_dict_to_arr(lm):
    return np.array([lm[k] for k in LM_KEYS], dtype=float)

def arr_to_lm_dict(arr):
    v = np.asarray(arr, dtype=float).copy()
    v[0] = float(np.clip(v[0], 0.35, 4.65))
    for i in range(1, 5):
        v[i] = max(v[i], v[i - 1] + 0.04)
    if v[4] > 4.96:
        v[4] = 4.96
        for i in range(3, -1, -1):
            v[i] = min(v[i], v[i + 1] - 0.04)
    v[2] = 0.5 * (v[1] + v[3])
    return {k: float(v[i]) for i, k in enumerate(LM_KEYS)}

def oat_landmarks(pdict):
    p_c, r_eff, gamma_r = get_r_eff_gamma(pdict)
    p_eff = dict(p_c); p_eff["r"] = r_eff
    act = [k for k in PARAM_KEYS if abs(p_eff[k] - BASELINE_DICT[k]) > 1e-4]
    b = lm_dict_to_arr(eng.baseline_landmarks)
    if not act:
        return b
    al = 0.94 if len(act) > 1 else 1.0
    delta = np.zeros(5)
    for k in act:
        _, lm_k = eng._interpolate_1d_axis(k, p_eff[k])
        gk = gamma_r if k == "r" else 1.0
        delta += gk * (lm_dict_to_arr(lm_k) - b)
    return b + al * delta

def build_hybrid_3l(pdict, delta_lm):
    p_c, r_eff, gamma_r = get_r_eff_gamma(pdict)
    p_eff = dict(p_c); p_eff["r"] = r_eff
    act = [k for k in PARAM_KEYS if abs(p_eff[k] - BASELINE_DICT[k]) > 1e-4]
    if not act:
        return (eng.baseline_spectra["S11_OFF"].copy(),
                eng.baseline_spectra["S21_OFF"].copy(),
                -eng.baseline_spectra["S21_ON"].copy())
    axes = {k: eng._interpolate_1d_axis(k, p_eff[k]) for k in act}
    gammas = {k: (gamma_r if k == "r" else 1.0) for k in act}
    comb = arr_to_lm_dict(oat_landmarks(pdict) + np.asarray(delta_lm, dtype=float))

    bw_s11 = eng._warp_spectrum(f, eng.baseline_spectra["S11_OFF"], eng.baseline_landmarks, comb)
    bw_s21 = eng._warp_spectrum(f, eng.baseline_spectra["S21_OFF"], eng.baseline_landmarks, comb)
    ds11 = sum(gammas[k] * (eng._warp_spectrum(f, axes[k][0]["S11_OFF"], axes[k][1], comb) - bw_s11) for k in act)
    ds21 = sum(gammas[k] * (eng._warp_spectrum(f, axes[k][0]["S21_OFF"], axes[k][1], comb) - bw_s21) for k in act)

    beta = np.clip((bw_s21 + 3.0) / 2.2, 0.0, 1.0)
    sigma_on = 1.0 / np.sqrt(len(act))
    s11 = np.clip(bw_s11 + 0.85 * ds11, -42.0, -0.01)
    s21 = np.clip(bw_s21 + (0.90 * beta + sigma_on * (1.0 - beta)) * ds21, -102.0, -0.05)

    _, _, _, _, s_phys = eng._predict_true_pole_saddle(p_c)
    f_l1, f_h1 = comb["f_l1"], comb["f_h1"]
    fc_c = 0.5 * (f_l1 + f_h1)
    bw_poles = max(0.05, f_h1 - f_l1)
    btw = (f >= f_l1) & (f <= f_h1)
    if np.any(btw):
        s_cur = float(np.max(s11[btw]))
        if s_phys > s_cur + 0.15:
            sig_sad = max(0.12, 0.28 * bw_poles)
            s11 = np.clip(s11 + (s_phys - s_cur) * np.exp(-0.5 * ((f - fc_c) / sig_sad) ** 2), -42.0, -0.01)

    mask_pb = s11 < -1.5
    s21_phys = 10.0 * np.log10(np.maximum(1.0 - 10.0 ** (s11 / 10.0), 1e-6)) - 0.38
    s21 = np.where(mask_pb, np.minimum(s21, s21_phys), s21)

    dh_pos = max(0.0, p_c["h"] - 3.20)
    dD_pos = max(0.0, p_c["D"] - 12.0)
    ds21_on = sum(gammas[k] * (axes[k][0]["S21_ON"] - eng.baseline_spectra["S21_ON"]) for k in act) / np.sqrt(len(act))
    on_off = -6.75 + 7.13 * (p_c["s"] - 1.0) + 0.37 * (p_c["w"] - 1.0) - 2.49 * dh_pos + 0.45 * dD_pos
    se_on = -np.clip(eng.baseline_spectra["S21_ON"] + ds21_on + on_off, -95.0, -0.5)
    return s11, s21, se_on

def make_models():
    d = {
        "Linear SVR (sklearn)":       lambda: make_pipeline(StandardScaler(), MultiOutputRegressor(SVR(kernel="linear", C=1.0, epsilon=0.005))),
        "Quadratic SVR (deg=2)":      lambda: make_pipeline(StandardScaler(), MultiOutputRegressor(SVR(kernel="poly", degree=2, C=1.0, epsilon=0.005))),
        "Cubic SVR (deg=3)":          lambda: make_pipeline(StandardScaler(), MultiOutputRegressor(SVR(kernel="poly", degree=3, C=1.0, epsilon=0.005))),
        "RBF SVR (sklearn)":          lambda: make_pipeline(StandardScaler(), MultiOutputRegressor(SVR(kernel="rbf", C=1.0, epsilon=0.005))),
        "GPR (RBF + White)":          lambda: make_pipeline(StandardScaler(), MultiOutputRegressor(
            GaussianProcessRegressor(kernel=ConstantKernel(0.05) * RBF(1.5) + WhiteKernel(1e-4), n_restarts_optimizer=2, random_state=42))),
        "GPR (Matern-5/2 + White)":   lambda: make_pipeline(StandardScaler(), MultiOutputRegressor(
            GaussianProcessRegressor(kernel=ConstantKernel(0.05) * Matern(1.5, nu=2.5) + WhiteKernel(1e-4), n_restarts_optimizer=2, random_state=42))),
        "Ridge (alpha=1.0)":          lambda: make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "ElasticNet (sklearn)":       lambda: make_pipeline(StandardScaler(), MultiOutputRegressor(ElasticNet(alpha=0.005, l1_ratio=0.3, random_state=42))),
        "RandomForest (sklearn)":     lambda: RandomForestRegressor(n_estimators=200, max_depth=8, min_samples_leaf=2, random_state=42),
        "ExtraTrees (sklearn)":       lambda: ExtraTreesRegressor(n_estimators=200, max_depth=10, min_samples_leaf=1, random_state=42),
        "GradientBoosting (sklearn)": lambda: MultiOutputRegressor(GradientBoostingRegressor(n_estimators=100, learning_rate=0.08, max_depth=3, random_state=42)),
        "MLPRegressor (sklearn)":     lambda: make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(32, 32), activation="tanh", alpha=0.05, max_iter=1000, random_state=42)),
    }
    if HAS_XGB:
        d["XGBoost (3.4.1)"] = lambda: MultiOutputRegressor(XGBRegressor(n_estimators=120, learning_rate=0.06, max_depth=3, reg_lambda=2.0, subsample=0.85, colsample_bytree=0.85, verbosity=0, random_state=42))
    if HAS_LGB:
        d["LightGBM (4.7.0)"] = lambda: MultiOutputRegressor(LGBMRegressor(n_estimators=120, learning_rate=0.06, max_depth=3, num_leaves=7, min_child_samples=4, reg_lambda=2.0, subsample=0.85, verbose=-1, random_state=42))
    return d

X_tr = np.array([feat_phys(e["params"]) for e in eng.cst_catalog], dtype=float)
Y_res = np.array([
    lm_dict_to_arr(eng._extract_landmarks(f, np.asarray(e["spectra"]["S11_OFF"]), np.asarray(e["spectra"]["S21_OFF"])))
    - oat_landmarks(e["params"])
    for e in eng.cst_catalog
], dtype=float)

flagships = eng.get_sota_flagship_designs()
ml_by_name = {d["short_name"]: d for d in flagships if not d.get("is_cst_sim")}
cst_by_name = {d["short_name"]: d for d in flagships if d.get("is_cst_sim")}
dmap = [("Design A", "Flagship 13"), ("Design B", "Flagship 14"), ("Design C", "Flagship 15"), ("Design D", "Flagship 16")]
X_te = np.array([feat_phys(ml_by_name[fn]["params"]) for _, fn in dmap], dtype=float)

def eval_blind(label, specs):
    fc_e, bw_e, s21_e, s11_e, se_e, sad_e = [], [], [], [], [], []
    for i, (_, fn) in enumerate(dmap):
        dc = cst_by_name[fn]
        s11_c = np.asarray(dc["spectra"]["S11_OFF"]); s21_c = np.asarray(dc["spectra"]["S21_OFF"]); se_c = -np.asarray(dc["spectra"]["S21_ON"])
        pm = (f >= 0.5) & (s11_c <= -9.95)
        s11_p, s21_p, se_p = specs[i]
        _, _, bwc, fcc = eng._largest_contiguous_band(f, pm)
        _, _, bwp, fcp = eng._largest_contiguous_band(f, (f >= 0.5) & (s11_p <= -9.95))
        fc_e.append(abs(fcp - fcc) * 1000.0)
        bw_e.append(abs(bwp - bwc) * 1000.0)
        s21_e.append(float(np.mean(np.abs(s21_c[pm] - s21_p[pm]))))
        s11_e.append(float(np.mean(np.abs(s11_c[pm] - s11_p[pm]))))
        se_e.append(float(np.mean(np.abs(se_c[pm] - se_p[pm]))))
        mp = eng.compute_spectrum_metrics(f, s11_p, s21_p, np.zeros_like(s11_p), -se_p, ml_by_name[fn]["params"])
        sad_e.append(abs(mp["s11_saddle_max_db"] - dc["metrics"]["s11_saddle_max_db"]))
    return np.mean(fc_e), f"{label:28s} | fc={np.mean(fc_e):5.1f} | BW={np.mean(bw_e):5.1f} | pbS21={np.mean(s21_e):4.2f} | pbS11={np.mean(s11_e):4.2f} | pbSE={np.mean(se_e):4.2f} | Sad={np.mean(sad_e):4.2f}"

pwm_specs = []
for _, fn in dmap:
    r = eng.predict_full_spectrum(ml_by_name[fn]["params"])
    pwm_specs.append((np.asarray(r["S11_OFF"]), np.asarray(r["S21_OFF"]), np.asarray(r["SE_ON"])))

models = make_models()
rows = []
preds_cache = {}
print("Gercek sklearn / XGBoost / LightGBM modelleri 73 CST verisinde egitiliyor...")
for name, factory in models.items():
    mdl = factory()
    mdl.fit(X_tr, Y_res)
    P = mdl.predict(X_te)
    preds_cache[name] = P
    sp = [build_hybrid_3l(ml_by_name[dmap[i][1]]["params"], P[i]) for i in range(4)]
    sc, ln = eval_blind(name, sp)
    rows.append((sc, ln))

# Top-3 Ensemble (GPR Matern + GradientBoosting + ExtraTrees)
P_ens = (preds_cache["GPR (Matern-5/2 + White)"] + preds_cache["GradientBoosting (sklearn)"] + preds_cache["ExtraTrees (sklearn)"]) / 3.0
sp_ens = [build_hybrid_3l(ml_by_name[dmap[i][1]]["params"], P_ens[i]) for i in range(4)]
rows.append(eval_blind("Ensemble (Mat+GBDT+ET)", sp_ens))

# Reference PWM
rows.append(eval_blind("Proposed PWM (L1+2+3)", pwm_specs))
rows.sort(key=lambda x: x[0])

lines = ["=== GERCEK SKLEARN / XGBOOST / LIGHTGBM BENCHMARK (IN-DOMAIN: Designs A-D, n=4) ==="]
for _, ln in rows:
    lines.append(ln)

# LOAO-CV on 11 anchors
oat_idx = [i for i, e in enumerate(eng.cst_catalog) if not str(e.get("id", "")).startswith("CST_VAL_")]
anc_idx = [i for i, e in enumerate(eng.cst_catalog) if str(e.get("id", "")).startswith("CST_VAL_")]

lines.append("\n=== GERCEK LOAO-CV (11 ANCHORS, HER KATLAMADA YENIDEN FIT) ===")
loao_rows = []
for name in [
    "Cubic SVR (deg=3)",
    "RBF SVR (sklearn)",
    "GPR (Matern-5/2 + White)",
    "RandomForest (sklearn)",
    "ExtraTrees (sklearn)",
    "GradientBoosting (sklearn)",
    "MLPRegressor (sklearn)",
] + (["XGBoost (3.4.1)"] if HAS_XGB else []) + (["LightGBM (4.7.0)"] if HAS_LGB else []):
    factory = models[name]
    fc_e, bw_e, s11_e = [], [], []
    for idx in anc_idx:
        tr = oat_idx + [j for j in anc_idx if j != idx]
        e = eng.cst_catalog[idx]
        mdl = factory()
        mdl.fit(X_tr[tr], Y_res[tr])
        da = mdl.predict(X_tr[idx:idx + 1])[0]
        sp = build_hybrid_3l(e["params"], da)
        s11_c = np.asarray(e["spectra"]["S11_OFF"]); s21_c = np.asarray(e["spectra"]["S21_OFF"])
        pm = (f >= 0.5) & (s11_c <= -10.0)
        if np.sum(pm) < 5:
            pm = (f >= 0.5) & (s21_c >= -3.0)
        _, _, bwc, fcc = eng._largest_contiguous_band(f, (f >= 0.5) & (s11_c <= -10.0))
        _, _, bwp, fcp = eng._largest_contiguous_band(f, (f >= 0.5) & (sp[0] <= -10.0))
        if bwc == 0:
            _, _, bwc, fcc = eng._largest_contiguous_band(f, (f >= 0.5) & (s21_c >= -3.0))
            _, _, bwp, fcp = eng._largest_contiguous_band(f, (f >= 0.5) & (sp[1] >= -3.0))
        elif bwp == 0:
            _, _, bwp, fcp = eng._largest_contiguous_band(f, (f >= 0.5) & (sp[1] >= -3.0))
        fc_e.append(abs(fcp - fcc) * 1000.0)
        bw_e.append(abs(bwp - bwc) * 1000.0)
        s11_e.append(float(np.mean(np.abs(s11_c[pm] - sp[0][pm]))))
    loao_rows.append((np.mean(fc_e), f"{name:28s} | LOAO fc={np.mean(fc_e):5.1f} MHz | BW={np.mean(bw_e):5.1f} MHz | pbS11={np.mean(s11_e):4.2f} dB"))

loao_rows.sort(key=lambda x: x[0])
for _, ln in loao_rows:
    lines.append(ln)

out = "\n".join(lines)
print(out)
(RESULTS_DIR / "sklearn_xgb_lgbm_benchmark.txt").write_text(out + "\n", encoding="utf-8")
print(f"\nKaydedildi: {RESULTS_DIR / 'sklearn_xgb_lgbm_benchmark.txt'}")
