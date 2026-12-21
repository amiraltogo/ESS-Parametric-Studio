#!/usr/bin/env python3
"""
Results/benchmark_hybrid_3layer_regressors.py
=============================================
Gelismis Hybrid 3-Katmanli PWM (OAT + [ML Landmark-Residual] + Layer 2 Fizik)
kapsamli regresor karsilastirmasi (73 in-domain CST: 62 OAT + 11 anchor).

Not: Ortamda sklearn/lightgbm/xgboost kurulu olmadigindan (torch 2.12, scipy 1.18,
numpy 2.4 kurulu), tum regresorler matematiksel olarak birebir temiz NumPy/SciPy/PyTorch
implementasyonlariyla kurulmustur:
  1. Ridge Regression (L2 Linear)
  2. Quadratic SVR/KRR (deg=2 Poly)
  3. Cubic SVR/KRR (deg=3 Poly)
  4. RBF SVR/KRR (Gaussian Kernel)
  5. Laplacian/L1-exp KRR (Sharp Kernel)
  6. GPR (RBF Kernel, MLL-tuned)
  7. GPR (Matern-5/2 Kernel, MLL-tuned)
  8. Random Forest (Bagged Trees, 120 trees)
  9. Gradient Boosted Trees (XGBoost-style gain w/ L2 reg_lambda & shrinkage)
 10. PyTorch Compact MLP (7->32->32->5, AdamW + Weight Decay)
 11. Ensemble (RBF-SVR + Matern-GPR + Ridge)

Degerlendirme:
  - In-Domain Blind Tests (Designs A-D, n=4)
  - Zero-leakage LOAO-CV on 11 Anchors (n=11)
  - Referans: Mevcut Proposed PWM (Layers 1+2+3)
"""
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import minimize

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

def norm_p_phys(pdict):
    """Physics-aware normalized vector using r_eff instead of raw r."""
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
    """Layer 1 (OAT + delta_lm warp) + Layer 2 (exact saddle guard + energy cons. + ON-SE)."""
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

    # Layer 2: Exact empirical saddle guard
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

    # Layer 2: Passive energy conservation
    mask_pb = s11 < -1.5
    s21_phys = 10.0 * np.log10(np.maximum(1.0 - 10.0 ** (s11 / 10.0), 1e-6)) - 0.38
    s21 = np.where(mask_pb, np.minimum(s21, s21_phys), s21)

    # Layer 2: ON-SE calibration
    dh_pos = max(0.0, p_c["h"] - 3.20)
    dD_pos = max(0.0, p_c["D"] - 12.0)
    ds21_on = sum(gammas[k] * (axes[k][0]["S21_ON"] - eng.baseline_spectra["S21_ON"]) for k in act) / np.sqrt(len(act))
    on_off = -6.75 + 7.13 * (p_c["s"] - 1.0) + 0.37 * (p_c["w"] - 1.0) - 2.49 * dh_pos + 0.45 * dD_pos
    se_on = -np.clip(eng.baseline_spectra["S21_ON"] + ds21_on + on_off, -95.0, -0.5)
    return s11, s21, se_on

# =============================================================================
# REGRESSOR IMPLEMENTATIONS
# =============================================================================
def cv_folds(n, seed=42, k=5):
    rng = np.random.default_rng(seed)
    return np.array_split(rng.permutation(n), k)

def fit_pred_ridge(Xtr, Ytr, Xq):
    mu_x = Xtr.mean(axis=0); Xc = Xtr - mu_x; Xqc = Xq - mu_x
    mu_y = Ytr.mean(axis=0); Yc = Ytr - mu_y
    folds = cv_folds(len(Xtr))
    best = (1e9, 1e-2)
    for lam in [1e-4, 1e-3, 1e-2, 1e-1, 0.5, 1.0, 5.0]:
        errs = []
        for val in folds:
            tr = np.setdiff1d(np.arange(len(Xtr)), val)
            w = np.linalg.solve(Xc[tr].T @ Xc[tr] + lam * np.eye(Xc.shape[1]), Xc[tr].T @ Yc[tr])
            errs.append(np.mean(np.abs(Xc[val] @ w - Yc[val])))
        if np.mean(errs) < best[0]:
            best = (float(np.mean(errs)), lam)
    w = np.linalg.solve(Xc.T @ Xc + best[1] * np.eye(Xc.shape[1]), Xc.T @ Yc)
    return mu_y + Xqc @ w

def fit_pred_poly_krr(Xtr, Ytr, Xq, deg=3):
    folds = cv_folds(len(Xtr))
    best = (1e9, 1.0, 1e-2)
    for c in [0.5, 1.0, 2.0]:
        K = (Xtr @ Xtr.T + c) ** deg
        for lam in [1e-4, 1e-3, 1e-2, 1e-1, 1.0]:
            errs = []
            for val in folds:
                tr = np.setdiff1d(np.arange(len(Xtr)), val)
                al = np.linalg.solve(K[np.ix_(tr, tr)] + lam * np.eye(len(tr)), Ytr[tr])
                errs.append(np.mean(np.abs(K[np.ix_(val, tr)] @ al - Ytr[val])))
            if np.mean(errs) < best[0]:
                best = (float(np.mean(errs)), c, lam)
    _, c, lam = best
    al = np.linalg.solve((Xtr @ Xtr.T + c) ** deg + lam * np.eye(len(Xtr)), Ytr)
    return ((Xq @ Xtr.T + c) ** deg) @ al

def fit_pred_rbf_krr(Xtr, Ytr, Xq):
    D2 = np.sum((Xtr[:, None, :] - Xtr[None, :, :]) ** 2, axis=-1)
    folds = cv_folds(len(Xtr))
    best = (1e9, 1.0, 1e-3)
    for g in [0.25, 0.5, 1.0, 2.0, 4.0]:
        K = np.exp(-g * D2)
        for lam in [1e-4, 1e-3, 1e-2, 1e-1]:
            errs = []
            for val in folds:
                tr = np.setdiff1d(np.arange(len(Xtr)), val)
                al = np.linalg.solve(K[np.ix_(tr, tr)] + lam * np.eye(len(tr)), Ytr[tr])
                errs.append(np.mean(np.abs(K[np.ix_(val, tr)] @ al - Ytr[val])))
            if np.mean(errs) < best[0]:
                best = (float(np.mean(errs)), g, lam)
    _, g, lam = best
    al = np.linalg.solve(np.exp(-g * D2) + lam * np.eye(len(Xtr)), Ytr)
    D2q = np.sum((Xq[:, None, :] - Xtr[None, :, :]) ** 2, axis=-1)
    return np.exp(-g * D2q) @ al

def fit_pred_laplace_krr(Xtr, Ytr, Xq):
    D1 = np.sum(np.abs(Xtr[:, None, :] - Xtr[None, :, :]), axis=-1)
    folds = cv_folds(len(Xtr))
    best = (1e9, 0.5, 1e-3)
    for g in [0.1, 0.25, 0.5, 1.0, 2.0]:
        K = np.exp(-g * D1)
        for lam in [1e-4, 1e-3, 1e-2, 1e-1]:
            errs = []
            for val in folds:
                tr = np.setdiff1d(np.arange(len(Xtr)), val)
                al = np.linalg.solve(K[np.ix_(tr, tr)] + lam * np.eye(len(tr)), Ytr[tr])
                errs.append(np.mean(np.abs(K[np.ix_(val, tr)] @ al - Ytr[val])))
            if np.mean(errs) < best[0]:
                best = (float(np.mean(errs)), g, lam)
    _, g, lam = best
    al = np.linalg.solve(np.exp(-g * D1) + lam * np.eye(len(Xtr)), Ytr)
    D1q = np.sum(np.abs(Xq[:, None, :] - Xtr[None, :, :]), axis=-1)
    return np.exp(-g * D1q) @ al

def matern52(dist, ell):
    s = np.sqrt(5.0) * dist / ell
    return (1.0 + s + (s ** 2) / 3.0) * np.exp(-s)

def fit_pred_gpr(Xtr, Ytr, Xq, kernel="rbf"):
    mu = Ytr.mean(axis=0); Yc = Ytr - mu
    D = np.sqrt(np.maximum(np.sum((Xtr[:, None, :] - Xtr[None, :, :]) ** 2, axis=-1), 0.0))
    def nll(theta):
        ell, sn2 = np.exp(theta[0]), np.exp(theta[1])
        K = (np.exp(-0.5 * (D / ell) ** 2) if kernel == "rbf" else matern52(D, ell)) + sn2 * np.eye(len(Xtr))
        try:
            L = np.linalg.cholesky(K)
        except np.linalg.LinAlgError:
            return 1e12
        al = np.linalg.solve(L.T, np.linalg.solve(L, Yc))
        return 0.5 * np.sum(Yc * al) + 0.5 * Yc.shape[1] * 2.0 * np.sum(np.log(np.diag(L)))
    res = minimize(nll, np.log([0.6, 1e-3]), method="L-BFGS-B", bounds=[(-2.5, 2.5), (-9.0, -1.0)])
    ell, sn2 = float(np.exp(res.x[0])), float(np.exp(res.x[1]))
    K = (np.exp(-0.5 * (D / ell) ** 2) if kernel == "rbf" else matern52(D, ell)) + sn2 * np.eye(len(Xtr))
    al = np.linalg.solve(K, Yc)
    Dq = np.sqrt(np.maximum(np.sum((Xq[:, None, :] - Xtr[None, :, :]) ** 2, axis=-1), 0.0))
    Kq = np.exp(-0.5 * (Dq / ell) ** 2) if kernel == "rbf" else matern52(Dq, ell)
    return mu + Kq @ al

# Pure-NumPy Random Forest & XGBoost-style Regularized GBDT
class Node:
    def __init__(self, val=None, feat=None, thr=None, left=None, right=None):
        self.val, self.feat, self.thr, self.left, self.right = val, feat, thr, left, right

def build_rf_tree(X, Y, depth, max_depth, min_leaf, rng):
    if depth >= max_depth or len(X) <= 2 * min_leaf:
        return Node(val=Y.mean(axis=0))
    feats = rng.choice(X.shape[1], size=3, replace=False)
    best_sse = np.sum((Y - Y.mean(axis=0)) ** 2); best_f = best_t = None
    for fj in feats:
        vals = np.unique(X[:, fj])
        for t in 0.5 * (vals[:-1] + vals[1:]):
            lm = X[:, fj] <= t; nl = int(lm.sum())
            if nl < min_leaf or (len(X) - nl) < min_leaf:
                continue
            Yl, Yr = Y[lm], Y[~lm]
            sse = np.sum((Yl - Yl.mean(axis=0)) ** 2) + np.sum((Yr - Yr.mean(axis=0)) ** 2)
            if sse < best_sse:
                best_sse, best_f, best_t = sse, fj, t
    if best_f is None:
        return Node(val=Y.mean(axis=0))
    lm = X[:, best_f] <= best_t
    return Node(feat=best_f, thr=best_t,
                left=build_rf_tree(X[lm], Y[lm], depth + 1, max_depth, min_leaf, rng),
                right=build_rf_tree(X[~lm], Y[~lm], depth + 1, max_depth, min_leaf, rng))

def eval_node(nd, x):
    return nd.val if nd.val is not None else eval_node(nd.left if x[nd.feat] <= nd.thr else nd.right, x)

def fit_pred_rf(Xtr, Ytr, Xq, n_trees=120):
    rng = np.random.default_rng(7)
    trees = [build_rf_tree(Xtr[idx := rng.integers(0, len(Xtr), len(Xtr))], Ytr[idx], 0, 6, 2, rng) for _ in range(n_trees)]
    return np.array([np.mean([eval_node(t, x) for t in trees], axis=0) for x in Xq])

def build_xgb_tree(X, g, depth, max_depth=3, min_child=2.0, reg_lambda=2.0):
    """Exact 1-D XGBoost split gain: G_L^2/(H_L+lam) + G_R^2/(H_R+lam) - G^2/(H+lam)."""
    G_tot = float(g.sum()); H_tot = float(len(g))
    leaf_val = -G_tot / (H_tot + reg_lambda)
    if depth >= max_depth or H_tot < 2 * min_child:
        return Node(val=leaf_val)
    base_score = (G_tot ** 2) / (H_tot + reg_lambda)
    best_gain = 1e-6; best_f = best_t = None
    for fj in range(X.shape[1]):
        vals = np.unique(X[:, fj])
        for t in 0.5 * (vals[:-1] + vals[1:]):
            lm = X[:, fj] <= t; Hl = float(lm.sum()); Hr = H_tot - Hl
            if Hl < min_child or Hr < min_child:
                continue
            Gl = float(g[lm].sum()); Gr = G_tot - Gl
            gain = (Gl ** 2) / (Hl + reg_lambda) + (Gr ** 2) / (Hr + reg_lambda) - base_score
            if gain > best_gain:
                best_gain, best_f, best_t = gain, fj, t
    if best_f is None:
        return Node(val=leaf_val)
    lm = X[:, best_f] <= best_t
    return Node(feat=best_f, thr=best_t,
                left=build_xgb_tree(X[lm], g[lm], depth + 1, max_depth, min_child, reg_lambda),
                right=build_xgb_tree(X[~lm], g[~lm], depth + 1, max_depth, min_child, reg_lambda))

def fit_pred_xgb(Xtr, Ytr, Xq, n_rounds=80, lr=0.08, max_depth=3, reg_lambda=2.0):
    """Multi-output XGBoost-style GBDT (exact gain + L2 shrinkage + subsampling)."""
    rng = np.random.default_rng(11)
    n_out = Ytr.shape[1]
    preds = np.zeros((len(Xq), n_out))
    for d in range(n_out):
        y = Ytr[:, d]
        f0 = float(y.mean())
        f_tr = np.full(len(Xtr), f0)
        f_q = np.full(len(Xq), f0)
        for _ in range(n_rounds):
            sub = rng.choice(len(Xtr), size=int(0.8 * len(Xtr)), replace=False)
            grad = f_tr[sub] - y[sub]  # MSE gradient (hessian = 1)
            tr = build_xgb_tree(Xtr[sub], grad, 0, max_depth=max_depth, min_child=2.0, reg_lambda=reg_lambda)
            f_tr += lr * np.array([eval_node(tr, x) for x in Xtr])
            f_q += lr * np.array([eval_node(tr, x) for x in Xq])
        preds[:, d] = f_q
    return preds

def fit_pred_mlp_res(Xtr, Ytr, Xq):
    torch.manual_seed(42)
    mu = Ytr.mean(axis=0); sd = np.maximum(Ytr.std(axis=0), 1e-4)
    Yn = (Ytr - mu) / sd
    net = nn.Sequential(nn.Linear(7, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 5))
    opt = torch.optim.AdamW(net.parameters(), lr=8e-3, weight_decay=2e-2)
    xt = torch.tensor(Xtr, dtype=torch.float32)
    yt = torch.tensor(Yn, dtype=torch.float32)
    for _ in range(600):
        opt.zero_grad(); loss = ((net(xt) - yt) ** 2).mean(); loss.backward(); opt.step()
    net.eval()
    with torch.no_grad():
        return net(torch.tensor(Xq, dtype=torch.float32)).numpy() * sd + mu

# =============================================================================
# RUN BENCHMARK
# =============================================================================
X_tr = np.array([norm_p_phys(e["params"]) for e in eng.cst_catalog], dtype=float)
Y_res = np.array([
    lm_dict_to_arr(eng._extract_landmarks(f, np.asarray(e["spectra"]["S11_OFF"]), np.asarray(e["spectra"]["S21_OFF"])))
    - oat_landmarks(e["params"])
    for e in eng.cst_catalog
], dtype=float)

flagships = eng.get_sota_flagship_designs()
ml_by_name = {d["short_name"]: d for d in flagships if not d.get("is_cst_sim")}
cst_by_name = {d["short_name"]: d for d in flagships if d.get("is_cst_sim")}
dmap = [("Design A", "Flagship 13"), ("Design B", "Flagship 14"), ("Design C", "Flagship 15"), ("Design D", "Flagship 16")]
X_te = np.array([norm_p_phys(ml_by_name[fn]["params"]) for _, fn in dmap], dtype=float)

# Generate residual predictions for all regressors on blind tests
print("Fitting 10 residual regressors on 73 in-domain CST runs (physics-aware r_eff inputs)...")
res_preds = {
    "Ridge (Linear)":          fit_pred_ridge(X_tr, Y_res, X_te),
    "Quad-SVR/KRR (deg=2)":    fit_pred_poly_krr(X_tr, Y_res, X_te, deg=2),
    "Cubic-SVR/KRR (deg=3)":   fit_pred_poly_krr(X_tr, Y_res, X_te, deg=3),
    "RBF-SVR/KRR":             fit_pred_rbf_krr(X_tr, Y_res, X_te),
    "Laplace-KRR (L1-exp)":    fit_pred_laplace_krr(X_tr, Y_res, X_te),
    "GPR (RBF, MLL)":          fit_pred_gpr(X_tr, Y_res, X_te, kernel="rbf"),
    "GPR (Matern-5/2, MLL)":   fit_pred_gpr(X_tr, Y_res, X_te, kernel="matern52"),
    "Random Forest (120)":     fit_pred_rf(X_tr, Y_res, X_te),
    "XGBoost-style GBDT":      fit_pred_xgb(X_tr, Y_res, X_te),
    "PyTorch MLP (32-32-5)":   fit_pred_mlp_res(X_tr, Y_res, X_te),
}
res_preds["Ensemble (RBF+Mat+Rdg)"] = (res_preds["RBF-SVR/KRR"] + res_preds["GPR (Matern-5/2, MLL)"] + res_preds["Ridge (Linear)"]) / 3.0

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
    return np.mean(fc_e), f"{label:26s} | fc={np.mean(fc_e):5.1f} | BW={np.mean(bw_e):5.1f} | pbS21={np.mean(s21_e):4.2f} | pbS11={np.mean(s11_e):4.2f} | pbSE={np.mean(se_e):4.2f} | Sad={np.mean(sad_e):4.2f}"

# Reference Current Proposed PWM
pwm_specs = []
for _, fn in dmap:
    r = eng.predict_full_spectrum(ml_by_name[fn]["params"])
    pwm_specs.append((np.asarray(r["S11_OFF"]), np.asarray(r["S21_OFF"]), np.asarray(r["SE_ON"])))

lines = ["\n=== IN-DOMAIN BLIND TESTS (Designs A-D, n=4) — SIRALANMIS (fc MAE) ==="]
rows = []
for name, P in res_preds.items():
    sp = [build_hybrid_3l(ml_by_name[dmap[i][1]]["params"], P[i]) for i in range(4)]
    score, line = eval_blind("H3L: " + name, sp)
    rows.append((score, line))
ref_sc, ref_ln = eval_blind("Proposed PWM (L1+2+3)", pwm_specs)
rows.append((ref_sc, ref_ln))
rows.sort(key=lambda x: x[0])
for _, ln in rows:
    lines.append(ln)

# LOAO-CV on 11 anchors for top diverse families (fast, zero-leakage re-fit!)
lines.append("\n=== LOAO-CV (11 ANCHORS, HER KATLAMADA YENIDEN FIT) ===")
oat_idx = [i for i, e in enumerate(eng.cst_catalog) if not str(e.get("id", "")).startswith("CST_VAL_")]
anc_idx = [i for i, e in enumerate(eng.cst_catalog) if str(e.get("id", "")).startswith("CST_VAL_")]

def loao_eval(label, fit_fn):
    fc_e, bw_e, s11_e = [], [], []
    for idx in anc_idx:
        tr = oat_idx + [j for j in anc_idx if j != idx]
        e = eng.cst_catalog[idx]
        da = fit_fn(X_tr[tr], Y_res[tr], X_tr[idx:idx + 1])[0]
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
    return f"{label:26s} | LOAO fc={np.mean(fc_e):5.1f} MHz | BW={np.mean(bw_e):5.1f} MHz | pbS11={np.mean(s11_e):4.2f} dB"

for lbl, fn in [
    ("H3L: Ridge (Linear)",      fit_pred_ridge),
    ("H3L: Quad-SVR/KRR",        lambda a, b, c: fit_pred_poly_krr(a, b, c, deg=2)),
    ("H3L: Cubic-SVR/KRR",       lambda a, b, c: fit_pred_poly_krr(a, b, c, deg=3)),
    ("H3L: RBF-SVR/KRR",         fit_pred_rbf_krr),
    ("H3L: Laplace-KRR",         fit_pred_laplace_krr),
    ("H3L: GPR (Matern-5/2)",    lambda a, b, c: fit_pred_gpr(a, b, c, kernel="matern52")),
    ("H3L: XGBoost-style GBDT",  lambda a, b, c: fit_pred_xgb(a, b, c, n_rounds=50)),
]:
    lines.append(loao_eval(lbl, fn))

text = "\n".join(lines)
print(text)
(RESULTS_DIR / "hybrid_3layer_regressors_benchmark.txt").write_text(text + "\n", encoding="utf-8")
print(f"\nKaydedildi: {RESULTS_DIR / 'hybrid_3layer_regressors_benchmark.txt'}")
