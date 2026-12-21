#!/usr/bin/env python3
"""
Results/test_regressed_landmarks_pwm.py
=======================================
73 egitim CST verisi (62 OAT + 11 anchor) uzerinde:
  - 5-noktali landmarklar: [f_l3, f_r1, f_m, f_r2, f_h3]
  - 7-noktali landmarklar: [f_l10s21, f_l3, f_r1, f_m, f_r2, f_h3, f_h10s21]
dogrudan regresyon (Cubic SVR/KRR, RBF SVR/KRR, Random Forest, GPR) ve
hibrit artik regresyon (OAT + RBF/Ridge Residual) ile tahmin edilip,
tahmin edilen kutuplar etrafinda fiziksel bukumlu (pole-warped) model
kurularak kor testlerde (Designs A-D ve Designs A-F) olculur.
"""
import sys
from pathlib import Path
import numpy as np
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

def norm_p(pdict):
    return np.array([(float(pdict[k]) - mins[i]) / span[i] for i, k in enumerate(PARAM_KEYS)], dtype=float)

def extract_lm_k(freqs, s11, s21, k=5):
    lm5 = eng._extract_landmarks(freqs, s11, s21)
    arr5 = [lm5["f_l3"], lm5["f_l1"], lm5["f_mid"], lm5["f_h1"], lm5["f_h3"]]
    if k == 5:
        return np.array(arr5, dtype=float)
    # 7-landmark: add lower & upper -10 dB S21 skirt points around passband
    rf = freqs >= 0.30
    mask10 = rf & (s21 >= -10.0)
    if np.any(mask10):
        idx = np.where(mask10)[0]
        f_l10 = float(freqs[idx[0]])
        f_h10 = float(freqs[idx[-1]])
    else:
        f_l10 = max(0.25, arr5[0] - 0.35)
        f_h10 = min(4.98, arr5[-1] + 0.35)
    # Strictly monotone 7-landmark vector
    f_l10 = float(np.clip(min(f_l10, arr5[0] - 0.04), 0.15, 4.70))
    f_h10 = float(np.clip(max(f_h10, arr5[-1] + 0.04), f_l10 + 0.25, 4.98))
    return np.array([f_l10, arr5[0], arr5[1], arr5[2], arr5[3], arr5[4], f_h10], dtype=float)

def enforce_monotone_lm(vec):
    v = np.asarray(vec, dtype=float).copy()
    v[0] = float(np.clip(v[0], 0.15, 4.65))
    for i in range(1, len(v)):
        v[i] = max(v[i], v[i - 1] + 0.03)
    if v[-1] > 4.98:
        v[-1] = 4.98
        for i in range(len(v) - 2, -1, -1):
            v[i] = min(v[i], v[i + 1] - 0.03)
    return v

def warp_spec_k(freqs, spec, lm_src, lm_dst):
    k_src = np.concatenate([[0.0], enforce_monotone_lm(lm_src), [5.0]])
    k_dst = np.concatenate([[0.0], enforce_monotone_lm(lm_dst), [5.0]])
    src_f = np.interp(freqs, k_dst, k_src)
    return np.interp(src_f, freqs, spec)

def build_warped_physics_from_lm(pdict, lm_dst, lm_base, k=5):
    """Given predicted k landmarks, warp baseline + OAT amplitude deltas & enforce energy conservation."""
    p_c = {sp["key"]: max(sp["min"], min(sp["max"], float(pdict[sp["key"]]))) for sp in PARAM_SPEC}
    r_eff = float(np.clip(p_c["r"] - 0.5 * (p_c["D"] - 12.0), 6.20, 8.30))
    d_cut = p_c["r"] - 0.5 * p_c["D"]
    gamma_r = 1.0 if r_eff >= 6.2001 else float(np.clip(d_cut / 0.20, 0.0, 1.0))
    p_eff = dict(p_c); p_eff["r"] = r_eff
    act = [key for key in PARAM_KEYS if abs(p_eff[key] - BASELINE_DICT[key]) > 1e-4]
    if not act:
        return eng.baseline_spectra["S11_OFF"].copy(), eng.baseline_spectra["S21_OFF"].copy()

    bw11 = warp_spec_k(f, eng.baseline_spectra["S11_OFF"], lm_base, lm_dst)
    bw21 = warp_spec_k(f, eng.baseline_spectra["S21_OFF"], lm_base, lm_dst)
    ds11 = np.zeros_like(bw11)
    ds21 = np.zeros_like(bw21)
    for key in act:
        s_k, _ = eng._interpolate_1d_axis(key, p_eff[key])
        lm_k = extract_lm_k(f, s_k["S11_OFF"], s_k["S21_OFF"], k=k)
        gk = gamma_r if key == "r" else 1.0
        ds11 += gk * (warp_spec_k(f, s_k["S11_OFF"], lm_k, lm_dst) - bw11)
        ds21 += gk * (warp_spec_k(f, s_k["S21_OFF"], lm_k, lm_dst) - bw21)

    beta = np.clip((bw21 + 3.0) / 2.2, 0.0, 1.0)
    sigma_on = 1.0 / np.sqrt(len(act))
    s11 = np.clip(bw11 + 0.85 * ds11, -42.0, -0.01)
    s21 = np.clip(bw21 + (0.90 * beta + sigma_on * (1.0 - beta)) * ds21, -102.0, -0.05)

    # Passive energy conservation (Eq. 10)
    mask_pb = s11 < -1.5
    s21_phys = 10.0 * np.log10(np.maximum(1.0 - 10.0 ** (s11 / 10.0), 1e-6)) - 0.38
    s21 = np.where(mask_pb, np.minimum(s21, s21_phys), s21)
    return s11, s21

def oat_landmarks_k(pdict, lm_base, k=5):
    p_c = {sp["key"]: max(sp["min"], min(sp["max"], float(pdict[sp["key"]]))) for sp in PARAM_SPEC}
    r_eff = float(np.clip(p_c["r"] - 0.5 * (p_c["D"] - 12.0), 6.20, 8.30))
    d_cut = p_c["r"] - 0.5 * p_c["D"]
    gamma_r = 1.0 if r_eff >= 6.2001 else float(np.clip(d_cut / 0.20, 0.0, 1.0))
    p_eff = dict(p_c); p_eff["r"] = r_eff
    act = [key for key in PARAM_KEYS if abs(p_eff[key] - BASELINE_DICT[key]) > 1e-4]
    if not act:
        return lm_base.copy()
    al = 0.94 if len(act) > 1 else 1.0
    delta = np.zeros_like(lm_base)
    for key in act:
        s_k, _ = eng._interpolate_1d_axis(key, p_eff[key])
        lm_k = extract_lm_k(f, s_k["S11_OFF"], s_k["S21_OFF"], k=k)
        gk = gamma_r if key == "r" else 1.0
        delta += gk * (lm_k - lm_base)
    return enforce_monotone_lm(lm_base + al * delta)

# --- Regressors ---
def fit_pred_rbf(Xtr, Ytr, Xq, folds):
    D2 = np.sum((Xtr[:, None, :] - Xtr[None, :, :]) ** 2, axis=-1)
    best = (1e9, 1.0, 1e-3)
    for g in [0.25, 0.5, 1.0, 2.0, 4.0]:
        K_all = np.exp(-g * D2)
        for lam in [1e-4, 1e-3, 1e-2, 1e-1]:
            errs = []
            for val in folds:
                tr = np.setdiff1d(np.arange(len(Xtr)), val)
                al = np.linalg.solve(K_all[np.ix_(tr, tr)] + lam * np.eye(len(tr)), Ytr[tr])
                errs.append(np.mean(np.abs(K_all[np.ix_(val, tr)] @ al - Ytr[val])))
            if np.mean(errs) < best[0]:
                best = (float(np.mean(errs)), g, lam)
    _, g, lam = best
    al = np.linalg.solve(np.exp(-g * D2) + lam * np.eye(len(Xtr)), Ytr)
    D2q = np.sum((Xq[:, None, :] - Xtr[None, :, :]) ** 2, axis=-1)
    return np.exp(-g * D2q) @ al

def fit_pred_cubic(Xtr, Ytr, Xq, folds):
    best = (1e9, 1.0, 1e-2)
    for c in [0.5, 1.0, 2.0]:
        K_all = (Xtr @ Xtr.T + c) ** 3
        for lam in [1e-3, 1e-2, 1e-1, 1.0]:
            errs = []
            for val in folds:
                tr = np.setdiff1d(np.arange(len(Xtr)), val)
                al = np.linalg.solve(K_all[np.ix_(tr, tr)] + lam * np.eye(len(tr)), Ytr[tr])
                errs.append(np.mean(np.abs(K_all[np.ix_(val, tr)] @ al - Ytr[val])))
            if np.mean(errs) < best[0]:
                best = (float(np.mean(errs)), c, lam)
    _, c, lam = best
    al = np.linalg.solve((Xtr @ Xtr.T + c) ** 3 + lam * np.eye(len(Xtr)), Ytr)
    return ((Xq @ Xtr.T + c) ** 3) @ al

class TreeNode:
    def __init__(self, val=None, feat=None, thr=None, left=None, right=None):
        self.val, self.feat, self.thr, self.left, self.right = val, feat, thr, left, right

def build_tree(X, Y, depth, max_depth, min_leaf, rng):
    if depth >= max_depth or len(X) <= 2 * min_leaf:
        return TreeNode(val=Y.mean(axis=0))
    feats = rng.choice(X.shape[1], size=3, replace=False)
    best_sse = np.sum((Y - Y.mean(axis=0)) ** 2)
    best_f, best_t = None, None
    for fj in feats:
        vals = np.unique(X[:, fj])
        if len(vals) < 2:
            continue
        for t in 0.5 * (vals[:-1] + vals[1:]):
            lm = X[:, fj] <= t
            nl = int(lm.sum())
            if nl < min_leaf or (len(X) - nl) < min_leaf:
                continue
            Yl, Yr = Y[lm], Y[~lm]
            sse = np.sum((Yl - Yl.mean(axis=0)) ** 2) + np.sum((Yr - Yr.mean(axis=0)) ** 2)
            if sse < best_sse:
                best_sse, best_f, best_t = sse, fj, t
    if best_f is None:
        return TreeNode(val=Y.mean(axis=0))
    lm = X[:, best_f] <= best_t
    return TreeNode(feat=best_f, thr=best_t,
                    left=build_tree(X[lm], Y[lm], depth + 1, max_depth, min_leaf, rng),
                    right=build_tree(X[~lm], Y[~lm], depth + 1, max_depth, min_leaf, rng))

def eval_tree(node, x):
    return node.val if node.val is not None else eval_tree(node.left if x[node.feat] <= node.thr else node.right, x)

def fit_pred_rf(Xtr, Ytr, Xq, n_trees=100):
    rng = np.random.default_rng(7)
    trees = [build_tree(Xtr[idx := rng.integers(0, len(Xtr), len(Xtr))], Ytr[idx], 0, 6, 2, rng) for _ in range(n_trees)]
    return np.array([np.mean([eval_tree(tr, x) for tr in trees], axis=0) for x in Xq])

def fit_pred_gpr(Xtr, Ytr, Xq):
    mu = Ytr.mean(axis=0)
    Yc = Ytr - mu
    D2 = np.sum((Xtr[:, None, :] - Xtr[None, :, :]) ** 2, axis=-1)
    def nll(theta):
        ell, sn2 = np.exp(theta[0]), np.exp(theta[1])
        K = np.exp(-0.5 * D2 / (ell ** 2)) + sn2 * np.eye(len(Xtr))
        try:
            L = np.linalg.cholesky(K)
        except np.linalg.LinAlgError:
            return 1e12
        logdet = 2.0 * np.sum(np.log(np.diag(L)))
        al = np.linalg.solve(L.T, np.linalg.solve(L, Yc))
        return 0.5 * np.sum(Yc * al) + 0.5 * Yc.shape[1] * logdet
    res = minimize(nll, np.log([0.5, 1e-3]), method="L-BFGS-B", bounds=[(-2.5, 2.0), (-9.0, -1.0)])
    ell, sn2 = float(np.exp(res.x[0])), float(np.exp(res.x[1]))
    al = np.linalg.solve(np.exp(-0.5 * D2 / (ell ** 2)) + sn2 * np.eye(len(Xtr)), Yc)
    D2q = np.sum((Xq[:, None, :] - Xtr[None, :, :]) ** 2, axis=-1)
    return mu + np.exp(-0.5 * D2q / (ell ** 2)) @ al

# Load datasets
X_tr = np.array([norm_p(e["params"]) for e in eng.cst_catalog], dtype=float)
flagships = eng.get_sota_flagship_designs()
ml_by_name = {d["short_name"]: d for d in flagships if not d.get("is_cst_sim")}
cst_by_name = {d["short_name"]: d for d in flagships if d.get("is_cst_sim")}
dmap = [("Design A", "Flagship 13"), ("Design B", "Flagship 14"),
        ("Design C", "Flagship 15"), ("Design D", "Flagship 16"),
        ("Design E", "Flagship 17"), ("Design F", "Flagship 18")]
X_te = np.array([norm_p(ml_by_name[fn]["params"]) for _, fn in dmap], dtype=float)

rng = np.random.default_rng(42)
folds = np.array_split(rng.permutation(len(X_tr)), 5)

def eval_predictions(label, spec_list, sl):
    fc_e, bw_e, s21_e, s11_e, sad_e = [], [], [], [], []
    for idx in range(sl.start or 0, sl.stop):
        _, fn = dmap[idx]
        dc = cst_by_name[fn]
        s11_c = np.asarray(dc["spectra"]["S11_OFF"], dtype=float)
        s21_c = np.asarray(dc["spectra"]["S21_OFF"], dtype=float)
        pm = (f >= 0.5) & (s11_c <= -9.95)
        s11_p, s21_p = spec_list[idx]
        _, _, bwc, fcc = eng._largest_contiguous_band(f, (f >= 0.5) & (s11_c <= -9.95))
        _, _, bwp, fcp = eng._largest_contiguous_band(f, (f >= 0.5) & (s11_p <= -9.95))
        fc_e.append(abs(fcp - fcc) * 1000.0)
        bw_e.append(abs(bwp - bwc) * 1000.0)
        s21_e.append(float(np.mean(np.abs(s21_c[pm] - s21_p[pm]))))
        s11_e.append(float(np.mean(np.abs(s11_c[pm] - s11_p[pm]))))
        mp = eng.compute_spectrum_metrics(f, s11_p, s21_p, np.zeros_like(s11_p), np.full_like(s11_p, -30.0), ml_by_name[fn]["params"])
        sad_e.append(abs(mp["s11_saddle_max_db"] - dc["metrics"]["s11_saddle_max_db"]))
    return (f"{label:32s} | fc={np.mean(fc_e):6.1f} MHz | BW={np.mean(bw_e):6.1f} MHz | "
            f"pbS21={np.mean(s21_e):4.2f} dB | pbS11={np.mean(s11_e):5.2f} dB | Sad={np.mean(sad_e):5.2f} dB")

# Reference Proposed PWM spectra
pwm_specs = []
for _, fn in dmap:
    d_ml = ml_by_name[fn]
    if d_ml.get("source_type") == "maxwell_scaled":
        r = eng.predict_maxwell_scaled_spectrum(d_ml["base_params"], d_ml["params"],
                                              alpha_diode=d_ml.get("alpha_diode", 0.574),
                                              hf_loss_db=d_ml.get("hf_loss_db", 0.04))
    elif d_ml.get("source_type") == "beyond_dataset_scaled":
        r = eng.predict_beyond_dataset_scaled_spectrum(d_ml["params"])
    else:
        r = eng.predict_full_spectrum(d_ml["params"])
    pwm_specs.append((np.asarray(r["S11_OFF"], dtype=float), np.asarray(r["S21_OFF"], dtype=float)))

report_lines = []
for k in [5, 7]:
    lm_base = extract_lm_k(f, eng.baseline_spectra["S11_OFF"], eng.baseline_spectra["S21_OFF"], k=k)
    Y_tr = np.array([extract_lm_k(f, np.asarray(e["spectra"]["S11_OFF"]), np.asarray(e["spectra"]["S21_OFF"]), k=k) for e in eng.cst_catalog])
    Y_oat_tr = np.array([oat_landmarks_k(e["params"], lm_base, k=k) for e in eng.cst_catalog])
    Y_res_tr = Y_tr - Y_oat_tr
    Y_oat_te = np.array([oat_landmarks_k(ml_by_name[fn]["params"], lm_base, k=k) for _, fn in dmap])

    preds_lm = {
        f"Direct Cubic-SVR + Warp ({k}-lm)": fit_pred_cubic(X_tr, Y_tr, X_te, folds),
        f"Direct RF + Warp ({k}-lm)":        fit_pred_rf(X_tr, Y_tr, X_te),
        f"Direct RBF-SVR + Warp ({k}-lm)":   fit_pred_rbf(X_tr, Y_tr, X_te, folds),
        f"Direct GPR + Warp ({k}-lm)":       fit_pred_gpr(X_tr, Y_tr, X_te),
        f"Hybrid OAT+RBF-Res ({k}-lm)":      Y_oat_te + fit_pred_rbf(X_tr, Y_res_tr, X_te, folds),
        f"Hybrid OAT+GPR-Res ({k}-lm)":      Y_oat_te + fit_pred_gpr(X_tr, Y_res_tr, X_te),
        f"OAT Only (no ML, {k}-lm)":         Y_oat_te,
    }
    specs_map = {
        name: [build_warped_physics_from_lm(ml_by_name[dmap[i][1]]["params"], P[i], lm_base, k=k) for i in range(len(dmap))]
        for name, P in preds_lm.items()
    }
    header = f"\n=== {k}-LANDMARK REGRESYON + FIZIKSEL BUKUM (IN-DOMAIN: Designs A-D, n=4) ==="
    print(header); report_lines.append(header)
    for name, sp_list in specs_map.items():
        ln = eval_predictions(name, sp_list, slice(0, 4))
        print(ln); report_lines.append(ln)
    if k == 7:
        hdr6 = "\n=== 7-LANDMARK REGRESYON + FIZIKSEL BUKUM (GENEL + OOD: Designs A-F, n=6) ==="
        print(hdr6); report_lines.append(hdr6)
        for name, sp_list in specs_map.items():
            ln = eval_predictions(name, sp_list, slice(0, 6))
            print(ln); report_lines.append(ln)

ref_hdr = "\n=== REFERANS: PROPOSED PWM (LAYERS 1+2+3) ==="
print(ref_hdr); report_lines.append(ref_hdr)
l4 = eval_predictions("Proposed PWM (In-Domain, n=4)", pwm_specs, slice(0, 4))
l6 = eval_predictions("Proposed PWM (All + OOD, n=6)", pwm_specs, slice(0, 6))
print(l4); print(l6)
report_lines.extend([l4, l6])

(RESULTS_DIR / "regressed_landmarks_experiment.txt").write_text("\n".join(report_lines) + "\n", encoding="utf-8")
print(f"\nKaydedildi: {RESULTS_DIR / 'regressed_landmarks_experiment.txt'}")
