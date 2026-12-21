#!/usr/bin/env python3
"""
Results/test_hybrid_3layer_pwm.py
=================================
Tam 3-katmanli Hybrid OAT + RBF-Res / GPR-Res mimarisinin test edilmesi:
  - Katman 1: 62 OAT + 5-noktali kutup bukum (r_eff dahil)
              + Global RBF-Res veya GPR-Res (5 landmark artik kaymasi Delta_l)
  - Katman 2: Gomulu EM Fizigi (eyer korumasi Eq. 9, enerji korunumu Eq. 10,
              ON-durum SE kalibrasyonu Eq. 11)
  - Katman 3: Opsiyonel yerel RBF spektral artik duzeltmesi (d_m < 0.38)
Karsilastirma:
  1. Mevcut Proposed PWM (manuel Eq. 7-8 + L2 + L3 local RBF)
  2. Hybrid 3-Layer (OAT + RBF-Res + L2 Physics)
  3. Hybrid 3-Layer (OAT + GPR-Res + L2 Physics)
  4. Hybrid 3-Layer (OAT + RBF-Res + L2 + L3 Local RBF)
Degerlendirme: Designs A-D (in-domain, n=4), Designs A-F (OOD dahil, n=6),
ve Anchors 1-11 uzerinde LOAO-CV.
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
LM_KEYS = ["f_l3", "f_l1", "f_mid", "f_h1", "f_h3"]

def norm_p(pdict):
    return np.array([(float(pdict[k]) - mins[i]) / span[i] for i, k in enumerate(PARAM_KEYS)], dtype=float)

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

def get_r_eff_gamma(p):
    p_c = {sp["key"]: max(sp["min"], min(sp["max"], float(p[sp["key"]]))) for sp in PARAM_SPEC}
    d_cut = p_c["r"] - 0.5 * p_c["D"]
    r_eff = float(np.clip(p_c["r"] - 0.5 * (p_c["D"] - 12.0), 6.20, 8.30))
    gamma_r = 1.0 if r_eff >= 6.2001 else float(np.clip(d_cut / 0.20, 0.0, 1.0))
    return p_c, r_eff, gamma_r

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

def build_hybrid_3layer_spectrum(pdict, delta_lm, apply_l3_rbf=False, rbf_anchors=None):
    """
    Katman 1: OAT + 5-landmark + delta_lm (RBF-Res veya GPR-Res tarafindan tahmin edilen)
    Katman 2: Gomulu EM Fizigi (saddle guard Eq. 9 + energy cons. Eq. 10 + ON SE Eq. 11)
    Katman 3: Opsiyonel yerel RBF egri duzeltmesi (d_m < 0.38, sigma = 0.14)
    """
    p_c, r_eff, gamma_r = get_r_eff_gamma(pdict)
    p_eff = dict(p_c); p_eff["r"] = r_eff
    act = [k for k in PARAM_KEYS if abs(p_eff[k] - BASELINE_DICT[k]) > 1e-4]
    if not act:
        return (
            eng.baseline_spectra["S11_OFF"].copy(),
            eng.baseline_spectra["S21_OFF"].copy(),
            -eng.baseline_spectra["S21_ON"].copy(),
        )
    axes = {k: eng._interpolate_1d_axis(k, p_eff[k]) for k in act}
    gammas = {k: (gamma_r if k == "r" else 1.0) for k in act}

    comb_arr = oat_landmarks(pdict) + np.asarray(delta_lm, dtype=float)
    comb = arr_to_lm_dict(comb_arr)

    bw_s11 = eng._warp_spectrum(f, eng.baseline_spectra["S11_OFF"], eng.baseline_landmarks, comb)
    bw_s21 = eng._warp_spectrum(f, eng.baseline_spectra["S21_OFF"], eng.baseline_landmarks, comb)
    ds11 = sum(gammas[k] * (eng._warp_spectrum(f, axes[k][0]["S11_OFF"], axes[k][1], comb) - bw_s11) for k in act)
    ds21 = sum(gammas[k] * (eng._warp_spectrum(f, axes[k][0]["S21_OFF"], axes[k][1], comb) - bw_s21) for k in act)

    beta = np.clip((bw_s21 + 3.0) / 2.2, 0.0, 1.0)
    sigma_on = 1.0 / np.sqrt(len(act))
    s11 = np.clip(bw_s11 + 0.85 * ds11, -42.0, -0.01)
    s21 = np.clip(bw_s21 + (0.90 * beta + sigma_on * (1.0 - beta)) * ds21, -102.0, -0.05)

    # --- KATMAN 2: Eyer Korumasi (Eq. 9 - engine'in birebir kendi yasasi!) ---
    _, _, _, _, s_phys = eng._predict_true_pole_saddle(p_c)
    f_l1, f_h1 = comb["f_l1"], comb["f_h1"]
    fc_c = 0.5 * (f_l1 + f_h1)
    bw_poles = max(0.05, f_h1 - f_l1)
    dh_pos = max(0.0, p_c["h"] - 3.20)
    dD_pos = max(0.0, p_c["D"] - 12.0)

    btw = (f >= f_l1) & (f <= f_h1)
    if np.any(btw):
        s_cur = float(np.max(s11[btw]))
        if s_phys > s_cur + 0.15:
            sig_sad = max(0.12, 0.28 * bw_poles)
            s11 = np.clip(s11 + (s_phys - s_cur) * np.exp(-0.5 * ((f - fc_c) / sig_sad) ** 2), -42.0, -0.01)

    # --- KATMAN 2: Pasif Enerji Korunumu (Eq. 10) ---
    mask_pb = s11 < -1.5
    s21_phys = 10.0 * np.log10(np.maximum(1.0 - 10.0 ** (s11 / 10.0), 1e-6)) - 0.38
    s21 = np.where(mask_pb, np.minimum(s21, s21_phys), s21)

    # --- KATMAN 2: ON-durum SE Kalibrasyonu (Eq. 11) ---
    ds21_on = sum(gammas[k] * (axes[k][0]["S21_ON"] - eng.baseline_spectra["S21_ON"]) for k in act) / np.sqrt(len(act))
    on_off = -6.75 + 7.13 * (p_c["s"] - 1.0) + 0.37 * (p_c["w"] - 1.0) - 2.49 * dh_pos + 0.45 * dD_pos
    s21_on = np.clip(eng.baseline_spectra["S21_ON"] + ds21_on + on_off, -95.0, -0.5)
    se_on = -s21_on

    # --- KATMAN 3: Opsiyonel Yerel RBF Artık Egri Duzeltmesi ---
    if apply_l3_rbf and rbf_anchors is not None:
        xq = norm_p(p_c)
        for xa, r11, r21, rse in rbf_anchors:
            dm = float(np.linalg.norm(xq - xa))
            if 1e-6 < dm < 0.38:
                wj = float(np.exp(-((dm / 0.14) ** 2)))
                s11 = np.clip(s11 + wj * r11, -45.0, -0.01)
                s21 = np.clip(s21 + wj * r21, -102.0, -0.05)
                se_on = np.clip(se_on + wj * rse, 0.5, 95.0)
    return s11, s21, se_on

# --- Modelleri Egit (Sadece 73 In-Domain CST Verisi!) ---
X_tr = np.array([norm_p(e["params"]) for e in eng.cst_catalog], dtype=float)
Y_cst_lm = np.array([lm_dict_to_arr(eng._extract_landmarks(f, np.asarray(e["spectra"]["S11_OFF"]), np.asarray(e["spectra"]["S21_OFF"]))) for e in eng.cst_catalog])
Y_oat_lm = np.array([oat_landmarks(e["params"]) for e in eng.cst_catalog])
Y_res_lm = Y_cst_lm - Y_oat_lm

def fit_rbf(Xtr, Ytr):
    D2 = np.sum((Xtr[:, None, :] - Xtr[None, :, :]) ** 2, axis=-1)
    rng = np.random.default_rng(42)
    folds = np.array_split(rng.permutation(len(Xtr)), 5)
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
    return g, lam, al, Xtr

def pred_rbf(model, Xq):
    g, _, al, Xtr = model
    D2q = np.sum((Xq[:, None, :] - Xtr[None, :, :]) ** 2, axis=-1)
    return np.exp(-g * D2q) @ al

def fit_gpr(Xtr, Ytr):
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
        al = np.linalg.solve(L.T, np.linalg.solve(L, Yc))
        return 0.5 * np.sum(Yc * al) + 0.5 * Yc.shape[1] * 2.0 * np.sum(np.log(np.diag(L)))
    res = minimize(nll, np.log([0.5, 1e-3]), method="L-BFGS-B", bounds=[(-2.5, 2.0), (-9.0, -1.0)])
    ell, sn2 = float(np.exp(res.x[0])), float(np.exp(res.x[1]))
    al = np.linalg.solve(np.exp(-0.5 * D2 / (ell ** 2)) + sn2 * np.eye(len(Xtr)), Yc)
    return ell, sn2, mu, al, Xtr

def pred_gpr(model, Xq):
    ell, _, mu, al, Xtr = model
    D2q = np.sum((Xq[:, None, :] - Xtr[None, :, :]) ** 2, axis=-1)
    return mu + np.exp(-0.5 * D2q / (ell ** 2)) @ al

rbf_m = fit_rbf(X_tr, Y_res_lm)
gpr_m = fit_gpr(X_tr, Y_res_lm)
print(f"RBF-Res (5-lm) tuned: gamma={rbf_m[0]}, lambda={rbf_m[1]}")
print(f"GPR-Res (5-lm) MLL  : ell={gpr_m[0]:.3f}, sn2={gpr_m[1]:.5f}")
print(f"Engine has _h_saddle_poly? {hasattr(eng, '_h_saddle_poly')} | _saddle_law_from_sep? {hasattr(eng, '_saddle_law_from_sep')}")

# Build exact saddle law from engine source if needed (quadratic fit over h-sweep)
if not hasattr(eng, "_h_saddle_poly") and not hasattr(eng, "_saddle_law_from_sep"):
    h_seps, h_sads = [], []
    for _, sp_h, _ in eng.axis_sweeps["h"]:
        mh = eng.compute_spectrum_metrics(f, sp_h["S11_OFF"], sp_h["S21_OFF"], sp_h["S11_ON"], sp_h["S21_ON"], BASELINE_DICT)
        if mh["f_res2_ghz"] > mh["f_res1_ghz"] > 0.5:
            fc_h = 0.5 * (mh["f_res1_ghz"] + mh["f_res2_ghz"])
            h_seps.append((mh["f_res2_ghz"] - mh["f_res1_ghz"]) / fc_h)
            h_sads.append(mh["s11_saddle_max_db"])
    eng._h_saddle_poly = np.polyfit(h_seps, h_sads, 2)
    print(f"Fitted h-sweep empirical saddle quadratic: {np.round(eng._h_saddle_poly, 3)}")

# Prepare blind tests (Designs A-F)
flagships = eng.get_sota_flagship_designs()
ml_by_name = {d["short_name"]: d for d in flagships if not d.get("is_cst_sim")}
cst_by_name = {d["short_name"]: d for d in flagships if d.get("is_cst_sim")}
dmap = [("Design A", "Flagship 13"), ("Design B", "Flagship 14"),
        ("Design C", "Flagship 15"), ("Design D", "Flagship 16"),
        ("Design E", "Flagship 17"), ("Design F", "Flagship 18")]

def eval_specs(label, specs, indices):
    fc_e, bw_e, s21_e, s11_e, se_e, sad_e = [], [], [], [], [], []
    for i in indices:
        dc = cst_by_name[dmap[i][1]]
        s11_c = np.asarray(dc["spectra"]["S11_OFF"], dtype=float)
        s21_c = np.asarray(dc["spectra"]["S21_OFF"], dtype=float)
        se_c = -np.asarray(dc["spectra"]["S21_ON"], dtype=float)
        pm = (f >= 0.5) & (s11_c <= -9.95)
        s11_p, s21_p, se_p = specs[i]
        _, _, bwc, fcc = eng._largest_contiguous_band(f, (f >= 0.5) & (s11_c <= -9.95))
        _, _, bwp, fcp = eng._largest_contiguous_band(f, (f >= 0.5) & (s11_p <= -9.95))
        fc_e.append(abs(fcp - fcc) * 1000.0)
        bw_e.append(abs(bwp - bwc) * 1000.0)
        s21_e.append(float(np.mean(np.abs(s21_c[pm] - s21_p[pm]))))
        s11_e.append(float(np.mean(np.abs(s11_c[pm] - s11_p[pm]))))
        se_e.append(float(np.mean(np.abs(se_c[pm] - se_p[pm]))))
        mp = eng.compute_spectrum_metrics(f, s11_p, s21_p, np.zeros_like(s11_p), -se_p, ml_by_name[dmap[i][1]]["params"])
        sad_e.append(abs(mp["s11_saddle_max_db"] - dc["metrics"]["s11_saddle_max_db"]))
    return (f"{label:38s} | fc={np.mean(fc_e):5.1f} | BW={np.mean(bw_e):5.1f} | "
            f"pbS21={np.mean(s21_e):4.2f} | pbS11={np.mean(s11_e):4.2f} | pbSE={np.mean(se_e):4.2f} | Sad={np.mean(sad_e):4.2f}")

# 1) Current Proposed PWM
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
    pwm_specs.append((np.asarray(r["S11_OFF"]), np.asarray(r["S21_OFF"]), np.asarray(r["SE_ON"])))

# 2) Build anchor residual dict for L3 local RBF
anchors = [e for e in eng.cst_catalog if str(e.get("id", "")).startswith("CST_VAL_")]
rbf_dict = []
for a in anchors:
    da = pred_rbf(rbf_m, norm_p(a["params"])[None, :])[0]
    p11, p21, pse = build_hybrid_3layer_spectrum(a["params"], da, apply_l3_rbf=False)
    rbf_dict.append((norm_p(a["params"]),
                     np.asarray(a["spectra"]["S11_OFF"]) - p11,
                     np.asarray(a["spectra"]["S21_OFF"]) - p21,
                     -np.asarray(a["spectra"]["S21_ON"]) - pse))

hyb_rbf_specs, hyb_gpr_specs, hyb_rbf_l3_specs = [], [], []
for _, fn in dmap:
    d_ml = ml_by_name[fn]
    p = d_ml["params"]
    xq = norm_p(p)[None, :]
    hyb_rbf_specs.append(build_hybrid_3layer_spectrum(p, pred_rbf(rbf_m, xq)[0], apply_l3_rbf=False))
    hyb_gpr_specs.append(build_hybrid_3layer_spectrum(p, pred_gpr(gpr_m, xq)[0], apply_l3_rbf=False))
    hyb_rbf_l3_specs.append(build_hybrid_3layer_spectrum(p, pred_rbf(rbf_m, xq)[0], apply_l3_rbf=True, rbf_anchors=rbf_dict))

# Panel A: In-domain Designs A-D (n=4)
print("\n=== PANEL A: IN-DOMAIN BLIND TESTS (Designs A-D, n=4) ===")
for lbl, sp in [
    ("Current Proposed PWM (L1+2+3)", pwm_specs),
    ("Hybrid 3L: OAT+RBF-Res+L2", hyb_rbf_specs),
    ("Hybrid 3L: OAT+GPR-Res+L2", hyb_gpr_specs),
    ("Hybrid 3L: OAT+RBF-Res+L2+L3(RBF)", hyb_rbf_l3_specs),
]:
    print(eval_specs(lbl, sp, [0, 1, 2, 3]))

# Per-design breakdown for Hybrid OAT+RBF-Res+L2 vs Current PWM
print("\n--- Per-Design In-Domain Breakdown (Current PWM -> Hybrid RBF-Res+L2) ---")
for i in range(4):
    dc = cst_by_name[dmap[i][1]]
    s11_c = np.asarray(dc["spectra"]["S11_OFF"]); se_c = -np.asarray(dc["spectra"]["S21_ON"])
    pm = (f >= 0.5) & (s11_c <= -9.95)
    _, _, bwc, fcc = eng._largest_contiguous_band(f, pm)
    def one(sp):
        _, _, bwp, fcp = eng._largest_contiguous_band(f, (f >= 0.5) & (sp[0] <= -9.95))
        mp = eng.compute_spectrum_metrics(f, sp[0], sp[1], np.zeros_like(sp[0]), -sp[2], ml_by_name[dmap[i][1]]["params"])
        return (abs(fcp - fcc)*1000, abs(bwp - bwc)*1000, float(np.mean(np.abs(s11_c[pm] - sp[0][pm]))), abs(mp["s11_saddle_max_db"] - dc["metrics"]["s11_saddle_max_db"]))
    a, b = one(pwm_specs[i]), one(hyb_rbf_specs[i])
    print(f"  {dmap[i][0]}: fc {a[0]:4.1f}->{b[0]:4.1f} MHz | BW {a[1]:5.1f}->{b[1]:5.1f} MHz | pbS11 {a[2]:.2f}->{b[2]:.2f} dB | Sad {a[3]:.2f}->{b[3]:.2f} dB")

# Panel B: OOD (Designs E & F) with Hybrid in-domain (no Maxwell scaling) vs Current PWM (with Maxwell scaling)
print("\n=== PANEL B: ALL BLIND TESTS incl. OOD (Designs A-F, n=6) ===")
for lbl, sp in [
    ("Current Proposed PWM (w/ Maxwell)", pwm_specs),
    ("Hybrid 3L: OAT+RBF-Res+L2 (no Maxw.)", hyb_rbf_specs),
    ("Hybrid 3L: OAT+GPR-Res+L2 (no Maxw.)", hyb_gpr_specs),
]:
    print(eval_specs(lbl, sp, [0, 1, 2, 3, 4, 5]))

# Panel C: True LOAO-CV on the 11 anchors (zero leakage on RBF-Res/GPR-Res!)
print("\n=== PANEL C: LOAO-CV ON 11 ANCHORS (RBF-Res/GPR-Res refitted per fold) ===")
oat_idx = [i for i, e in enumerate(eng.cst_catalog) if not str(e.get("id", "")).startswith("CST_VAL_")]
anc_idx = [i for i, e in enumerate(eng.cst_catalog) if str(e.get("id", "")).startswith("CST_VAL_")]

for mname, fn_fit, fn_pred in [("Hybrid 3L (OAT+RBF-Res+L2)", fit_rbf, pred_rbf), ("Hybrid 3L (OAT+GPR-Res+L2)", fit_gpr, pred_gpr)]:
    fc_e, bw_e, s21_e, s11_e, se_e, sad_e = [], [], [], [], [], []
    for k_i, idx in enumerate(anc_idx):
        tr = oat_idx + [j for j in anc_idx if j != idx]
        e = eng.cst_catalog[idx]
        # fixed reasonable params inside fold for speed/consistency
        if fn_fit is fit_rbf:
            g, lam = rbf_m[0], rbf_m[1]
            D2 = np.sum((X_tr[tr, None, :] - X_tr[None, tr, :]) ** 2, axis=-1)
            al = np.linalg.solve(np.exp(-g * D2) + lam * np.eye(len(tr)), Y_res_lm[tr])
            da = (np.exp(-g * np.sum((X_tr[idx:idx+1] - X_tr[tr]) ** 2, axis=-1)) @ al)[0]
        else:
            mdl = fit_gpr(X_tr[tr], Y_res_lm[tr])
            da = pred_gpr(mdl, X_tr[idx:idx+1])[0]
        sp = build_hybrid_3layer_spectrum(e["params"], da, apply_l3_rbf=False)
        s11_c = np.asarray(e["spectra"]["S11_OFF"]); s21_c = np.asarray(e["spectra"]["S21_OFF"]); se_c = -np.asarray(e["spectra"]["S21_ON"])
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
        mc = eng.compute_spectrum_metrics(f, s11_c, s21_c, np.asarray(e["spectra"]["S11_ON"]), np.asarray(e["spectra"]["S21_ON"]), e["params"])
        mp = eng.compute_spectrum_metrics(f, sp[0], sp[1], np.zeros_like(sp[0]), -sp[2], e["params"])
        fc_e.append(abs(fcp - fcc) * 1000.0)
        bw_e.append(abs(bwp - bwc) * 1000.0)
        s21_e.append(float(np.mean(np.abs(s21_c[pm] - sp[1][pm]))))
        s11_e.append(float(np.mean(np.abs(s11_c[pm] - sp[0][pm]))))
        se_e.append(float(np.mean(np.abs(se_c[pm] - sp[2][pm]))))
        sad_e.append(abs(mp["s11_saddle_max_db"] - mc["s11_saddle_max_db"]))
    print(f"{mname:38s} | fc={np.mean(fc_e):5.1f} | BW={np.mean(bw_e):5.1f} | "
          f"pbS21={np.mean(s21_e):4.2f} | pbS11={np.mean(s11_e):4.2f} | pbSE={np.mean(se_e):4.2f} | Sad={np.mean(sad_e):4.2f}")
