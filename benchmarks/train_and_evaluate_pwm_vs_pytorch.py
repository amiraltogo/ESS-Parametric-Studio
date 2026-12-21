#!/usr/bin/env python3
"""
Results/train_and_evaluate_pwm_vs_pytorch.py
============================================
3-Katmanli Fizik-Bilgili Kutup-Hizali Makromodel (PWM) egitim/kalibrasyon
surecini ve saf PyTorch Derin Ogrenme (MLP) egitim surecini adim adim
gosteren, karsilastirmali ve calistirilabilir referans betigi.

Kullanim:
    python3 Results/train_and_evaluate_pwm_vs_pytorch.py
"""
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache_ess_results")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "SourceCode"))

from ess_ml_engine import (
    ESSGenerativeMLEngine,
    PARAM_KEYS,
    PARAM_SPEC,
    BASELINE_DICT,
)

# =============================================================================
# 1. VERI SETININ YUKLENMESI (62 OAT + 11 ANCHOR = 73 IN-DOMAIN CST)
# =============================================================================
print("=" * 72)
print("ADIM 1: CST Veri Seti ve Kalibrasyon Noktalarinin Yuklenmesi")
print("=" * 72)

eng = ESSGenerativeMLEngine()
f = eng.freqs  # 0.000 - 5.000 GHz (1,001 nokta, df = 5 MHz)
mins = np.array([p["min"] for p in PARAM_SPEC], dtype=float)
maxs = np.array([p["max"] for p in PARAM_SPEC], dtype=float)
span = maxs - mins

def norm_params(pdict):
    return np.array([(float(pdict[k]) - mins[i]) / span[i] for i, k in enumerate(PARAM_KEYS)], dtype=float)

# 62 OAT + 11 multi-parameter anchor = 73 egitim geometrisi
X_train = np.array([[e["params"][k] for k in PARAM_KEYS] for e in eng.cst_catalog], dtype=float)
X_train_n = (X_train - mins) / span
Y_train = np.hstack([
    np.array([np.asarray(e["spectra"][ch], dtype=float) for e in eng.cst_catalog])
    for ch in ["S11_OFF", "S21_OFF", "S11_ON", "S21_ON"]
])  # (73, 4004)

anchors = [e for e in eng.cst_catalog if str(e.get("id", "")).startswith("CST_VAL_")]
print(f"Toplam egitim geometrisi : {len(X_train)} (62 OAT + {len(anchors)} in-domain anchor)")
print(f"Girdi boyutu             : {X_train_n.shape} (7 geometrik parametre)")
print(f"Cikti spektrum boyutu    : {Y_train.shape} (4 kanal x 1,001 frekans = 4,004)")

# =============================================================================
# 2. 3-KATMANLI PWM EGITIMI (ANALITIK + OLS REGRESYON + RBF ARTIK HAFIZA)
# =============================================================================
print("\n" + "=" * 72)
print("ADIM 2: 3-Katmanli PWM Makromodelinin Egitimi (Backprop/SGD YOK!)")
print("=" * 72)

# --- KATMAN 1: 62 OAT Ekseninden 5-Noktali Kutup/Etek Landmark Cikarimi ---
print("\n[Katman 1] 62 OAT CST egrisi uzerinde 5 spektral landmark cikarildi:")
print("  Baseline (x0) landmarklari [GHz]:",
      {k: round(v, 3) for k, v in eng.baseline_landmarks.items()})

# --- KATMAN 2: 11 Anchor Uzerinde En Kucuk Kareler (OLS) ile Fizik Katsayilari ---
def get_r_eff_gamma(p):
    d_cut = p["r"] - 0.5 * p["D"]
    r_eff = float(np.clip(p["r"] - 0.5 * (p["D"] - 12.0), 6.20, 8.30))
    gamma_r = 1.0 if r_eff >= 6.2001 else float(np.clip(d_cut / 0.20, 0.0, 1.0))
    return r_eff, gamma_r

def feat_freq_cross(p):
    r_eff, gamma_r = get_r_eff_gamma(p)
    dh = max(0.0, p["h"] - 3.20)
    dr = max(0.0, 7.55 - r_eff) * gamma_r
    wov = max(0.25, (p["w"] - 0.55) / 0.75)
    dD = max(0.0, p["D"] - 12.0)
    dsf = max(0.0, 0.22 - p["s"]) * dh
    return np.array([dh * dr * wov, dD * dr, dsf], dtype=float)

def feat_se_on(p):
    dh = max(0.0, p["h"] - 3.20)
    dD = max(0.0, p["D"] - 12.0)
    return np.array([1.0, p["s"] - 1.0, p["w"] - 1.0, dh, dD], dtype=float)

# Katman 1 ham tahminleri ile CST anchor gercekleri arasindaki farktan OLS fit
X_fc = np.array([feat_freq_cross(a["params"]) for a in anchors])
X_se = np.array([feat_se_on(a["params"]) for a in anchors])
y_dflo, y_dfhi, y_dse = np.zeros(len(anchors)), np.zeros(len(anchors)), np.zeros(len(anchors))

for i, a in enumerate(anchors):
    p = a["params"]
    r_eff, gamma_r = get_r_eff_gamma(p)
    p_eff = dict(p); p_eff["r"] = r_eff
    act = [k for k in PARAM_KEYS if abs(p_eff[k] - BASELINE_DICT[k]) > 1e-4]
    axes = {k: eng._interpolate_1d_axis(k, p_eff[k]) for k in act}
    gammas = {k: (gamma_r if k == "r" else 1.0) for k in act}
    al = 0.94 if len(act) > 1 else 1.0
    l1_l1 = eng.baseline_landmarks["f_l1"] + al * sum(gammas[k] * (axes[k][1]["f_l1"] - eng.baseline_landmarks["f_l1"]) for k in act)
    l1_h1 = eng.baseline_landmarks["f_h1"] + al * sum(gammas[k] * (axes[k][1]["f_h1"] - eng.baseline_landmarks["f_h1"]) for k in act)
    lm_cst = eng._extract_landmarks(f, a["spectra"]["S11_OFF"], a["spectra"]["S21_OFF"])
    y_dflo[i] = lm_cst["f_l1"] - l1_l1
    y_dfhi[i] = lm_cst["f_h1"] - l1_h1

    n_act = max(1, len(act))
    s21_on_l1 = eng.baseline_spectra["S21_ON"] + sum(gammas[k] * (axes[k][0]["S21_ON"] - eng.baseline_spectra["S21_ON"]) for k in act) / np.sqrt(n_act)
    pm = (f >= 0.5) & (a["spectra"]["S11_OFF"] <= -10.0)
    if np.sum(pm) < 5:
        pm = (f >= 0.5) & (a["spectra"]["S21_OFF"] >= -3.0)
    y_dse[i] = float(np.mean(a["spectra"]["S21_ON"][pm] - s21_on_l1[pm]))

# Ridge-stabilize OLS cozumu (11 anchor uzerinde sadece 3+5=8 katsayi!)
w_lo = np.linalg.solve(X_fc.T @ X_fc + 1e-4 * np.eye(3), X_fc.T @ y_dflo)
w_hi = np.linalg.solve(X_fc.T @ X_fc + 1e-4 * np.eye(3), X_fc.T @ y_dfhi)
w_se = np.linalg.solve(X_se.T @ X_se + 1e-4 * np.eye(5), X_se.T @ y_dse)

print("\n[Katman 2] 11 anchor uzerinde OLS ile ogrenilen fiziksel katsayilar:")
print(f"  Alt kutup kayma katsayilari (c_lo) : {np.round(w_lo, 3)}")
print(f"  Ust kutup kayma katsayilari (c_hi) : {np.round(w_hi, 3)}")
print(f"  ON-durum SE kalibrasyon (c_se)     : {np.round(w_se, 2)}")

# --- KATMAN 3: Yerel RBF Artık Hafıza Sozlugu (Residual Dictionary) ---
rbf_rms = []
for a in anchors:
    sp_l12, _ = eng._predict_additive_physics_only(a["params"])
    res_s11 = np.asarray(a["spectra"]["S11_OFF"]) - np.asarray(sp_l12["S11_OFF"])
    res_se  = (-np.asarray(a["spectra"]["S21_ON"])) - (-np.asarray(sp_l12["S21_ON"]))
    rbf_rms.append((np.sqrt(np.mean(res_s11**2)), np.sqrt(np.mean(res_se**2))))

print(f"\n[Katman 3] {len(anchors)} anchor icin 4-kanalli RBF artik vektorleri saklandi (guven yaricapi d_m < 0.38, sigma = 0.14).")
print(f"  Anchor basina ortalama kalan S11_OFF RMS artigi : {np.mean([x[0] for x in rbf_rms]):.2f} dB")
print(f"  Anchor basina ortalama kalan SE_ON RMS artigi   : {np.mean([x[1] for x in rbf_rms]):.2f} dB")

# =============================================================================
# 3. PYTORCH MLP EGITIMI (NEDEN SAF ML TEK BASINA YETMIYOR?)
# =============================================================================
print("\n" + "=" * 72)
print("ADIM 3: Saf PyTorch MLP (7 -> 128 -> 256 -> 256 -> 4004) Egitimi")
print("=" * 72)

torch.manual_seed(42)
y_mean = Y_train.mean(axis=0)
y_std = np.maximum(Y_train.std(axis=0), 1e-3)
Y_train_n = (Y_train - y_mean) / y_std

class SurrogateMLP4(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(7, 128), nn.GELU(),
            nn.Linear(128, 256), nn.GELU(),
            nn.Linear(256, 256), nn.GELU(),
            nn.Linear(256, 4004),
        )
    def forward(self, x):
        return self.net(x)

mlp = SurrogateMLP4()
n_params = sum(p.numel() for p in mlp.parameters())
print(f"PyTorch MLP toplam ogrenilebilir agirlik sayisi: {n_params:,} (73 ornege karsilik!)")

opt = torch.optim.AdamW(mlp.parameters(), lr=3e-3, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=800)
xt = torch.tensor(X_train_n, dtype=torch.float32)
yt = torch.tensor(Y_train_n, dtype=torch.float32)
loss_fn = nn.MSELoss()

loss_history = []
t_start = time.perf_counter()
for epoch in range(1, 801):
    opt.zero_grad()
    pred = mlp(xt)
    loss = loss_fn(pred, yt)
    loss.backward()
    opt.step()
    sched.step()
    loss_history.append(float(loss.item()))
    if epoch in (1, 100, 200, 400, 600, 800):
        print(f"  Epoch {epoch:3d}/800 | Egitim MSE Loss = {loss.item():.5f}")
mlp.eval()
print(f"PyTorch MLP egitimi {(time.perf_counter() - t_start):.2f} sn surdu.")

# =============================================================================
# 4. GORUNMEYEN KOR TESTLERDE (Designs A-F) KARSILASTIRMA
# =============================================================================
print("\n" + "=" * 72)
print("ADIM 4: Hic Gorulmemis 6 Kor Test Tasariminda (Designs A-F) Performans")
print("=" * 72)

flagships = eng.get_sota_flagship_designs()
ml_by_name = {d["short_name"]: d for d in flagships if not d.get("is_cst_sim")}
cst_by_name = {d["short_name"]: d for d in flagships if d.get("is_cst_sim")}
design_map = [("Design A", "Flagship 13"), ("Design B", "Flagship 14"),
              ("Design C", "Flagship 15"), ("Design D", "Flagship 16"),
              ("Design E", "Flagship 17"), ("Design F", "Flagship 18")]

lines_out = []
header = f"{'Tasarim':10s} | {'PWM fc_err [MHz]':16s} | {'MLP fc_err [MHz]':16s} | {'PWM PB_S11 [dB]':15s} | {'MLP PB_S11 [dB]':15s}"
print(header)
print("-" * len(header))
lines_out.append(header)

pwm_fc_all, mlp_fc_all, pwm_s11_all, mlp_s11_all = [], [], [], []
for dlabel, fname in design_map:
    d_ml, d_cst = ml_by_name[fname], cst_by_name[fname]
    s11_c = np.asarray(d_cst["spectra"]["S11_OFF"], dtype=float)
    _, _, _, fcc = eng._largest_contiguous_band(f, (f >= 0.5) & (s11_c <= -9.95))
    pm = (f >= 0.5) & (s11_c <= -9.95)

    # PWM tahmini
    if d_ml.get("source_type") == "maxwell_scaled":
        r = eng.predict_maxwell_scaled_spectrum(d_ml["base_params"], d_ml["params"],
                                              alpha_diode=d_ml.get("alpha_diode", 0.574),
                                              hf_loss_db=d_ml.get("hf_loss_db", 0.04))
    elif d_ml.get("source_type") == "beyond_dataset_scaled":
        r = eng.predict_beyond_dataset_scaled_spectrum(d_ml["params"])
    else:
        r = eng.predict_full_spectrum(d_ml["params"])
    s11_pwm = np.asarray(r["S11_OFF"], dtype=float)
    _, _, _, fcp_pwm = eng._largest_contiguous_band(f, (f >= 0.5) & (s11_pwm <= -9.95))

    # PyTorch MLP tahmini
    xn = torch.tensor(norm_params(d_ml["params"])[None, :], dtype=torch.float32)
    with torch.no_grad():
        out = mlp(xn).numpy()[0] * y_std + y_mean
    s11_mlp = out[:1001]
    _, _, _, fcp_mlp = eng._largest_contiguous_band(f, (f >= 0.5) & (s11_mlp <= -9.95))

    e_fc_pwm = abs(fcp_pwm - fcc) * 1000.0
    e_fc_mlp = abs(fcp_mlp - fcc) * 1000.0
    e_s11_pwm = float(np.mean(np.abs(s11_c[pm] - s11_pwm[pm])))
    e_s11_mlp = float(np.mean(np.abs(s11_c[pm] - s11_mlp[pm])))

    pwm_fc_all.append(e_fc_pwm); mlp_fc_all.append(e_fc_mlp)
    pwm_s11_all.append(e_s11_pwm); mlp_s11_all.append(e_s11_mlp)
    row = f"{dlabel:10s} | {e_fc_pwm:16.1f} | {e_fc_mlp:16.1f} | {e_s11_pwm:15.2f} | {e_s11_mlp:15.2f}"
    print(row)
    lines_out.append(row)

print("-" * len(header))
in_row = f"{'In-Dom(n=4)':10s} | {np.mean(pwm_fc_all[:4]):16.1f} | {np.mean(mlp_fc_all[:4]):16.1f} | {np.mean(pwm_s11_all[:4]):15.2f} | {np.mean(mlp_s11_all[:4]):15.2f}"
ov_row = f"{'Genel(n=6)':10s} | {np.mean(pwm_fc_all):16.1f} | {np.mean(mlp_fc_all):16.1f} | {np.mean(pwm_s11_all):15.2f} | {np.mean(mlp_s11_all):15.2f}"
print(in_row)
print(ov_row)
lines_out.extend([in_row, ov_row])

# Kaydet: Ozet metin ve egitim grafigi
(RESULTS_DIR / "training_comparison_summary.txt").write_text("\n".join(lines_out) + "\n", encoding="utf-8")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=180)
ax1.plot(range(1, 801), loss_history, color="#16324F", lw=1.6)
ax1.set_yscale("log")
ax1.set_title("PyTorch MLP Egitim Kaybi (73 CST Ornegi, 1.12M Agirlik)", fontweight="bold", fontsize=10)
ax1.set_xlabel("Epoch")
ax1.set_ylabel("Normalize MSE Loss (log)")
ax1.grid(True, linestyle=":", alpha=0.6)

labels = [x[0].replace("Design ", "Des. ") for x in design_map]
x = np.arange(len(labels))
w = 0.36
ax2.bar(x - w/2, pwm_fc_all, width=w, color="#0F6E6E", label="Proposed PWM (3-Katman)")
ax2.bar(x + w/2, mlp_fc_all, width=w, color="#B91C1C", label="PyTorch MLP (Saf ML)")
ax2.set_xticks(x); ax2.set_xticklabels(labels)
ax2.set_ylabel("Merkez Frekans Hatasi |fc_pred - fc_CST| [MHz]")
ax2.set_title("Kor Test Hatasi: PWM vs. Saf PyTorch MLP", fontweight="bold", fontsize=10)
ax2.legend(frameon=True, fontsize=8.5)
ax2.grid(True, axis="y", linestyle=":", alpha=0.6)

plt.tight_layout()
fig.savefig(RESULTS_DIR / "pwm_vs_pytorch_training_curve.png", bbox_inches="tight")
plt.close(fig)
print(f"\nSonuclar kaydedildi: {RESULTS_DIR / 'training_comparison_summary.txt'} ve pwm_vs_pytorch_training_curve.png")
