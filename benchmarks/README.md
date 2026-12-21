# 3-Katmanlı PWM Eğitimi ve Saf PyTorch ML Karşılaştırması (`Results/`)

Bu klasör, makalede önerilen **3-Katmanlı Physics-Informed Pole-Warped Macromodel (PWM)** yönteminin gerçekte nasıl eğitildiğini/kalibre edildiğini ve neden saf derin öğrenme (`PyTorch MLP`) ağırlıklı bir mimari seçilmediğini uygulamalı olarak gösterir.

## 1. İki Yaklaşımın Temel Farkı
- **3-Katmanlı PWM (`SourceCode/ess_ml_engine.py`):** PyTorch veya gradyan inişi (SGD/Adam) **kullanmaz**.
  - **Katman 1 (Parametrik Olmayan Kutup Bükme):** `62` OAT CST eğrisi üzerinden 5 spektral landmark (`f_l3, f_r1, f_m, f_r2, f_h3`) çıkarılır; öğrenilecek sinir ağı ağırlığı yoktur.
  - **Katman 2 (Fizik-Gömülü En Küçük Kareler — OLS):** Yalnızca `11` çok-parametreli CST anchor verisi üzerinde `3` kutup kayma katsayısı (`Eq. 7–8`) ve `5` ON-durum SE katsayısı (`Eq. 11`) kapalı-form En Küçük Kareler (OLS) ile fit edilir.
  - **Katman 3 (Yerel RBF Artık Hafızası):** `11` anchor noktasındaki 4-kanallı artık vektörler $\mathbf{R}_m(f)$ saklanır ve yalnızca $d_m < 0.38$ komşuluğunda Gauss RBF ile eklenir.
- **Saf PyTorch MLP (`7 → 128 → 256 → 256 → 4004`):** `1,128,868` öğrenilebilir ağırlığa sahiptir (`AdamW` + `CosineAnnealingLR`, `800` epoch).

## 2. Neden Saf ML (PyTorch/DNN) Ağırlıklı Kullanmadık?
1. **74 CST Örneğiyle Aşırı Uyum (Overfitting):** `73` in-domain CST geometrisine karşılık `1.13 milyon` ağırlıklı bir MLP eğitim kaybını neredeyse sıfıra indirir, ancak ağırlıklı olarak 1-B OAT eksenlerinden gelen bu az veride yeni çok-parametreli köşelere genelleme yapamaz (`186.2 MHz` $f_c$ MAE vs. PWM `33.5 MHz`).
2. **Sabit Izgara Spektral Bulanıklaşma:** MLP/GPR sabit frekans ızgarasında kayan rezonans çukurlarını ortalar; keskin `-30 dB` kutuplar bozulur (`PB S11 MAE`: MLP `4.76 dB` vs. PWM `2.99 dB`).
3. **OOD Ölçekleme Çöküşü:** Fiziksel Maxwell ölçeklemesi (`Eq. 13`) olmayan saf ML, `Design E` ($D = 7.0$~mm) ve `Design F` ($h = 6.4$~mm) gibi veri seti dışı geometrilerde `322–854 MHz` hata üretir.

## 3. Çalıştırma
```bash
python3 Results/train_and_evaluate_pwm_vs_pytorch.py
```
Çalıştırıldığında eğitim adımlarını terminale basar, `Results/training_comparison_summary.txt` tablosunu ve `Results/pwm_vs_pytorch_training_curve.png` grafiğini üretir.
