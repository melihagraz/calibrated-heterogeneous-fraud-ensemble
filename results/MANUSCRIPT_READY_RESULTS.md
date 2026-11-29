# Manuscript-Ready Results (Locked 10×5 Confirmatory Evaluation)

> [!IMPORTANT]
> These results come from the preregistered, leakage-free **10×5 `StratifiedGroupKFold`** confirmatory evaluation (`seeds 202600–202609`, conservative exact-name grouping + duplicate-cluster protection) on `ikincihile_tum.csv` (`n=450`, `300` normal, `150` simulated depreciation-manipulation). They are **not** directly comparable to the original manuscript's single 70/30 holdout (`n=135`) and **must not** be described as fully firm-disjoint until the 122 unmatched simulated rows are mapped to verified `firm_id` and `fiscal_period` values.

---

## 1. Complete 9-Model Comparison Under Identical Locked Protocol (10×5 Grouped CV)

### 1A. `fixed_0.50` Threshold (Direct Table 4 Weighted-Metric Format)

| Model | Protocol | Accuracy (%) | Weighted Prec. (%) | Weighted Rec. (%) | Weighted F1 (%) | PR-AUC | ROC-AUC | Brier | Log Loss |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **M5: 4-Model Avg (ET+LR+HGB+XGB_reg)** | Locked 10×5 Grouped | **72.07** | **70.93** | **72.07** | **70.01** | **0.5992** | **0.7283** | **0.1912** | **0.5685** |
| **C1: Quantile-EN + Shrinkage Blend** | Locked 10×5 Grouped | 70.08 | 69.19 | 70.08 | 64.84 | 0.5837 | 0.7274 | 0.1944 | 0.5732 |
| **M3: Random Forest (Manuscript-Style FS+IQR)** | Locked 10×5 Grouped | 68.79 | 66.67 | 68.79 | 65.75 | 0.5328 | 0.6802 | 0.2030 | 0.5926 |
| **M2: XGBoost (Manuscript-Style FS+IQR)** | Locked 10×5 Grouped | 67.63 | 65.40 | 67.63 | 65.09 | 0.5265 | 0.6759 | 0.2090 | 0.6100 |
| **B3: SVM (RBF Kernel, Manuscript-Style)** | Locked 10×5 Grouped | 67.35 | 63.10 | 67.35 | 59.64 | 0.4884 | 0.6304 | 0.2124 | 0.6145 |
| **B1: Gradient Boosting (Manuscript-Style)** | Locked 10×5 Grouped | 67.17 | 64.97 | 67.17 | 65.02 | 0.5150 | 0.6679 | 0.2197 | 0.6477 |
| **B2: Bagged Trees (Manuscript-Style)** | Locked 10×5 Grouped | 66.95 | 64.88 | 66.95 | 64.92 | 0.5012 | 0.6509 | 0.2146 | 0.6723 |
| **M4: RF Meta-Hybrid (Reconstructed)** | Locked 10×5 Grouped | 66.84 | 57.67 | 66.84 | 57.14 | 0.4302 | 0.5710 | 0.2194 | 0.6306 |
| **M1: Tuned Robust Logistic Reg.** | Locked 10×5 Grouped | 64.86 | 68.21 | 64.86 | 65.59 | 0.5620 | 0.6787 | 0.2307 | 0.7844 |

### 1B. `validation_balanced` Threshold (Class-Imbalance Operating Point)

| Model | Protocol | PR-AUC | ROC-AUC | Brier | Log Loss | Balanced Acc. | MCC | Weighted F1 (%) | Accuracy (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **M5: 4-Model Avg (ET+LR+HGB+XGB_reg)** | Locked 10×5 Grouped | **0.5992** | **0.7283** | **0.1912** | **0.5685** | **0.6724** | **0.3373** | **68.41** | **68.01** |
| **C1: Quantile-EN + Shrinkage Blend** | Locked 10×5 Grouped | 0.5837 | 0.7274 | 0.1944 | 0.5732 | 0.6663 | 0.3213 | 67.11 | 66.51 |
| **M1: Tuned Robust Logistic Reg.** | Locked 10×5 Grouped | 0.5620 | 0.6787 | 0.2307 | 0.7844 | 0.6415 | 0.2865 | 67.18 | 67.26 |
| **M3: RF (Manuscript-Style FS+IQR)** | Locked 10×5 Grouped | 0.5328 | 0.6802 | 0.2030 | 0.5926 | 0.6112 | 0.2201 | 61.48 | 61.23 |
| **M2: XGBoost (Manuscript-Style FS+IQR)** | Locked 10×5 Grouped | 0.5265 | 0.6759 | 0.2090 | 0.6100 | 0.6138 | 0.2216 | 61.74 | 61.39 |
| **B1: Gradient Boosting (Manuscript-Style)** | Locked 10×5 Grouped | 0.5150 | 0.6679 | 0.2197 | 0.6477 | 0.6129 | 0.2232 | 59.52 | 59.40 |
| **B2: Bagged Trees (Manuscript-Style)** | Locked 10×5 Grouped | 0.5012 | 0.6509 | 0.2146 | 0.6723 | 0.6105 | 0.2180 | 61.47 | 61.26 |
| **B3: SVM (RBF Kernel, Manuscript-Style)** | Locked 10×5 Grouped | 0.4884 | 0.6304 | 0.2124 | 0.6145 | 0.5887 | 0.1748 | 61.11 | 61.61 |
| **M4: RF Meta-Hybrid (Reconstructed)** | Locked 10×5 Grouped | 0.4302 | 0.5710 | 0.2194 | 0.6306 | 0.5393 | 0.0852 | 53.66 | 58.13 |

### Stratified Sensitivity Analysis (10×5 `StratifiedKFold`, Non-Group-Disjoint)
- `M5_Prev_4Model_Average`: PR-AUC `0.6116`, ROC-AUC `0.7317`, Brier `0.1892`, Balanced Acc `0.6765`.
- `C1_QuantileBlend_Shrinkage`: PR-AUC `0.6022`, ROC-AUC `0.7352`, Brier `0.1920`, Balanced Acc `0.6702`.
- `M2_XGBoost_ManuscriptStyle`: PR-AUC `0.5509`, ROC-AUC `0.6839`, Brier `0.2056`, Balanced Acc `0.6222`.
- `M4_RF_Meta_Hybrid_Reconstructed`: PR-AUC `0.4286`, ROC-AUC `0.5603`, Brier `0.2202`, Balanced Acc `0.5378`.

---

## 2. Paired Statistical Comparisons (10 Repeats, Two-Sided Wilcoxon + Holm Correction)

- **`M5_Prev_4Model_Average` vs. `C1_QuantileBlend_Shrinkage`:** `M5` outperformed `C1` on PR-AUC (`+0.0155`, `p_holm=0.0098`), Brier (`-0.0032`, `p_holm=0.0098`), and log loss (`-0.0047`, `p_holm=0.0137`). Differences in ROC-AUC (`+0.0008`, `p_holm=0.7695`) and balanced accuracy (`+0.0061`, `p_holm=0.5566`) were not statistically significant.
- **`M5_Prev_4Model_Average` vs. `M2_XGBoost_ManuscriptStyle`:** `M5` significantly outperformed `M2` across all key endpoints: PR-AUC (`+0.0727`, `p_holm=0.0098`), ROC-AUC (`+0.0523`, `p_holm=0.0098`), Brier (`-0.0178`, `p_holm=0.0098`), log loss (`-0.0415`, `p_holm=0.0098`), balanced accuracy (`+0.0586`, `p_holm=0.0098`), MCC (`+0.1157`, `p_holm=0.0098`), and weighted F1 (`+0.0668`, `p_holm=0.0098`).
- **`C1_QuantileBlend_Shrinkage` vs. `M2_XGBoost_ManuscriptStyle`:** `C1` also significantly outperformed `M2` across all key endpoints (PR-AUC `+0.0572`, `p_holm=0.0098`).

---

## 3. Operating-Point / Threshold Comparison for Leading Model (`M5_Prev_4Model_Average`)

| Threshold Rule | Fraud Prec. | Sensitivity (Recall) | Specificity | Balanced Acc. | MCC | Weighted F1 | Accuracy | Review Rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fixed_0.50` | 0.6361 | 0.3973 | 0.8823 | 0.6398 | 0.3259 | **0.7001** | **0.7207** | 0.2110 |
| `validation_balanced` | 0.5275 | 0.6493 | 0.6955 | **0.6724** | **0.3373** | 0.6841 | 0.6801 | 0.4195 |
| `validation_budget_0.20` | **0.6368** | 0.3600 | **0.8942** | 0.6271 | 0.3069 | 0.6895 | 0.7162 | **0.1906** |
| `validation_recall_0.80` | 0.4281 | **0.8173** | 0.4487 | 0.6330 | 0.2647 | 0.5715 | 0.5716 | 0.6400 |
| `prevalence_0.333` (ref.) | 0.4925 | 0.7133 | 0.6285 | 0.6709 | 0.3247 | 0.6653 | 0.6567 | 0.4855 |

---

## 4. Distinction Across Evaluation Regimes (Do Not Mix)
1. **Original Manuscript Single Holdout (`n=135`):** RF meta-hybrid `0.7630` accuracy (`TP=34, FN=11, FP=21, TN=69`); XGBoost `0.7259` (`TP=24, FN=21, FP=16, TN=74`). Probability metrics `NR`; non-reproducible from published details; McNemar `p >= 0.3018`.
2. **Reconstructed Single Holdout (`seed=42`, `k=7`):** `0.6963` accuracy (`TN=67, FP=23, FN=18, TP=27`), `ROC-AUC=0.6980`, `PR-AUC=0.5628`.
3. **Prior Exploratory 3×5 CV (`revision_outputs/`):** `M5`-style 4-model average reached `ROC-AUC=0.7329`, `PR-AUC=0.6148` on `seeds 42–44`.
4. **Locked Confirmatory 10×5 Grouped CV (`antigravity_review/`):** `M5` reached `PR-AUC=0.5992` (`0.5873–0.6111`), `ROC-AUC=0.7283`, `Brier=0.1912`, `balanced_accuracy=0.6724`. Neither `M5` nor `C1` beats the original unverified `0.7630` single-holdout figure, so the paper should be repositioned around **leakage-resistant evaluation, calibrated probability ensembles, and operating-point decision support for simulated depreciation manipulation**.

