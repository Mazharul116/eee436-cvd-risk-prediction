# CVD Risk Prediction — EEE436 Machine Learning Project

## Overview
This repository implements an end-to-end, leakage-isolated machine learning pipeline for **CVD Risk Prediction**, classifying patients into three cardiovascular disease risk tiers (**`HIGH`**, **`INTERMEDIARY`**, and **`LOW`**) using clinical, biochemical, anthropometric, and lifestyle screening features from the **CAIR-CVD-2025** Bangladeshi cohort.

To prevent data leakage and account for class imbalance, all domain feature transformations, missing-value imputations, scalers, and encoders are fitted strictly on training data inside scikit-learn `Pipeline` objects under a deterministic random seed (`RANDOM_STATE = 42`).

---

## Dataset Provenance
- **Dataset Name:** CAIR-CVD-2025 (Mendeley Data, Version 1, March 3, 2025)
- **Source URL:** https://data.mendeley.com/datasets/d9scg7j8fp/1
- **DOI:** `10.17632/d9scg7j8fp.1`
- **License:** Creative Commons Attribution 4.0 International (CC BY 4.0)
- **Data Audit Summary:**
  - Raw dataset: `1,529` records
  - Cleaned cohort (after deduplication, missing-value filtering, and physiological plausibility checks): `762` records
  - Class distribution (`762` cleaned): `HIGH`: `368` (`48.29%`), `INTERMEDIARY`: `286` (`37.53%`), `LOW`: `108` (`14.17%`)
  - Leakage exclusion: `CVD Risk Score` is dropped prior to splitting and modeling.

---

## Repository Structure
```text
eee436-cvd-risk-prediction/
├── README.md
├── requirements.txt
├── data/
│   ├── README_DATA.md
│   └── CVD Dataset.csv
├── notebooks/
│   └── EEE436_CVD_risk_project.ipynb
├── src/
│   └── eee436_cvd_risk_project.py
└── outputs/
    ├── all_models_test_metrics.csv
    ├── classification_metrics_prf2_plot.png
    ├── cm_baseline_naive_bayes.csv
    ├── cm_baseline_naive_bayes.png
    ├── cm_complex_random_forest_tuned.csv
    ├── cm_complex_random_forest_tuned.png
    ├── cm_complex_random_forest_untuned.csv
    ├── cm_complex_random_forest_untuned.png
    ├── cm_complex_xgboost_tuned.csv
    ├── cm_complex_xgboost_tuned.png
    ├── cm_complex_xgboost_untuned.csv
    ├── cm_complex_xgboost_untuned.png
    ├── correlation_heatmap.png
    ├── cv_performance_plot.png
    ├── cv_performance_summary.csv
    ├── feature_boxplots_by_risk.png
    ├── feature_histograms_by_risk.png
    ├── final_model_error_pairs.csv
    ├── final_model_feature_importance.png
    ├── final_model_permutation_importance.csv
    ├── numeric_feature_correlation_matrix.csv
    ├── numeric_feature_iqr_outliers.csv
    ├── per_class_test_metrics.csv
    ├── roc_curves_ovr.png
    ├── section13_results_summary.json
    └── section13_results_summary.txt
```

---

## Installation & Setup
1. Clone this repository:
   ```bash
   git clone https://github.com/Mazharul116/eee436-cvd-risk-prediction.git
   cd eee436-cvd-risk-prediction
   ```
2. Install required dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Ensure the dataset file `CVD Dataset.csv` is present inside the `data/` directory (see `data/README_DATA.md`).

---

## How to Reproduce Results
### Option A: Run via Jupyter Notebook / Google Colab
1. Launch Jupyter Notebook or Google Colab:
   ```bash
   jupyter notebook notebooks/EEE436_CVD_risk_project.ipynb
   ```
2. Click **Kernel → Restart & Run All** (or **Runtime → Run all** in Colab) to execute every cell sequentially from top to bottom.

### Option B: Run via Standalone Python Script
```bash
python src/eee436_cvd_risk_project.py
```

---

## Validation Protocol & Key Results
- **Validation Design:** Stratified `80/20` train–test split (`609` training rows, `153` held-out test rows, `0` index overlap) paired with `5-fold` Stratified Cross-Validation (`RANDOM_STATE = 42`).
- **Primary Selection Metrics:** `Macro F1` and `Balanced Accuracy` (chosen alongside `Accuracy` and `Weighted F1` to reflect minority `LOW`-class performance).

### Held-Out Test Set Comparison ($n = 153$)
| Model | Accuracy | Balanced Acc | Macro Prec | Macro Rec | Macro F1 | Weighted F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (Gaussian Naive Bayes)** | **0.6667** | **0.6210** | **0.6084** | **0.6210** | **0.6116** | **0.6735** |
| **Random Forest (Untuned)** | 0.6405 | 0.5072 | 0.5924 | 0.5072 | 0.4840 | 0.6017 |
| **Random Forest (Tuned)** | 0.6209 | 0.5336 | 0.5551 | 0.5336 | 0.5362 | 0.6110 |
| **XGBoost (Untuned)** | 0.6536 | 0.5295 | 0.5546 | 0.5295 | 0.5159 | 0.6260 |
| **XGBoost (Tuned)** | 0.6536 | 0.5282 | 0.5255 | 0.5282 | 0.5163 | 0.6294 |

- **Final Selected Model:** **Baseline (Gaussian Naive Bayes)** is selected as the final model (`102 / 153` correct, `51 / 153` errors), outperforming untuned and tuned Random Forest and XGBoost across all aggregate test metrics and achieving the strongest minority-class (`LOW`) recall (`0.4545` vs. `0.0455–0.2273` for tree ensembles).

---

## Clinical & Ethical Disclaimer
This pipeline is developed strictly for academic research and decision-support exploration in **EEE436 (Machine Learning)**. It is **not** a standalone medical diagnostic tool and must not be used for autonomous clinical triage without qualified physician oversight.
