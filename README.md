# eee436-cvd-risk-classification
Cardiovascular Disease Risk Level Classification on CAIR-CVD-2025
# Cardiovascular Disease (CVD) Risk Level Classification — EEE436 Machine Learning Project

## Overview
This repository implements an end-to-end, leakage-isolated machine learning pipeline to classify patients into three cardiovascular disease risk tiers (**`HIGH`**, **`INTERMEDIARY`**, and **`LOW`**) using clinical, biochemical, anthropometric, and lifestyle screening features from the **CAIR-CVD-2025** Bangladeshi cohort.

To prevent data leakage and account for class imbalance, all domain feature transformations, missing-value imputations, scalers, and encoders are fitted strictly on training data inside scikit-learn `Pipeline` objects under a deterministic random seed (`RANDOM_STATE = 42`).

---

## Dataset Provenance
* **Dataset Name:** CAIR-CVD-2025 (Mendeley Data, Version 1, March 3, 2025)
* **Source URL:** https://data.mendeley.com/datasets/d9scg7j8fp/1
* **DOI:** `10.17632/d9scg7j8fp.1`
* **License:** Creative Commons Attribution 4.0 International (CC BY 4.0)
* **Data Audit Summary:**
  * Raw dataset: `1,529` records
  * Cleaned cohort (after deduplication, missing-value filtering, and physiological plausibility checks): `762` records
  * Class distribution (`762` cleaned): `HIGH`: `368` (`48.29%`), `INTERMEDIARY`: `286` (`37.53%`), `LOW`: `108` (`14.17%`)
  * Leakage exclusion: `CVD Risk Score` is dropped prior to splitting and modeling.

---

## Repository Structure
```text
eee436-cvd-risk-classification/
├── README.md
├── requirements.txt
├── data/
│   ├── README_DATA.md
│   └── CAIR-CVD-2025.csv
├── notebooks/
│   └── cvd_risk_pipeline.ipynb
├── src/
│   └── run_pipeline.py
└── outputs/
    ├── nb_confusion_matrix.png
    ├── rf_untuned_confusion_matrix.png
    ├── rf_tuned_confusion_matrix.png
    ├── xgb_untuned_confusion_matrix.png
    └── xgb_tuned_confusion_matrix.png
