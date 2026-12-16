# Dataset Documentation: CAIR-CVD-2025

## Source & Citation
* **Dataset Title:** CAIR-CVD-2025 (Mendeley Data, Version 1, Published: March 3, 2025)
* **Source URL:** https://data.mendeley.com/datasets/d9scg7j8fp/1
* **DOI:** `10.17632/d9scg7j8fp.1`
* **License:** Creative Commons Attribution 4.0 International (CC BY 4.0)

## Cohort & Data Handling Summary
* **Raw records:** `1,529`
* **Cleaned cohort:** `762` records (after deduplication, missing-value filtering, and physiological plausibility checks)
* **Target classes (`CVD Risk Level`, `762` cleaned):** `HIGH`: `368` (`48.29%`), `INTERMEDIARY`: `286` (`37.53%`), `LOW`: `108` (`14.17%`)
* **Target leakage rule:** `CVD Risk Score` is dropped prior to splitting and model training.

## Local File Path
The dataset CSV is located in this directory at:
`data/CVD Dataset.csv`
