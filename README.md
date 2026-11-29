# Calibrated Heterogeneous Fraud Ensemble

Reproducibility code and locked grouped cross-validation results for the
revised study on simulated depreciation manipulation in data-constrained
financial statements.

## Proposed method

The final method (`M5`) is an unweighted probability ensemble of four diverse
learners:

- calibrated Extra Trees;
- robust-scaled logistic regression;
- histogram gradient boosting; and
- regularized XGBoost.

All preprocessing, calibration, model fitting, and operating-point selection
are performed inside the applicable training folds. The confirmatory protocol
uses 10 repetitions of 5-fold stratified grouped cross-validation, with a
3-fold inner out-of-fold procedure where required.

## Main locked results

Under the locked 10×5 grouped evaluation, M5 achieved:

| Metric | Value |
|---|---:|
| PR-AUC | 0.5992 |
| ROC-AUC | 0.7283 |
| Brier score | 0.1912 |
| Log loss | 0.5685 |

See `results/COMPLETE_TABLE4_LOCKED_10x5.csv` for the complete comparison and
`results/THRESHOLD_COMPARISON.csv` for the operating-point analysis.

## Repository structure

- `01_data_audit.py`–`04_build_mapping_schema.py`: audit and reconstruction
  checks;
- `05_run_locked_evaluation.py`: principal M1–M5 and C1 evaluation;
- `06_complete_table4_baselines.py`: remaining B1–B3 comparisons;
- `candidate_config.json`: locked seeds, folds, metrics, and model settings;
- `results/`: compact verification outputs used in the revised manuscript;
- `requirements.txt`: pinned Python dependencies.

## Data availability

The underlying firm-level dataset is not included in this public repository
because its distribution is subject to access and confidentiality restrictions.
Access requests should be directed to the corresponding author and will be
considered subject to the applicable institutional and data-use requirements.
Place an authorized copy named `ikincihile_tum.csv` in the local project root
before running the analysis.

## Reproduction

The original analysis used Python 3.11.9 on Windows.

```powershell
python -m pip install -r requirements.txt
python 05_run_locked_evaluation.py
python 06_complete_table4_baselines.py
```

The archived scripts retain the original absolute project root
(`C:\research\Ayse`) to preserve the exact executed source. On another computer,
change only the `ROOT` constants and the `dataset` entry in
`candidate_config.json` to the local project location.

## Citation and archival DOI

The versioned reproducibility archive is available from Zenodo:
<https://doi.org/10.5281/zenodo.24642405>.

Please also cite the associated article when it becomes available.


