# Machine Learning Models from Scratch — Hyperparameter Tuning & Analysis

Course project: four ML regression models implemented from scratch in pure Python + NumPy, tuned and evaluated on a household electricity consumption dataset.

---

## File Overview

### Python Scripts

| File | Role | Reads | Writes |
|---|---|---|---|
| `hyperparameter_tuning.py` | **Core module.** All four model implementations (Ridge, Decision Tree, Random Forest, XGBoost) plus hold-out tuning logic. Imported by other scripts. | `train.csv`, `test.csv` | — |
| `cv_tuning.py` | 5-fold CV tuning for Ridge, DT, and XGBoost. Ridge/DT on full 1.59M rows; XGBoost on 50K subsample (10 iterations). | `train.csv`, `test.csv` | `cv_tuning_results.json` |
| `rf_cv_full.py` | Random Forest 5-fold CV tuning on the full 1.59M-row dataset (8 random search iterations). | `train.csv`, `test.csv` | — |
| `rf_final.py` | Trains the final RF model with the best params from `rf_cv_full.py`, then writes RF results to the JSON. | `train.csv`, `test.csv` | `cv_tuning_results.json` |
| `final_eval.py` | Evaluates all four models (tuned vs default params) on the full test set. Imports model classes from `hyperparameter_tuning.py`. | `train.csv`, `test.csv` | — |
| `bv_analysis_standalone.py` | Generates all five bias-variance diagnostic plots. | `train.csv` | `*.png` (×5) |
| `generate_report.py` | Assembles the final Word report from the five PNG figures. Numeric results are hardcoded from `cv_tuning_results.json`. | `*.png` (×5) | `ML_Report.docx` |

### Data Files (not included — place in the same directory before running)

| File | Description | Size |
|---|---|---|
| `train.csv` | Training set: 1,590,424 rows × 55 features | ~837 MB |
| `test.csv` | Test set: 456,144 rows × 55 features | ~240 MB |

Target column: `target_reg` (continuous, household active power in kW).

### Output / Reference Files

| File | Description |
|---|---|
| `cv_tuning_results.json` | All CV search results + best params + test-set metrics for all four models. Source of truth for the numbers in the report. |
| `ML_Report.docx` | Final Word report (Section 3 Methodology + Section 4 Experimental Study and Result Analysis). |
| `调参报告.md` | Chinese hyperparameter tuning report with full search tables, CV leakage analysis, and timing statistics. |
| `validation_curves.png` | Figure 1: Validation curves for each model. |
| `learning_curves.png` | Figure 2: Learning curves for each model. |
| `bias_variance_decomp.png` | Figure 3: Bootstrap Bias-Variance decomposition. |
| `bias_variance_vs_complexity.png` | Figure 4: Bias², Variance, and Total MSE vs Decision Tree max_depth. |
| `cv_robustness.png` | Figure 5: Per-fold RMSE distribution across 5-fold CV. |

---

## Execution Order

> **Warning:** All models are pure Python + NumPy with no C/C++ acceleration.
> Total end-to-end runtime on a standard laptop is approximately **31 hours**.

```
Step 1 — CV tuning for Ridge, DT, XGBoost
    python cv_tuning.py
    Runtime: Ridge ~2 min | DT ~295 min | XGB ~135 min
    Output:  cv_tuning_results.json (Ridge, DT, XGB entries)

Step 2 — RF CV tuning on full data
    python rf_cv_full.py
    Runtime: ~1188 min (~20 hours)

Step 3 — RF final training
    python rf_final.py
    Runtime: ~37 min
    Output:  cv_tuning_results.json (RF entry added)

Step 4 — Bias-variance analysis & plot generation
    python bv_analysis_standalone.py
    Runtime: ~60–90 min (uses subsamples)
    Output:  5 × .png figures

Step 5 — Generate Word report
    python generate_report.py
    Runtime: <1 min
    Output:  ML_Report.docx
```

Steps 1–4 are independent of each other (each reads directly from the CSV files).
Step 5 requires the five PNG files produced by Step 4.

---

## Final Results

| Rank | Model | Default RMSE | Tuned RMSE | MAE | R² |
|---|---|---|---|---|---|
| 1 | XGBoost | 0.7256 | **0.7189** | 0.4875 | 0.4060 |
| 2 | Random Forest | 0.7333 | **0.7271** | 0.4977 | 0.3923 |
| 3 | Decision Tree | 0.7542 | 0.7542 | 0.5130 | 0.3461 |
| 4 | Ridge | 0.7802 | 0.7802 | 0.5383 | 0.3002 |

**Note on Decision Tree:** 5-fold CV on this time-series dataset produces an overly optimistic score for deep trees due to temporal data leakage (random fold assignment places temporally adjacent samples in different folds). The result above comes from a subsampled hold-out search (50K rows, 80/20 split), which is more reliable for time-series data. See Section 4.1.2 of `ML_Report.docx` for details.

---

## Best Hyperparameters

| Model | Best Parameters | Val RMSE (CV) |
|---|---|---|
| Ridge | alpha = 10.0 | 0.8786 |
| Decision Tree | max_depth = 8, min_samples_split = 50 | 0.8415 (hold-out) |
| Random Forest | n_estimators = 50, max_depth = 12, min_samples_split = 20 | 0.7488 |
| XGBoost | n_estimators = 150, learning_rate = 0.2, max_depth = 6, reg_lambda = 5.0, subsample = 0.8, colsample = 0.7 | 0.7805 |

---

## Dependencies

```
numpy
pandas
python-docx
matplotlib
```

Install with:

```
pip install numpy pandas python-docx matplotlib
```

Python 3.8+ recommended. No sklearn, xgboost, or other ML libraries required — all models are implemented from scratch.
