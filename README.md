# Household Power Consumption Prediction

Short-term (1-hour-ahead) prediction of household active power using four machine learning models implemented **from scratch** in pure Python + NumPy — no scikit-learn, no XGBoost library.

**Dataset:** UCI Individual Household Electric Power Consumption (1.59M rows, 7 raw channels expanded to 55 features)

---

## Results

| Rank | Model | Test RMSE | Test R² |
|------|-------|-----------|---------|
| 1 | XGBoost | **0.7189** | **0.4060** |
| 2 | Random Forest | 0.7271 | 0.3923 |
| 3 | Decision Tree | 0.7542 | 0.3461 |
| 4 | Ridge Regression | 0.7802 | 0.3002 |

---

## Key Features

- **55-dimensional feature engineering** from 7 raw time-series channels: time cyclical encoding (sin/cos), short- and long-term lag features, local statistics
- **Bias-variance decomposition** to quantify error sources for each model
- **Time-series-aware validation** — hold-out split respects temporal order to avoid data leakage
- All four models built from scratch: gradient descent (Ridge), recursive partitioning (DT), bagging (RF), gradient boosting (XGBoost)

---

## Files

| File | Description |
|------|-------------|
| `ridge_from_scratch.ipynb` | Ridge regression implementation and analysis |
| `decision_tree_from_scratch.ipynb` | Decision tree from scratch |
| `random_forest_from_scratch.ipynb` | Random forest (bagging ensemble) |
| `XGBoost_simplified_from_scratch.ipynb` | Simplified gradient boosting from scratch |
| `bias_variance_analysis.ipynb` | Bias-variance decomposition for all models |
| `cv_tuning.py` | Cross-validation hyperparameter search |
| `rf_cv_full.py` | Full-data random forest CV tuning |
| `final_eval.py` | Final model evaluation on test set |

> **Data files not included** (train.csv ~837 MB, test.csv ~240 MB).
> Download from [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption) and place in the project root before running.

---

## Best Hyperparameters

| Model | Best Params | Val RMSE |
|-------|-------------|----------|
| Ridge | alpha = 10.0 | 0.8786 |
| Decision Tree | max_depth = 8, min_samples_split = 50 | 0.8415 |
| Random Forest | n_estimators = 50, max_depth = 12, min_samples_split = 20 | 0.7488 |
| XGBoost | n_estimators = 150, lr = 0.2, max_depth = 6, lambda = 5.0, subsample = 0.8 | 0.7805 |

---

## Dependencies

```bash
pip install numpy pandas matplotlib python-docx
```

Python 3.8+ recommended. No ML libraries required — all models are implemented from scratch.
