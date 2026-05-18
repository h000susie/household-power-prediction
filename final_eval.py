"""
final_eval.py
使用调参得到的最优参数，在全量训练集上重新训练，在全量测试集上评估，
并与默认参数做对比。
"""

import numpy as np
import pandas as pd
import time

# 导入模型类和工具函数（hyperparameter_tuning.py 里已定义）
from hyperparameter_tuning import (
    load_data, standardize_fit, standardize_transform,
    RidgeRegressionScratch,
    DecisionTreeRegressorScratch, DecisionTreeClassifierScratch,
    RandomForestRegressorScratch,
    XGBoostStyleRegressorScratch,
    mae_score, rmse_score, mape_score, r2_score_manual,
    accuracy_score, precision_score, recall_score, f1_score,
)

RANDOM_STATE = 42

# ============================================================
# 调参得到的最优参数
# ============================================================
BEST_PARAMS = {
    'Ridge':     {'alpha': 0.001},
    'DT_Reg':    {'max_depth': 8,  'min_samples_split': 50},
    'DT_Cls':    {'max_depth': 8,  'min_samples_split': 50},
    'RF':        {'n_estimators': 100, 'max_depth': 12, 'min_samples_split': 5},
    'XGB':       {'n_estimators': 150, 'learning_rate': 0.2, 'max_depth': 6,
                  'reg_lambda': 5.0, 'subsample': 0.8, 'colsample': 0.7},
}

# 原始默认参数（用于对比）
DEFAULT_PARAMS = {
    'Ridge':     {'alpha': 1.0},
    'DT_Reg':    {'max_depth': 8,  'min_samples_split': 5},
    'DT_Cls':    {'max_depth': 8,  'min_samples_split': 5},
    'RF':        {'n_estimators': 30, 'max_depth': 10, 'min_samples_split': 5},
    'XGB':       {'n_estimators': 100, 'learning_rate': 0.1, 'max_depth': 4,
                  'reg_lambda': 1.0, 'subsample': 0.8, 'colsample': 0.8},
}

def sep(title):
    print()
    print("=" * 65)
    print(title)
    print("=" * 65)

def train_eval_reg(model, X_train, y_train, X_test, y_test):
    t0 = time.time()
    model.fit(X_train, y_train)
    elapsed = time.time() - t0
    y_pred = model.predict(X_test)
    return {
        'mae':  mae_score(y_test, y_pred),
        'rmse': rmse_score(y_test, y_pred),
        'mape': mape_score(y_test, y_pred),
        'r2':   r2_score_manual(y_test, y_pred),
        'time': elapsed,
    }

def train_eval_cls(model, X_train, y_train, X_test, y_test):
    t0 = time.time()
    model.fit(X_train, y_train)
    elapsed = time.time() - t0
    y_pred = model.predict(X_test)
    return {
        'acc':  accuracy_score(y_test, y_pred),
        'prec': precision_score(y_test, y_pred),
        'rec':  recall_score(y_test, y_pred),
        'f1':   f1_score(y_test, y_pred),
        'time': elapsed,
    }

def print_reg(name, default_res, tuned_res):
    print(f"\n[{name}]")
    print(f"  Best params : {BEST_PARAMS[name.replace(' ','_').replace('(Reg)','Reg').replace('(Cls)','Cls')]}")
    print(f"  {'Metric':<6}  {'Default':>8}  {'Tuned':>8}  {'Delta':>8}")
    print(f"  {'RMSE':<6}  {default_res['rmse']:>8.4f}  {tuned_res['rmse']:>8.4f}"
          f"  {tuned_res['rmse']-default_res['rmse']:>+8.4f}")
    print(f"  {'MAE':<6}  {default_res['mae']:>8.4f}  {tuned_res['mae']:>8.4f}"
          f"  {tuned_res['mae']-default_res['mae']:>+8.4f}")
    print(f"  {'MAPE%':<6}  {default_res['mape']:>8.2f}  {tuned_res['mape']:>8.2f}"
          f"  {tuned_res['mape']-default_res['mape']:>+8.2f}")
    print(f"  {'R2':<6}  {default_res['r2']:>8.4f}  {tuned_res['r2']:>8.4f}"
          f"  {tuned_res['r2']-default_res['r2']:>+8.4f}")
    print(f"  Train time (tuned): {tuned_res['time']:.1f}s")

def print_cls(name, default_res, tuned_res):
    print(f"\n[{name}]")
    print(f"  Best params : {BEST_PARAMS['DT_Cls']}")
    print(f"  {'Metric':<6}  {'Default':>8}  {'Tuned':>8}  {'Delta':>8}")
    print(f"  {'F1':<6}  {default_res['f1']:>8.4f}  {tuned_res['f1']:>8.4f}"
          f"  {tuned_res['f1']-default_res['f1']:>+8.4f}")
    print(f"  {'Acc':<6}  {default_res['acc']:>8.4f}  {tuned_res['acc']:>8.4f}"
          f"  {tuned_res['acc']-default_res['acc']:>+8.4f}")
    print(f"  {'Prec':<6}  {default_res['prec']:>8.4f}  {tuned_res['prec']:>8.4f}"
          f"  {tuned_res['prec']-default_res['prec']:>+8.4f}")
    print(f"  {'Rec':<6}  {default_res['rec']:>8.4f}  {tuned_res['rec']:>8.4f}"
          f"  {tuned_res['rec']-default_res['rec']:>+8.4f}")
    print(f"  Train time (tuned): {tuned_res['time']:.1f}s")


if __name__ == "__main__":
    np.random.seed(RANDOM_STATE)
    total_t0 = time.time()

    print("Loading data...")
    X_train, y_train_reg, y_train_cls, X_test, y_test_reg, y_test_cls = load_data()
    print(f"Train: {X_train.shape}  Test: {X_test.shape}")

    # 标准化（仅 Ridge 使用）
    mean_tr, std_tr = standardize_fit(X_train)
    X_train_s = standardize_transform(X_train, mean_tr, std_tr)
    X_test_s  = standardize_transform(X_test,  mean_tr, std_tr)

    # --------------------------------------------------------
    sep("1. Ridge Regression")
    print("Training default...")
    r_def = train_eval_reg(RidgeRegressionScratch(**DEFAULT_PARAMS['Ridge']),
                           X_train_s, y_train_reg, X_test_s, y_test_reg)
    print("Training tuned...")
    r_tun = train_eval_reg(RidgeRegressionScratch(**BEST_PARAMS['Ridge']),
                           X_train_s, y_train_reg, X_test_s, y_test_reg)
    print_reg("Ridge", r_def, r_tun)

    # --------------------------------------------------------
    sep("2. Decision Tree - Regression")
    print("Training default...")
    dt_reg_def = train_eval_reg(DecisionTreeRegressorScratch(**DEFAULT_PARAMS['DT_Reg']),
                                X_train, y_train_reg, X_test, y_test_reg)
    print("Training tuned...")
    dt_reg_tun = train_eval_reg(DecisionTreeRegressorScratch(**BEST_PARAMS['DT_Reg']),
                                X_train, y_train_reg, X_test, y_test_reg)
    print_reg("DT_Reg", dt_reg_def, dt_reg_tun)

    # --------------------------------------------------------
    sep("3. Decision Tree - Classification")
    print("Training default...")
    dt_cls_def = train_eval_cls(DecisionTreeClassifierScratch(**DEFAULT_PARAMS['DT_Cls']),
                                X_train, y_train_cls, X_test, y_test_cls)
    print("Training tuned...")
    dt_cls_tun = train_eval_cls(DecisionTreeClassifierScratch(**BEST_PARAMS['DT_Cls']),
                                X_train, y_train_cls, X_test, y_test_cls)
    print_cls("DT_Cls", dt_cls_def, dt_cls_tun)

    # --------------------------------------------------------
    sep("4. Random Forest")
    print("Training default...")
    rf_def = train_eval_reg(RandomForestRegressorScratch(**DEFAULT_PARAMS['RF']),
                            X_train, y_train_reg, X_test, y_test_reg)
    print("Training tuned...")
    rf_tun = train_eval_reg(RandomForestRegressorScratch(**BEST_PARAMS['RF']),
                            X_train, y_train_reg, X_test, y_test_reg)
    print_reg("RF", rf_def, rf_tun)

    # --------------------------------------------------------
    sep("5. XGBoost Simplified")
    print("Training default...")
    xgb_def = train_eval_reg(
        XGBoostStyleRegressorScratch(**DEFAULT_PARAMS['XGB'], random_state=RANDOM_STATE),
        X_train, y_train_reg, X_test, y_test_reg)
    print("Training tuned...")
    xgb_tun = train_eval_reg(
        XGBoostStyleRegressorScratch(**BEST_PARAMS['XGB'], random_state=RANDOM_STATE),
        X_train, y_train_reg, X_test, y_test_reg)
    print_reg("XGB", xgb_def, xgb_tun)

    # --------------------------------------------------------
    sep("SUMMARY - Best RMSE ranking (tuned)")
    models = [
        ("Ridge",    r_tun['rmse']),
        ("DT",       dt_reg_tun['rmse']),
        ("RF",       rf_tun['rmse']),
        ("XGBoost",  xgb_tun['rmse']),
    ]
    models.sort(key=lambda x: x[1])
    for rank, (name, rmse) in enumerate(models, 1):
        print(f"  #{rank} {name:<10} RMSE={rmse:.4f}")

    print(f"\nTotal time: {(time.time()-total_t0)/60:.1f} min")
