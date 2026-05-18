# -*- coding: utf-8 -*-
"""
rf_final.py
用 rf_cv_full.py 已完成的8次随机搜索结果，直接训练最终模型并写入 JSON。
"""

import numpy as np
import pandas as pd
import time
import json
import gc

from rf_cv_full import (
    RandomForestRegressorScratch,
    rmse_score, mae_score, mape_score, r2_score,
    load_data,
)

# ── 从日志中提取的8次搜索结果 ──────────────────────────────────────────────────
SEARCH_LOG = [
    {'n_estimators': 10,  'max_depth': 12, 'min_samples_split': 10,
     'mean_train': 0.7397, 'mean_val': 0.7518, 'std_val': 0.0014, 'time': 2031.0,
     'folds': [[0.7417,0.7533],[0.7387,0.7522],[0.7378,0.7493],[0.7402,0.7528],[0.7400,0.7514]]},
    {'n_estimators': 20,  'max_depth': 10, 'min_samples_split': 20,
     'mean_train': 0.7932, 'mean_val': 0.7973, 'std_val': 0.0014, 'time': 3245.0,
     'folds': [[0.7950,0.7987],[0.7926,0.7981],[0.7921,0.7952],[0.7933,0.7984],[0.7927,0.7962]]},
    {'n_estimators': 10,  'max_depth': 12, 'min_samples_split': 5,
     'mean_train': 0.7407, 'mean_val': 0.7530, 'std_val': 0.0022, 'time': 2008.0,
     'folds': [[0.7430,0.7552],[0.7406,0.7543],[0.7431,0.7541],[0.7389,0.7523],[0.7379,0.7491]]},
    {'n_estimators': 10,  'max_depth': 10, 'min_samples_split': 20,
     'mean_train': 0.7959, 'mean_val': 0.8000, 'std_val': 0.0016, 'time': 6160.0,
     'folds': [[0.7963,0.7998],[0.7951,0.8008],[0.7947,0.7974],[0.7972,0.8024],[0.7962,0.7997]]},
    {'n_estimators': 50,  'max_depth': 12, 'min_samples_split': 20,  # ← best
     'mean_train': 0.7372, 'mean_val': 0.7488, 'std_val': 0.0017, 'time': 10380.0,
     'folds': [[0.7369,0.7481],[0.7384,0.7513],[0.7358,0.7463],[0.7371,0.7498],[0.7376,0.7484]]},
    {'n_estimators': 100, 'max_depth': 10, 'min_samples_split': 5,
     'mean_train': 0.7918, 'mean_val': 0.7959, 'std_val': 0.0006, 'time': 26768.0,
     'folds': [[0.7924,0.7960],[0.7914,0.7967],[0.7920,0.7948],[0.7909,0.7960],[0.7925,0.7961]]},
    {'n_estimators': 100, 'max_depth': 10, 'min_samples_split': 10,
     'mean_train': 0.7918, 'mean_val': 0.7959, 'std_val': 0.0007, 'time': 16881.0,
     'folds': [[0.7918,0.7956],[0.7916,0.7969],[0.7927,0.7953],[0.7915,0.7966],[0.7916,0.7952]]},
    {'n_estimators': 20,  'max_depth': 8,  'min_samples_split': 20,
     'mean_train': 0.8273, 'mean_val': 0.8284, 'std_val': 0.0008, 'time': 3831.0,
     'folds': [[0.8282,0.8289],[0.8263,0.8287],[0.8300,0.8295],[0.8255,0.8277],[0.8264,0.8273]]},
]

BEST_PARAMS = {'n_estimators': 50, 'max_depth': 12, 'min_samples_split': 20}
BEST_LOG    = SEARCH_LOG[4]  # index 4 = iter [5/15]

if __name__ == '__main__':
    np.random.seed(42)

    X_train, y_train, X_test, y_test = load_data()

    print(f'\nBest params: {BEST_PARAMS}  (CV val RMSE={BEST_LOG["mean_val"]:.4f})')
    print('Training final RF on full data...')
    t0 = time.time()
    rf = RandomForestRegressorScratch(**BEST_PARAMS)
    rf.fit(X_train, y_train)
    print(f'Done in {time.time()-t0:.1f}s')

    del X_train, y_train
    gc.collect()

    print('Predicting on test set...')
    y_pred = rf.predict(X_test)

    result = {
        'best_params':   BEST_PARAMS,
        'cv_mean_train': BEST_LOG['mean_train'],
        'cv_mean_val':   BEST_LOG['mean_val'],
        'cv_std_val':    BEST_LOG['std_val'],
        'cv_folds':      BEST_LOG['folds'],
        'cv_n_iters':    len(SEARCH_LOG),
        'test_rmse':     rmse_score(y_test, y_pred),
        'test_mae':      mae_score(y_test, y_pred),
        'test_mape':     mape_score(y_test, y_pred),
        'test_r2':       r2_score(y_test, y_pred),
        'search_log':    SEARCH_LOG,
    }
    print(f"test RMSE={result['test_rmse']:.4f}  MAE={result['test_mae']:.4f}  R2={result['test_r2']:.4f}")

    try:
        with open('cv_tuning_results.json', 'r', encoding='utf-8') as f:
            all_results = json.load(f)
    except FileNotFoundError:
        all_results = {}

    all_results['RF'] = result

    with open('cv_tuning_results.json', 'w', encoding='utf-8') as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print('Updated: cv_tuning_results.json')
