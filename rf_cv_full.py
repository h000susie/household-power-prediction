# -*- coding: utf-8 -*-
"""
rf_cv_full.py

Random Forest 全量数据 5折CV调参
- 全量 1,590,424 行 + Random Search (15 iters) + 5-fold CV
- 结果合并写入 cv_tuning_results.json
预计运行时间: ~19小时
"""

import numpy as np
import pandas as pd
import time
import json

TRAIN_PATH   = 'train.csv'
TEST_PATH    = 'test.csv'
RANDOM_STATE = 42
N_FOLDS      = 5
RF_N_ITER    = 15
THRESHOLD    = 2.0

def p(msg=''):
    print(msg, flush=True)

def rmse_score(y_true, y_pred):
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))

def mae_score(y_true, y_pred):
    return float(np.mean(np.abs(y_true - y_pred)))

def mape_score(y_true, y_pred):
    mask = y_true != 0
    if mask.sum() == 0: return 0.0
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)

def r2_score(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return float(1 - ss_res / (ss_tot + 1e-12))

# ── 数据 ──────────────────────────────────────────────────────────────────────
def load_data():
    p('Loading data...')
    t0 = time.time()
    train_df = pd.read_csv(TRAIN_PATH)
    test_df  = pd.read_csv(TEST_PATH)
    exclude  = ['Datetime', 'target_reg', 'target_cls', 'target_cls_new', 'anomaly_flag']
    for df in [train_df, test_df]:
        if 'target_cls_new' not in df.columns:
            df['target_cls_new'] = (df['target_reg'] > THRESHOLD).astype(int)
    feature_cols = [c for c in train_df.columns if c not in exclude]
    X_tr = train_df[feature_cols].values.astype(float)
    y_tr = train_df['target_reg'].values.astype(float)
    X_te = test_df[feature_cols].values.astype(float)
    y_te = test_df['target_reg'].values.astype(float)
    p(f'Loaded {len(y_tr):,} train / {len(y_te):,} test in {time.time()-t0:.1f}s')
    return X_tr, y_tr, X_te, y_te

# ── 模型 ──────────────────────────────────────────────────────────────────────
class Node:
    def __init__(self, feature_index=None, threshold=None,
                 left=None, right=None, value=None):
        self.feature_index = feature_index
        self.threshold     = threshold
        self.left          = left
        self.right         = right
        self.value         = value

class DecisionTreeRegressorScratch:
    def __init__(self, max_depth=8, min_samples_split=5, max_features=None):
        self.max_depth         = max_depth
        self.min_samples_split = min_samples_split
        self.max_features      = max_features

    def fit(self, X, y):
        self.root = self._build(X, y, 0)

    def predict(self, X):
        return np.array([self._pred1(x, self.root) for x in X])

    def _mse(self, y):
        return 0.0 if len(y) == 0 else float(np.mean((y - np.mean(y)) ** 2))

    def _best_split(self, X, y):
        n, nf = X.shape
        best_f, best_t, best_g = None, None, -1.0
        pi = self._mse(y)
        fi = np.arange(nf)
        if self.max_features:
            fi = np.random.choice(nf, min(self.max_features, nf), replace=False)
        for f in fi:
            ts = np.unique(X[:, f])
            if len(ts) > 30:
                ts = np.percentile(X[:, f], np.linspace(5, 95, 20))
            for t in ts:
                lm = X[:, f] <= t
                if lm.sum() == 0 or (~lm).sum() == 0:
                    continue
                g = pi - (lm.sum()/n * self._mse(y[lm]) +
                           (~lm).sum()/n * self._mse(y[~lm]))
                if g > best_g:
                    best_g, best_f, best_t = g, f, t
        return best_f, best_t, best_g

    def _build(self, X, y, depth):
        if depth >= self.max_depth or len(y) < self.min_samples_split or np.var(y) < 1e-10:
            return Node(value=float(np.mean(y)))
        f, t, g = self._best_split(X, y)
        if f is None or g <= 1e-12:
            return Node(value=float(np.mean(y)))
        lm = X[:, f] <= t
        return Node(feature_index=f, threshold=t,
                    left=self._build(X[lm], y[lm], depth+1),
                    right=self._build(X[~lm], y[~lm], depth+1))

    def _pred1(self, x, node):
        if node.value is not None:
            return node.value
        if x[node.feature_index] <= node.threshold:
            return self._pred1(x, node.left)
        return self._pred1(x, node.right)

class RandomForestRegressorScratch:
    def __init__(self, n_estimators=30, max_depth=10,
                 min_samples_split=5, max_features='sqrt'):
        self.n_estimators      = int(n_estimators)
        self.max_depth         = int(max_depth)
        self.min_samples_split = int(min_samples_split)
        self.max_features      = max_features

    def _mf(self, nf):
        if self.max_features == 'sqrt':
            return max(1, int(np.sqrt(nf)))
        if isinstance(self.max_features, int):
            return self.max_features
        return nf

    def fit(self, X, y):
        self.trees = []
        n, nf = X.shape
        mf = self._mf(nf)
        for _ in range(self.n_estimators):
            idx  = np.random.choice(n, n, replace=True)
            tree = DecisionTreeRegressorScratch(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                max_features=mf)
            tree.fit(X[idx], y[idx])
            self.trees.append(tree)

    def predict(self, X):
        return np.mean([t.predict(X) for t in self.trees], axis=0)

# ── CV ────────────────────────────────────────────────────────────────────────
def make_folds(n, k=5, seed=42):
    rng   = np.random.default_rng(seed)
    idx   = rng.permutation(n)
    folds = np.array_split(idx, k)
    return [(np.concatenate([folds[j] for j in range(k) if j != i]), folds[i])
            for i in range(k)]

def run_cv(params, X, y, splits):
    tr_scores, va_scores = [], []
    for fold_i, (tr_idx, va_idx) in enumerate(splits):
        X_tr, y_tr = X[tr_idx], y[tr_idx]
        X_va, y_va = X[va_idx], y[va_idx]
        t0  = time.time()
        mdl = RandomForestRegressorScratch(**params)
        mdl.fit(X_tr, y_tr)
        tr  = rmse_score(y_tr, mdl.predict(X_tr))
        va  = rmse_score(y_va, mdl.predict(X_va))
        tr_scores.append(tr)
        va_scores.append(va)
        p(f'    fold {fold_i+1}/5  train={tr:.4f}  val={va:.4f}  t={time.time()-t0:.0f}s')
    return (float(np.mean(tr_scores)), float(np.mean(va_scores)),
            float(np.std(va_scores)),
            [(float(t), float(v)) for t, v in zip(tr_scores, va_scores)])

def random_search_cv(X, y, splits, n_iter=15, seed=42):
    rng = np.random.default_rng(seed)
    param_grid = {
        'n_estimators':      [10, 20, 50, 100],
        'max_depth':         [8, 10, 12],
        'min_samples_split': [5, 10, 20],
    }
    best_val, best_params, log = float('inf'), None, []
    for i in range(n_iter):
        params = {k: rng.choice(v).item() for k, v in param_grid.items()}
        p(f'\n[{i+1}/{n_iter}] {params}')
        t0 = time.time()
        mtr, mva, sva, folds = run_cv(params, X, y, splits)
        elapsed = time.time() - t0
        mark = ' <-- best' if mva < best_val else ''
        p(f'  => train={mtr:.4f}  val={mva:.4f}±{sva:.4f}  t={elapsed:.0f}s{mark}')
        log.append({**params, 'mean_train': mtr, 'mean_val': mva,
                    'std_val': sva, 'folds': folds, 'time': round(elapsed, 1)})
        if mva < best_val:
            best_val, best_params = mva, params.copy()
    return best_params, best_val, log

# ── 主流程 ────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    np.random.seed(RANDOM_STATE)
    total_start = time.time()

    X_train, y_train, X_test, y_test = load_data()

    p()
    p('=' * 72)
    p(f'RANDOM FOREST — Random Search ({RF_N_ITER} iters) + 5-Fold CV (FULL DATA)')
    p('=' * 72)

    splits = make_folds(len(y_train), N_FOLDS, RANDOM_STATE)
    p(f'Folds created on {len(y_train):,} rows')

    best_rf, best_rf_cv, rf_log = random_search_cv(
        X_train, y_train, splits, n_iter=RF_N_ITER, seed=RANDOM_STATE)
    p(f'\nBest RF: {best_rf}  CV val={best_rf_cv:.4f}')

    p('\nTraining final RF on full data...')
    t0 = time.time()
    rf_final = RandomForestRegressorScratch(**best_rf)
    rf_final.fit(X_train, y_train)
    p(f'Full training done in {time.time()-t0:.1f}s')
    y_pred = rf_final.predict(X_test)

    best_log = next(e for e in rf_log if abs(e['mean_val'] - best_rf_cv) < 1e-8)
    rf_result = {
        'best_params':   best_rf,
        'cv_mean_train': best_log['mean_train'],
        'cv_mean_val':   best_rf_cv,
        'cv_std_val':    best_log['std_val'],
        'cv_folds':      best_log['folds'],
        'test_rmse':     rmse_score(y_test, y_pred),
        'test_mae':      mae_score(y_test, y_pred),
        'test_mape':     mape_score(y_test, y_pred),
        'test_r2':       r2_score(y_test, y_pred),
        'search_log':    rf_log,
    }
    p(f"RF test RMSE={rf_result['test_rmse']:.4f}")

    # 更新 cv_tuning_results.json
    try:
        with open('cv_tuning_results.json', 'r', encoding='utf-8') as f:
            all_results = json.load(f)
    except FileNotFoundError:
        all_results = {}

    all_results['RF'] = rf_result

    with open('cv_tuning_results.json', 'w', encoding='utf-8') as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    p('Updated: cv_tuning_results.json')

    total = time.time() - total_start
    p(f'\nTotal time: {total/3600:.2f} hr ({total/60:.0f} min)')
