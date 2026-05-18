# -*- coding: utf-8 -*-
"""
cv_tuning.py

5折交叉验证超参数调优：Ridge、Decision Tree、Random Forest、XGBoost
  Ridge : 全量数据 + Grid Search  + 5-fold CV
  DT    : 全量数据 + Grid Search  + 5-fold CV
  RF    : 25K子样本 + Random Search (15 iters) + 5-fold CV
  XGB   : 50K子样本 + Random Search (10 iters) + 5-fold CV

输出：
  cv_tuning.log           实时进度（建议用 -u 跑）
  cv_tuning_results.json  所有CV结果 + 最优参数 + 测试集指标
"""

import numpy as np
import pandas as pd
import time
import itertools
import json
import sys

# ── 配置 ──────────────────────────────────────────────────────────────────────
TRAIN_PATH    = 'train.csv'
TEST_PATH     = 'test.csv'
RANDOM_STATE  = 42
N_FOLDS       = 5
RF_TUNE_SIZE  = 25_000
XGB_TUNE_SIZE = 50_000
RF_N_ITER     = 15
XGB_N_ITER    = 10
THRESHOLD     = 2.0

def p(msg=''):
    print(msg, flush=True)

# ── 指标 ──────────────────────────────────────────────────────────────────────
def rmse_score(y_true, y_pred):
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))

def mae_score(y_true, y_pred):
    return float(np.mean(np.abs(y_true - y_pred)))

def mape_score(y_true, y_pred):
    mask = y_true != 0
    if mask.sum() == 0:
        return 0.0
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)

def r2_score(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return float(1 - ss_res / (ss_tot + 1e-12))

# ── 数据加载 ──────────────────────────────────────────────────────────────────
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

def subsample(X, y, size, seed=42):
    if size is None or size >= len(y):
        return X, y
    idx = np.random.default_rng(seed).choice(len(y), size=size, replace=False)
    return X[idx], y[idx]

# ── 模型类 ────────────────────────────────────────────────────────────────────
class RidgeRegressionScratch:
    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, X, y):
        n, d    = X.shape
        Xm, ym  = X.mean(0), y.mean()
        Xc      = X - Xm
        yc      = y - ym
        self.w  = np.linalg.inv(Xc.T @ Xc + self.alpha * np.eye(d)) @ (Xc.T @ yc)
        self.b  = ym - Xm @ self.w

    def predict(self, X):
        return X @ self.w + self.b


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
        self.n_features_ = X.shape[1]
        self.root = self._build(X, y, 0)

    def predict(self, X):
        return np.array([self._pred1(x, self.root) for x in X])

    def _mse(self, y):
        return 0 if len(y) == 0 else float(np.mean((y - np.mean(y)) ** 2))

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


class XGBoostStyleTree:
    def __init__(self, max_depth=3, min_samples_split=10,
                 reg_lambda=1.0, gamma=0.0, colsample=1.0):
        self.max_depth         = int(max_depth)
        self.min_samples_split = int(min_samples_split)
        self.reg_lambda        = float(reg_lambda)
        self.gamma             = float(gamma)
        self.colsample         = float(colsample)

    def fit(self, X, g):
        self.n_features_ = X.shape[1]
        self.root = self._build(X, g, 0)

    def predict(self, X):
        return np.array([self._pred1(x, self.root) for x in X])

    def _leaf(self, g):
        return float(np.sum(g) / (len(g) + self.reg_lambda))

    def _score(self, g):
        return float(np.sum(g)**2 / (len(g) + self.reg_lambda + 1e-12))

    def _best_split(self, X, g):
        n, nf = X.shape
        fi = np.arange(nf)
        if self.colsample < 1.0:
            fi = np.random.choice(nf, max(1, int(nf*self.colsample)), replace=False)
        ps = self._score(g)
        bf, bt, bg = None, None, -1.0
        for f in fi:
            ts = np.unique(X[:, f])
            if len(ts) > 30:
                ts = np.percentile(X[:, f], np.linspace(5, 95, 20))
            for t in ts:
                lm = X[:, f] <= t
                if lm.sum() == 0 or (~lm).sum() == 0:
                    continue
                gain = self._score(g[lm]) + self._score(g[~lm]) - ps - self.gamma
                if gain > bg:
                    bg, bf, bt = gain, f, t
        return bf, bt, bg

    def _build(self, X, g, depth):
        if depth >= self.max_depth or len(g) < self.min_samples_split or np.var(g) < 1e-12:
            return Node(value=self._leaf(g))
        f, t, gain = self._best_split(X, g)
        if f is None or gain <= 1e-12:
            return Node(value=self._leaf(g))
        lm = X[:, f] <= t
        return Node(feature_index=f, threshold=t,
                    left=self._build(X[lm], g[lm], depth+1),
                    right=self._build(X[~lm], g[~lm], depth+1))

    def _pred1(self, x, node):
        if node.value is not None:
            return node.value
        if x[node.feature_index] <= node.threshold:
            return self._pred1(x, node.left)
        return self._pred1(x, node.right)


class XGBoostStyleRegressorScratch:
    def __init__(self, n_estimators=100, learning_rate=0.1, max_depth=3,
                 min_samples_split=10, reg_lambda=1.0, gamma=0.0,
                 subsample=0.8, colsample=0.8, random_state=42):
        self.n_estimators      = int(n_estimators)
        self.learning_rate     = float(learning_rate)
        self.max_depth         = int(max_depth)
        self.min_samples_split = int(min_samples_split)
        self.reg_lambda        = float(reg_lambda)
        self.gamma             = float(gamma)
        self.subsample         = float(subsample)
        self.colsample         = float(colsample)
        self.random_state      = int(random_state)

    def fit(self, X, y):
        rng = np.random.default_rng(self.random_state)
        self.base_score = float(np.mean(y))
        pred = np.full(len(y), self.base_score)
        self.trees = []
        n = len(y)
        for _ in range(self.n_estimators):
            g = y - pred
            if self.subsample < 1.0:
                idx = rng.choice(n, max(2, int(n*self.subsample)), replace=False)
                Xs, gs = X[idx], g[idx]
            else:
                Xs, gs = X, g
            tree = XGBoostStyleTree(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                reg_lambda=self.reg_lambda,
                gamma=self.gamma,
                colsample=self.colsample)
            tree.fit(Xs, gs)
            pred += self.learning_rate * tree.predict(X)
            self.trees.append(tree)

    def predict(self, X):
        pred = np.full(X.shape[0], self.base_score)
        for tree in self.trees:
            pred += self.learning_rate * tree.predict(X)
        return pred


# ── 5折CV基础函数 ─────────────────────────────────────────────────────────────
def make_folds(n, k=5, seed=42):
    rng   = np.random.default_rng(seed)
    idx   = rng.permutation(n)
    folds = np.array_split(idx, k)
    return [(np.concatenate([folds[j] for j in range(k) if j != i]), folds[i])
            for i in range(k)]


def run_cv(model_class, params, X, y, splits, standardize=False):
    """返回 (mean_train, mean_val, std_val, [(tr1,va1), ...])"""
    tr_scores, va_scores = [], []
    for tr_idx, va_idx in splits:
        X_tr, y_tr = X[tr_idx], y[tr_idx]
        X_va, y_va = X[va_idx], y[va_idx]
        if standardize:
            mu = X_tr.mean(0); sg = X_tr.std(0); sg[sg == 0] = 1.0
            X_tr = (X_tr - mu) / sg
            X_va = (X_va - mu) / sg
        mdl = model_class(**params)
        mdl.fit(X_tr, y_tr)
        tr_scores.append(rmse_score(y_tr, mdl.predict(X_tr)))
        va_scores.append(rmse_score(y_va, mdl.predict(X_va)))
    return (float(np.mean(tr_scores)), float(np.mean(va_scores)),
            float(np.std(va_scores)),
            [(float(t), float(v)) for t, v in zip(tr_scores, va_scores)])


def grid_search_cv(model_class, param_grid, X, y, splits, standardize=False):
    keys   = list(param_grid.keys())
    combos = list(itertools.product(*param_grid.values()))
    best_val, best_params, log = float('inf'), None, []
    for i, combo in enumerate(combos):
        params = dict(zip(keys, combo))
        t0 = time.time()
        mtr, mva, sva, folds = run_cv(model_class, params, X, y, splits, standardize)
        elapsed = time.time() - t0
        mark = ' <-- best' if mva < best_val else ''
        p(f'  [{i+1:2d}/{len(combos)}] {params}  '
          f'train={mtr:.4f}  val={mva:.4f}±{sva:.4f}  t={elapsed:.0f}s{mark}')
        log.append({**{k: (v.item() if hasattr(v, 'item') else v) for k, v in params.items()},
                    'mean_train': mtr, 'mean_val': mva, 'std_val': sva,
                    'folds': folds, 'time': round(elapsed, 1)})
        if mva < best_val:
            best_val, best_params = mva, params.copy()
    return best_params, best_val, log


def random_search_cv(model_class, param_grid, X, y, splits,
                     n_iter=15, seed=42, fixed_params=None, standardize=False):
    fixed_params = fixed_params or {}
    rng = np.random.default_rng(seed)
    best_val, best_params, log = float('inf'), None, []
    for i in range(n_iter):
        params = {k: rng.choice(v).item() for k, v in param_grid.items()}
        all_p  = {**params, **fixed_params}
        t0 = time.time()
        mtr, mva, sva, folds = run_cv(model_class, all_p, X, y, splits, standardize)
        elapsed = time.time() - t0
        mark = ' <-- best' if mva < best_val else ''
        p(f'  [{i+1:2d}/{n_iter}] {params}  '
          f'train={mtr:.4f}  val={mva:.4f}±{sva:.4f}  t={elapsed:.0f}s{mark}')
        log.append({**{k: (v.item() if hasattr(v, 'item') else v) for k, v in params.items()},
                    'mean_train': mtr, 'mean_val': mva, 'std_val': sva,
                    'folds': folds, 'time': round(elapsed, 1)})
        if mva < best_val:
            best_val, best_params = mva, all_p.copy()
    return best_params, best_val, log


def section(title):
    p(); p('=' * 72); p(title); p('=' * 72)


# ── 主流程 ────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    np.random.seed(RANDOM_STATE)
    total_start = time.time()
    results = {}

    X_train, y_train, X_test, y_test = load_data()

    # ── 1. Ridge ──────────────────────────────────────────────────────────────
    section('1. RIDGE — Grid Search + 5-Fold CV (full data)')
    splits_ridge = make_folds(len(y_train), N_FOLDS, RANDOM_STATE)
    p(f'Folds created on {len(y_train):,} rows')

    ridge_grid = {'alpha': [0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]}
    best_ridge, best_ridge_cv, ridge_log = grid_search_cv(
        RidgeRegressionScratch, ridge_grid,
        X_train, y_train, splits_ridge, standardize=True)
    p(f'\nBest Ridge: {best_ridge}  CV val={best_ridge_cv:.4f}')

    p('Training final Ridge on full data...')
    mu_r = X_train.mean(0); sg_r = X_train.std(0); sg_r[sg_r == 0] = 1.0
    X_tr_s = (X_train - mu_r) / sg_r
    X_te_s = (X_test  - mu_r) / sg_r
    t0 = time.time()
    ridge_final = RidgeRegressionScratch(**best_ridge)
    ridge_final.fit(X_tr_s, y_train)
    p(f'Full training done in {time.time()-t0:.1f}s')
    y_pred_ridge = ridge_final.predict(X_te_s)

    best_ridge_log = next(e for e in ridge_log
                          if abs(e['mean_val'] - best_ridge_cv) < 1e-8)
    results['Ridge'] = {
        'best_params':   {k: (v.item() if hasattr(v,'item') else v)
                          for k, v in best_ridge.items()},
        'cv_mean_train': best_ridge_log['mean_train'],
        'cv_mean_val':   best_ridge_cv,
        'cv_std_val':    best_ridge_log['std_val'],
        'cv_folds':      best_ridge_log['folds'],
        'test_rmse':     rmse_score(y_test, y_pred_ridge),
        'test_mae':      mae_score(y_test, y_pred_ridge),
        'test_mape':     mape_score(y_test, y_pred_ridge),
        'test_r2':       r2_score(y_test, y_pred_ridge),
        'search_log':    ridge_log,
    }
    p(f"Ridge test RMSE={results['Ridge']['test_rmse']:.4f}")

    # ── 2. Decision Tree ───────────────────────────────────────────────────────
    section('2. DECISION TREE — Grid Search + 5-Fold CV (full data)')
    splits_dt = make_folds(len(y_train), N_FOLDS, RANDOM_STATE)

    dt_grid = {
        'max_depth':         [4, 6, 8, 10, 12],
        'min_samples_split': [5, 10, 20, 50],
    }
    best_dt, best_dt_cv, dt_log = grid_search_cv(
        DecisionTreeRegressorScratch, dt_grid,
        X_train, y_train, splits_dt, standardize=False)
    p(f'\nBest DT: {best_dt}  CV val={best_dt_cv:.4f}')

    p('Training final DT on full data...')
    t0 = time.time()
    dt_final = DecisionTreeRegressorScratch(**best_dt)
    dt_final.fit(X_train, y_train)
    p(f'Full training done in {time.time()-t0:.1f}s')
    y_pred_dt = dt_final.predict(X_test)

    best_dt_log = next(e for e in dt_log
                       if abs(e['mean_val'] - best_dt_cv) < 1e-8)
    results['DT'] = {
        'best_params':   {k: (v.item() if hasattr(v,'item') else v)
                          for k, v in best_dt.items()},
        'cv_mean_train': best_dt_log['mean_train'],
        'cv_mean_val':   best_dt_cv,
        'cv_std_val':    best_dt_log['std_val'],
        'cv_folds':      best_dt_log['folds'],
        'test_rmse':     rmse_score(y_test, y_pred_dt),
        'test_mae':      mae_score(y_test, y_pred_dt),
        'test_mape':     mape_score(y_test, y_pred_dt),
        'test_r2':       r2_score(y_test, y_pred_dt),
        'search_log':    dt_log,
    }
    p(f"DT test RMSE={results['DT']['test_rmse']:.4f}")

    # ── 3. Random Forest ───────────────────────────────────────────────────────
    section(f'3. RANDOM FOREST — Random Search ({RF_N_ITER} iters) + 5-Fold CV ({RF_TUNE_SIZE:,} rows)')
    X_rf, y_rf = subsample(X_train, y_train, RF_TUNE_SIZE, RANDOM_STATE)
    splits_rf  = make_folds(len(y_rf), N_FOLDS, RANDOM_STATE)
    p(f'Subsample: {len(y_rf):,} rows')

    rf_grid = {
        'n_estimators':      [10, 20, 50, 100],
        'max_depth':         [8, 10, 12],
        'min_samples_split': [5, 10, 20],
    }
    best_rf, best_rf_cv, rf_log = random_search_cv(
        RandomForestRegressorScratch, rf_grid,
        X_rf, y_rf, splits_rf,
        n_iter=RF_N_ITER, seed=RANDOM_STATE)
    p(f'\nBest RF: {best_rf}  CV val={best_rf_cv:.4f}')

    p('Training final RF on full data...')
    t0 = time.time()
    rf_final = RandomForestRegressorScratch(**best_rf)
    rf_final.fit(X_train, y_train)
    p(f'Full training done in {time.time()-t0:.1f}s')
    y_pred_rf = rf_final.predict(X_test)

    best_rf_log = next(e for e in rf_log
                       if abs(e['mean_val'] - best_rf_cv) < 1e-8)
    results['RF'] = {
        'best_params':   {k: (v.item() if hasattr(v,'item') else v)
                          for k, v in best_rf.items()},
        'cv_mean_train': best_rf_log['mean_train'],
        'cv_mean_val':   best_rf_cv,
        'cv_std_val':    best_rf_log['std_val'],
        'cv_folds':      best_rf_log['folds'],
        'test_rmse':     rmse_score(y_test, y_pred_rf),
        'test_mae':      mae_score(y_test, y_pred_rf),
        'test_mape':     mape_score(y_test, y_pred_rf),
        'test_r2':       r2_score(y_test, y_pred_rf),
        'search_log':    rf_log,
    }
    p(f"RF test RMSE={results['RF']['test_rmse']:.4f}")

    # ── 4. XGBoost ────────────────────────────────────────────────────────────
    section(f'4. XGBOOST — Random Search ({XGB_N_ITER} iters) + 5-Fold CV ({XGB_TUNE_SIZE:,} rows)')
    X_xgb, y_xgb = subsample(X_train, y_train, XGB_TUNE_SIZE, RANDOM_STATE)
    splits_xgb   = make_folds(len(y_xgb), N_FOLDS, RANDOM_STATE)
    p(f'Subsample: {len(y_xgb):,} rows')

    xgb_grid = {
        'n_estimators':  [50, 100, 150],
        'learning_rate': [0.05, 0.1, 0.2],
        'max_depth':     [3, 4, 6],
        'reg_lambda':    [0.5, 1.0, 5.0],
        'subsample':     [0.7, 0.8, 1.0],
        'colsample':     [0.7, 0.8, 1.0],
    }
    best_xgb, best_xgb_cv, xgb_log = random_search_cv(
        XGBoostStyleRegressorScratch, xgb_grid,
        X_xgb, y_xgb, splits_xgb,
        n_iter=XGB_N_ITER, seed=RANDOM_STATE,
        fixed_params={'random_state': RANDOM_STATE})
    p(f'\nBest XGB: {best_xgb}  CV val={best_xgb_cv:.4f}')

    p('Training final XGB on full data...')
    t0 = time.time()
    xgb_final = XGBoostStyleRegressorScratch(**best_xgb)
    xgb_final.fit(X_train, y_train)
    p(f'Full training done in {time.time()-t0:.1f}s')
    y_pred_xgb = xgb_final.predict(X_test)

    best_xgb_log = next(e for e in xgb_log
                        if abs(e['mean_val'] - best_xgb_cv) < 1e-8)
    results['XGB'] = {
        'best_params':   {k: (v.item() if hasattr(v,'item') else v)
                          for k, v in best_xgb.items()},
        'cv_mean_train': best_xgb_log['mean_train'],
        'cv_mean_val':   best_xgb_cv,
        'cv_std_val':    best_xgb_log['std_val'],
        'cv_folds':      best_xgb_log['folds'],
        'test_rmse':     rmse_score(y_test, y_pred_xgb),
        'test_mae':      mae_score(y_test, y_pred_xgb),
        'test_mape':     mape_score(y_test, y_pred_xgb),
        'test_r2':       r2_score(y_test, y_pred_xgb),
        'search_log':    xgb_log,
    }
    p(f"XGB test RMSE={results['XGB']['test_rmse']:.4f}")

    # ── 保存结果 ──────────────────────────────────────────────────────────────
    with open('cv_tuning_results.json', 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    p('\nSaved: cv_tuning_results.json')

    # ── 最终汇总 ──────────────────────────────────────────────────────────────
    section('FINAL SUMMARY')
    p(f'{"Model":<16} {"Best Params":<55} {"CV Val":>8} {"±Std":>7} {"Test RMSE":>10}')
    p('-' * 100)
    for name, res in results.items():
        pstr = str(res['best_params'])[:54]
        p(f'{name:<16} {pstr:<55} '
          f'{res["cv_mean_val"]:>8.4f} {res["cv_std_val"]:>7.4f} '
          f'{res["test_rmse"]:>10.4f}')

    total = time.time() - total_start
    p(f'\nTotal time: {total/3600:.2f} hr ({total/60:.0f} min)')
