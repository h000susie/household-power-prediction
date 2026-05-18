# -*- coding: utf-8 -*-
import matplotlib
matplotlib.use('Agg')  # headless backend
import sys
sys.stdout.reconfigure(encoding="utf-8")

# ── Cell 1 ──────────────────────────
import numpy as np
import pandas as pd
import time
import warnings
warnings.filterwarnings('ignore')
import matplotlib.pyplot as plt

TRAIN_PATH = 'train.csv'
CV_FOLDS   = 5
SEED       = 42
np.random.seed(SEED)

# Subsample sizes — pure Python is slow
N_RIDGE = 30_000
N_DT    = 15_000
N_RF    =  3_000
N_XGB   =  8_000

# ── Cell 2 ──────────────────────────
# ── Metrics ──────────────────────────────────────────────────────────
def rmse(y_true, y_pred):
    return np.sqrt(np.mean((y_true - y_pred) ** 2))

def r2_score(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return 1 - ss_res / (ss_tot + 1e-12)

# ── K-Fold from scratch ───────────────────────────────────────────────
def kfold_splits(n, k=5, seed=42):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    folds = np.array_split(idx, k)
    return [
        (np.concatenate([folds[j] for j in range(k) if j != i]), folds[i])
        for i in range(k)
    ]

def cross_validate_model(model_fn, X, y, k=5):
    """Returns (mean_train_rmse, mean_val_rmse, std_val_rmse)."""
    train_rmses, val_rmses = [], []
    for tr_idx, va_idx in kfold_splits(len(y), k, SEED):
        m = model_fn()
        m.fit(X[tr_idx], y[tr_idx])
        train_rmses.append(rmse(y[tr_idx], m.predict(X[tr_idx])))
        val_rmses.append(rmse(y[va_idx], m.predict(X[va_idx])))
    return np.mean(train_rmses), np.mean(val_rmses), np.std(val_rmses)

# ── Cell 3 ──────────────────────────
# ── Ridge ─────────────────────────────────────────────────────────────
class RidgeRegressionScratch:
    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, X, y):
        n, p = X.shape
        Xc = X - X.mean(0)
        yc = y - y.mean()
        self.w = np.linalg.solve(Xc.T @ Xc + self.alpha * np.eye(p), Xc.T @ yc)
        self.b = y.mean() - X.mean(0) @ self.w

    def predict(self, X):
        return X @ self.w + self.b

# ── Cell 4 ──────────────────────────
# ── Decision Tree ──────────────────────────────────────────────────────
class _Node:
    def __init__(self, fi=None, thr=None, left=None, right=None, val=None):
        self.fi = fi; self.thr = thr
        self.left = left; self.right = right; self.val = val

class DecisionTreeRegressorScratch:
    def __init__(self, max_depth=8, min_samples_split=5, max_features=None):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features

    def fit(self, X, y):
        self.root = self._build(X, y, 0)

    def predict(self, X):
        return np.array([self._pred(x, self.root) for x in X])

    @staticmethod
    def _mse(y):
        return float(np.mean((y - y.mean()) ** 2)) if len(y) > 0 else 0.0

    def _best_split(self, X, y):
        n, p = X.shape
        parent_mse = self._mse(y)
        fi = np.arange(p)
        if self.max_features is not None:
            fi = np.random.choice(p, min(self.max_features, p), replace=False)
        bf = bt = None; bg = -1.0
        for f in fi:
            thrs = np.unique(X[:, f])
            if len(thrs) > 20:
                thrs = np.percentile(X[:, f], np.linspace(5, 95, 15))
            for t in thrs:
                lm = X[:, f] <= t
                nl, nr = lm.sum(), (~lm).sum()
                if nl == 0 or nr == 0:
                    continue
                g = parent_mse - (nl/n * self._mse(y[lm]) + nr/n * self._mse(y[~lm]))
                if g > bg:
                    bg, bf, bt = g, f, t
        return bf, bt

    def _build(self, X, y, depth):
        if depth >= self.max_depth or len(y) < self.min_samples_split or np.var(y) < 1e-10:
            return _Node(val=float(y.mean()))
        f, t = self._best_split(X, y)
        if f is None:
            return _Node(val=float(y.mean()))
        lm = X[:, f] <= t
        return _Node(f, t, self._build(X[lm], y[lm], depth+1),
                           self._build(X[~lm], y[~lm], depth+1))

    def _pred(self, x, node):
        if node.val is not None:
            return node.val
        if x[node.fi] <= node.thr:
            return self._pred(x, node.left)
        return self._pred(x, node.right)

# ── Cell 5 ──────────────────────────
# ── Random Forest ──────────────────────────────────────────────────────
class RandomForestRegressorScratch:
    def __init__(self, n_estimators=30, max_depth=10, min_samples_split=5):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split

    def fit(self, X, y):
        n, p = X.shape
        max_features = max(1, int(np.sqrt(p)))
        self.trees = []
        for _ in range(self.n_estimators):
            idx = np.random.choice(n, n, replace=True)
            tree = DecisionTreeRegressorScratch(
                self.max_depth, self.min_samples_split, max_features)
            tree.fit(X[idx], y[idx])
            self.trees.append(tree)

    def predict(self, X):
        return np.mean([t.predict(X) for t in self.trees], axis=0)

# ── Cell 6 ──────────────────────────
# ── XGBoost Simplified ─────────────────────────────────────────────────
class _XGBTree:
    def __init__(self, max_depth=4, min_samples_split=10, reg_lambda=1.0, colsample=0.8):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.reg_lambda = reg_lambda
        self.colsample = colsample

    def fit(self, X, g):
        self.root = self._build(X, g, 0)

    def predict(self, X):
        return np.array([self._pred(x, self.root) for x in X])

    def _leaf(self, g):
        return np.sum(g) / (len(g) + self.reg_lambda)

    def _score(self, g):
        return np.sum(g) ** 2 / (len(g) + self.reg_lambda + 1e-12)

    def _best_split(self, X, g):
        n, p = X.shape
        fi = np.arange(p)
        if self.colsample < 1.0:
            fi = np.random.choice(p, max(1, int(p * self.colsample)), replace=False)
        ps = self._score(g)
        bf = bt = None; bg = -1.0
        for f in fi:
            thrs = np.unique(X[:, f])
            if len(thrs) > 20:
                thrs = np.percentile(X[:, f], np.linspace(5, 95, 15))
            for t in thrs:
                lm = X[:, f] <= t
                if lm.sum() == 0 or (~lm).sum() == 0:
                    continue
                gain = self._score(g[lm]) + self._score(g[~lm]) - ps
                if gain > bg:
                    bg, bf, bt = gain, f, t
        return bf, bt

    def _build(self, X, g, depth):
        if depth >= self.max_depth or len(g) < self.min_samples_split or np.var(g) < 1e-12:
            return _Node(val=self._leaf(g))
        f, t = self._best_split(X, g)
        if f is None:
            return _Node(val=self._leaf(g))
        lm = X[:, f] <= t
        return _Node(f, t, self._build(X[lm], g[lm], depth+1),
                           self._build(X[~lm], g[~lm], depth+1))

    def _pred(self, x, node):
        if node.val is not None:
            return node.val
        if x[node.fi] <= node.thr:
            return self._pred(x, node.left)
        return self._pred(x, node.right)


class XGBoostStyleRegressorScratch:
    def __init__(self, n_estimators=100, learning_rate=0.1, max_depth=4,
                 min_samples_split=10, reg_lambda=1.0, subsample=0.8,
                 colsample=0.8, random_state=42):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.reg_lambda = reg_lambda
        self.subsample = subsample
        self.colsample = colsample
        self.random_state = random_state

    def fit(self, X, y):
        rng = np.random.default_rng(self.random_state)
        self.base_score = float(y.mean())
        pred = np.full(len(y), self.base_score)
        self.trees = []
        n = len(y)
        for _ in range(self.n_estimators):
            g = y - pred
            if self.subsample < 1.0:
                ri = rng.choice(n, max(2, int(n * self.subsample)), replace=False)
                Xs, gs = X[ri], g[ri]
            else:
                Xs, gs = X, g
            tree = _XGBTree(self.max_depth, self.min_samples_split,
                            self.reg_lambda, self.colsample)
            tree.fit(Xs, gs)
            pred += self.learning_rate * tree.predict(X)
            self.trees.append(tree)

    def predict(self, X):
        pred = np.full(X.shape[0], self.base_score)
        for t in self.trees:
            pred += self.learning_rate * t.predict(X)
        return pred

# ── Cell 7 ──────────────────────────
# ── Load & Subsample Data ──────────────────────────────────────────────
print('Loading data...')
t0 = time.time()
train_df = pd.read_csv(TRAIN_PATH)
print(f'Loaded {len(train_df):,} rows in {time.time()-t0:.1f}s')

EXCLUDE = ['Datetime', 'target_reg', 'target_cls', 'anomaly_flag']
feature_cols = [c for c in train_df.columns if c not in EXCLUDE]

X_all = train_df[feature_cols].values.astype(float)
y_all = train_df['target_reg'].values.astype(float)

# Standardize (required for Ridge, helps others)
mu = X_all.mean(0)
sigma = X_all.std(0)
sigma[sigma == 0] = 1.0
X_scaled = (X_all - mu) / sigma

rng_data = np.random.default_rng(SEED)

def subsample(X, y, n):
    idx = rng_data.choice(len(y), min(n, len(y)), replace=False)
    return X[idx], y[idx]

X_ridge, y_ridge = subsample(X_scaled, y_all, N_RIDGE)
X_dt,    y_dt    = subsample(X_scaled, y_all, N_DT)
X_rf,    y_rf    = subsample(X_scaled, y_all, N_RF)
X_xgb,   y_xgb  = subsample(X_scaled, y_all, N_XGB)

print(f'Ridge {X_ridge.shape} | DT {X_dt.shape} | RF {X_rf.shape} | XGB {X_xgb.shape}')

# ── Cell 8 ──────────────────────────
# ── Validation Curve: Ridge (alpha) ───────────────────────────────────
print('Validation Curve: Ridge (alpha)')
alphas = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]
ridge_tr, ridge_va, ridge_std = [], [], []

for alpha in alphas:
    t0 = time.time()
    tr, va, std = cross_validate_model(
        lambda a=alpha: RidgeRegressionScratch(a), X_ridge, y_ridge)
    ridge_tr.append(tr); ridge_va.append(va); ridge_std.append(std)
    print(f'  alpha={alpha:<8} train={tr:.4f}  val={va:.4f}±{std:.4f}  ({time.time()-t0:.1f}s)')

# ── Cell 9 ──────────────────────────
# ── Validation Curve: Decision Tree (max_depth) ───────────────────────
print('Validation Curve: Decision Tree (max_depth)')
depths = [1, 2, 3, 4, 5, 6, 8, 10, 12]
dt_tr, dt_va, dt_std = [], [], []

for d in depths:
    t0 = time.time()
    tr, va, std = cross_validate_model(
        lambda d=d: DecisionTreeRegressorScratch(max_depth=d), X_dt, y_dt)
    dt_tr.append(tr); dt_va.append(va); dt_std.append(std)
    print(f'  max_depth={d:<3} train={tr:.4f}  val={va:.4f}±{std:.4f}  ({time.time()-t0:.1f}s)')

# ── Cell 10 ──────────────────────────
# ── Validation Curve: Random Forest (n_estimators) ────────────────────
print('Validation Curve: Random Forest (n_estimators, max_depth=10)')
rf_n_ests = [3, 5, 10, 20, 30, 50]
rf_tr, rf_va, rf_std = [], [], []

for n in rf_n_ests:
    t0 = time.time()
    tr, va, std = cross_validate_model(
        lambda n=n: RandomForestRegressorScratch(n_estimators=n, max_depth=10),
        X_rf, y_rf)
    rf_tr.append(tr); rf_va.append(va); rf_std.append(std)
    print(f'  n_estimators={n:<3} train={tr:.4f}  val={va:.4f}±{std:.4f}  ({time.time()-t0:.1f}s)')

# ── Cell 11 ──────────────────────────
# ── Validation Curve: XGBoost (n_estimators) ──────────────────────────
print('Validation Curve: XGBoost (n_estimators, lr=0.1, depth=4)')
xgb_n_ests = [10, 30, 50, 80, 100, 150]
xgb_tr, xgb_va, xgb_std = [], [], []

for n in xgb_n_ests:
    t0 = time.time()
    tr, va, std = cross_validate_model(
        lambda n=n: XGBoostStyleRegressorScratch(
            n_estimators=n, learning_rate=0.1, max_depth=4),
        X_xgb, y_xgb)
    xgb_tr.append(tr); xgb_va.append(va); xgb_std.append(std)
    print(f'  n_estimators={n:<4} train={tr:.4f}  val={va:.4f}±{std:.4f}  ({time.time()-t0:.1f}s)')

# ── Cell 12 ──────────────────────────
# ── Plot Validation Curves ─────────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Validation Curves — Train vs 5-Fold CV RMSE', fontsize=14, fontweight='bold')

# Ridge
ax = axes[0, 0]
ax.semilogx(alphas, ridge_tr, 'b-o', label='Train RMSE')
ax.semilogx(alphas, ridge_va, 'r-s', label='CV RMSE')
ax.fill_between(alphas,
    np.array(ridge_va) - np.array(ridge_std),
    np.array(ridge_va) + np.array(ridge_std),
    alpha=0.2, color='red')
ax.set_xlabel('alpha (log scale)')
ax.set_ylabel('RMSE')
ax.set_title('Ridge: alpha')
ax.legend(); ax.grid(True, alpha=0.3)
ax.text(0.02, 0.97, 'Low alpha → Low Bias, High Var\nHigh alpha → High Bias, Low Var',
        transform=ax.transAxes, va='top', fontsize=8, color='gray')

# DT
ax = axes[0, 1]
ax.plot(depths, dt_tr, 'b-o', label='Train RMSE')
ax.plot(depths, dt_va, 'r-s', label='CV RMSE')
ax.fill_between(depths,
    np.array(dt_va) - np.array(dt_std),
    np.array(dt_va) + np.array(dt_std),
    alpha=0.2, color='red')
ax.set_xlabel('max_depth')
ax.set_ylabel('RMSE')
ax.set_title('Decision Tree: max_depth')
ax.legend(); ax.grid(True, alpha=0.3)
ax.text(0.02, 0.97, 'Shallow → Underfit (High Bias)\nDeep → Overfit (High Var)',
        transform=ax.transAxes, va='top', fontsize=8, color='gray')

# RF
ax = axes[1, 0]
ax.plot(rf_n_ests, rf_tr, 'b-o', label='Train RMSE')
ax.plot(rf_n_ests, rf_va, 'r-s', label='CV RMSE')
ax.fill_between(rf_n_ests,
    np.array(rf_va) - np.array(rf_std),
    np.array(rf_va) + np.array(rf_std),
    alpha=0.2, color='red')
ax.set_xlabel('n_estimators')
ax.set_ylabel('RMSE')
ax.set_title('Random Forest: n_estimators')
ax.legend(); ax.grid(True, alpha=0.3)
ax.text(0.02, 0.97, 'More trees → Lower Variance\n(Bagging reduces variance, not bias)',
        transform=ax.transAxes, va='top', fontsize=8, color='gray')

# XGB
ax = axes[1, 1]
ax.plot(xgb_n_ests, xgb_tr, 'b-o', label='Train RMSE')
ax.plot(xgb_n_ests, xgb_va, 'r-s', label='CV RMSE')
ax.fill_between(xgb_n_ests,
    np.array(xgb_va) - np.array(xgb_std),
    np.array(xgb_va) + np.array(xgb_std),
    alpha=0.2, color='red')
ax.set_xlabel('n_estimators')
ax.set_ylabel('RMSE')
ax.set_title('XGBoost: n_estimators')
ax.legend(); ax.grid(True, alpha=0.3)
ax.text(0.02, 0.97, 'More rounds → Lower Bias\n(Boosting reduces bias sequentially)',
        transform=ax.transAxes, va='top', fontsize=8, color='gray')

plt.tight_layout()
plt.savefig('validation_curves.png', dpi=150, bbox_inches='tight')
# plt.show()
print('Saved: validation_curves.png')

# ── Cell 13 ──────────────────────────
def learning_curve(model_fn, X, y, sizes, k=5):
    train_means, val_means, val_stds = [], [], []
    for n in sizes:
        n = min(n, len(y))
        idx = np.random.choice(len(y), n, replace=False)
        Xs, ys = X[idx], y[idx]
        tr, va, std = cross_validate_model(model_fn, Xs, ys, k)
        train_means.append(tr); val_means.append(va); val_stds.append(std)
        print(f'  n={n:<6} train={tr:.4f}  val={va:.4f}±{std:.4f}')
    return train_means, val_means, val_stds

# ── Cell 14 ──────────────────────────
print('Learning Curve: Ridge')
ridge_lc_tr, ridge_lc_va, ridge_lc_std = learning_curve(
    lambda: RidgeRegressionScratch(alpha=1.0),
    X_ridge, y_ridge,
    sizes=[500, 1000, 2000, 5000, 10000, 20000, 30000])
ridge_lc_sizes = [500, 1000, 2000, 5000, 10000, 20000, 30000]

# ── Cell 15 ──────────────────────────
print('Learning Curve: Decision Tree (max_depth=8)')
dt_lc_tr, dt_lc_va, dt_lc_std = learning_curve(
    lambda: DecisionTreeRegressorScratch(max_depth=8),
    X_dt, y_dt,
    sizes=[500, 1000, 2000, 4000, 8000, 15000])
dt_lc_sizes = [500, 1000, 2000, 4000, 8000, 15000]

# ── Cell 16 ──────────────────────────
print('Learning Curve: Random Forest (n_est=20, depth=10)')
rf_lc_tr, rf_lc_va, rf_lc_std = learning_curve(
    lambda: RandomForestRegressorScratch(n_estimators=20, max_depth=10),
    X_rf, y_rf,
    sizes=[200, 500, 1000, 2000, 3000])
rf_lc_sizes = [200, 500, 1000, 2000, 3000]

# ── Cell 17 ──────────────────────────
print('Learning Curve: XGBoost (n_est=50, lr=0.1, depth=4)')
xgb_lc_tr, xgb_lc_va, xgb_lc_std = learning_curve(
    lambda: XGBoostStyleRegressorScratch(n_estimators=50, learning_rate=0.1, max_depth=4),
    X_xgb, y_xgb,
    sizes=[500, 1000, 2000, 4000, 8000])
xgb_lc_sizes = [500, 1000, 2000, 4000, 8000]

# ── Cell 18 ──────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Learning Curves — Train vs 5-Fold CV RMSE vs Training Size', fontsize=14, fontweight='bold')

configs = [
    (axes[0,0], 'Ridge (alpha=1.0)',           ridge_lc_sizes, ridge_lc_tr, ridge_lc_va, ridge_lc_std),
    (axes[0,1], 'Decision Tree (max_depth=8)', dt_lc_sizes,    dt_lc_tr,    dt_lc_va,    dt_lc_std),
    (axes[1,0], 'Random Forest (n_est=20)',    rf_lc_sizes,    rf_lc_tr,    rf_lc_va,    rf_lc_std),
    (axes[1,1], 'XGBoost (n_est=50, lr=0.1)', xgb_lc_sizes,   xgb_lc_tr,   xgb_lc_va,   xgb_lc_std),
]

for ax, title, sizes, tr, va, std in configs:
    tr_arr = np.array(tr)
    va_arr = np.array(va)
    std_arr = np.array(std)
    ax.plot(sizes, tr_arr, 'b-o', label='Train RMSE')
    ax.plot(sizes, va_arr, 'r-s', label='CV RMSE')
    ax.fill_between(sizes, va_arr - std_arr, va_arr + std_arr,
                    alpha=0.2, color='red')
    gap = va_arr[-1] - tr_arr[-1]
    ax.text(0.98, 0.97, f'Gap={gap:.4f}',
            transform=ax.transAxes, ha='right', va='top', fontsize=9,
            color='purple', fontweight='bold')
    ax.set_xlabel('Training Set Size')
    ax.set_ylabel('RMSE')
    ax.set_title(title)
    ax.legend(); ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('learning_curves.png', dpi=150, bbox_inches='tight')
# plt.show()
print('Saved: learning_curves.png')

# ── Cell 19 ──────────────────────────
def bias_variance_decomp(model_fn, X, y, B=30, test_frac=0.2, seed=42):
    rng = np.random.default_rng(seed)
    n = len(y)
    test_n = max(100, int(n * test_frac))
    test_idx = rng.choice(n, test_n, replace=False)
    pool_idx = np.setdiff1d(np.arange(n), test_idx)

    X_test, y_test = X[test_idx], y[test_idx]
    X_pool, y_pool = X[pool_idx], y[pool_idx]
    n_pool = len(y_pool)

    all_preds = np.zeros((B, test_n))
    for b in range(B):
        boot = rng.choice(n_pool, n_pool, replace=True)
        m = model_fn()
        m.fit(X_pool[boot], y_pool[boot])
        all_preds[b] = m.predict(X_test)

    mean_pred = all_preds.mean(0)
    bias2    = float(np.mean((mean_pred - y_test) ** 2))
    variance = float(np.mean(np.var(all_preds, axis=0)))
    total    = float(np.mean((all_preds - y_test[np.newaxis, :]) ** 2))
    noise    = max(0.0, total - bias2 - variance)
    return bias2, variance, noise, total

# ── Cell 20 ──────────────────────────
B = 25  # bootstrap iterations

print('Bias-Variance: Ridge (alpha=1.0)')
t0 = time.time()
ridge_b2, ridge_var, ridge_noise, ridge_total = bias_variance_decomp(
    lambda: RidgeRegressionScratch(alpha=1.0), X_ridge, y_ridge, B=B)
print(f'  bias²={ridge_b2:.4f}  var={ridge_var:.4f}  noise={ridge_noise:.4f}  total={ridge_total:.4f}  ({time.time()-t0:.1f}s)')

print('Bias-Variance: Decision Tree (max_depth=8)')
t0 = time.time()
dt_b2, dt_var, dt_noise, dt_total = bias_variance_decomp(
    lambda: DecisionTreeRegressorScratch(max_depth=8), X_dt, y_dt, B=B)
print(f'  bias²={dt_b2:.4f}  var={dt_var:.4f}  noise={dt_noise:.4f}  total={dt_total:.4f}  ({time.time()-t0:.1f}s)')

print('Bias-Variance: Random Forest (n_est=20, depth=10)')
t0 = time.time()
rf_b2, rf_var, rf_noise, rf_total = bias_variance_decomp(
    lambda: RandomForestRegressorScratch(n_estimators=20, max_depth=10), X_rf, y_rf, B=B)
print(f'  bias²={rf_b2:.4f}  var={rf_var:.4f}  noise={rf_noise:.4f}  total={rf_total:.4f}  ({time.time()-t0:.1f}s)')

print('Bias-Variance: XGBoost (n_est=50, lr=0.1, depth=4)')
t0 = time.time()
xgb_b2, xgb_var, xgb_noise, xgb_total = bias_variance_decomp(
    lambda: XGBoostStyleRegressorScratch(
        n_estimators=50, learning_rate=0.1, max_depth=4),
    X_xgb, y_xgb, B=B)
print(f'  bias²={xgb_b2:.4f}  var={xgb_var:.4f}  noise={xgb_noise:.4f}  total={xgb_total:.4f}  ({time.time()-t0:.1f}s)')

# ── Cell 21 ──────────────────────────
models    = ['Ridge', 'Decision Tree', 'Random Forest', 'XGBoost']
bias2s    = [ridge_b2,    dt_b2,    rf_b2,    xgb_b2]
variances = [ridge_var,   dt_var,   rf_var,   xgb_var]
noises    = [ridge_noise, dt_noise, rf_noise, xgb_noise]
totals    = [ridge_total, dt_total, rf_total, xgb_total]

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle(f'Bias-Variance Decomposition (Bootstrap B={B})', fontsize=13, fontweight='bold')

x = np.arange(len(models))
w = 0.5

# Stacked bars
ax = axes[0]
b1 = ax.bar(x, bias2s,    w, label='Bias²',    color='steelblue')
b2 = ax.bar(x, variances, w, bottom=bias2s,    label='Variance', color='tomato')
b3 = ax.bar(x, noises,    w,
            bottom=np.array(bias2s) + np.array(variances),
            label='Noise', color='lightgray')
ax.plot(x, totals, 'k^--', markersize=8, label='Total MSE', zorder=5)
ax.set_xticks(x); ax.set_xticklabels(models, rotation=10)
ax.set_ylabel('MSE')
ax.set_title('Bias² + Variance + Noise')
ax.legend(); ax.grid(True, axis='y', alpha=0.3)

for bar, val in zip(b1, bias2s):
    if val > 0.005:
        ax.text(bar.get_x() + w/2, val/2, f'{val:.3f}',
                ha='center', va='center', fontsize=8, color='white', fontweight='bold')
for bar, val, bot in zip(b2, variances, bias2s):
    if val > 0.005:
        ax.text(bar.get_x() + w/2, bot + val/2, f'{val:.3f}',
                ha='center', va='center', fontsize=8, color='white', fontweight='bold')

# Bias ratio horizontal bars
ax = axes[1]
bias_ratio = [b / (b + v + 1e-12) for b, v in zip(bias2s, variances)]
colors = ['steelblue' if r > 0.5 else 'tomato' for r in bias_ratio]
bars = ax.barh(models, bias_ratio, color=colors, alpha=0.8)
ax.axvline(0.5, color='black', linestyle='--', linewidth=1.5, label='50/50')
ax.set_xlabel('Bias² / (Bias² + Variance)')
ax.set_title('Bias-Dominated vs Variance-Dominated')
ax.set_xlim(0, 1); ax.legend(); ax.grid(True, axis='x', alpha=0.3)
for i, (r, b, v) in enumerate(zip(bias_ratio, bias2s, variances)):
    label = f'High Bias ({100*r:.0f}%)' if r > 0.5 else f'High Var ({100*(1-r):.0f}%)'
    ax.text(min(r + 0.02, 0.95), i, label, va='center', fontsize=8)

plt.tight_layout()
plt.savefig('bias_variance_decomp.png', dpi=150, bbox_inches='tight')
# plt.show()
print('Saved: bias_variance_decomp.png')

# ── Cell 22 ──────────────────────────
print('Bias-Variance vs max_depth (Decision Tree)')
bv_depths = [1, 2, 3, 4, 5, 6, 8, 10]
bv_b2, bv_var, bv_noise, bv_total = [], [], [], []

for d in bv_depths:
    t0 = time.time()
    b2, var, noise, total = bias_variance_decomp(
        lambda d=d: DecisionTreeRegressorScratch(max_depth=d),
        X_dt, y_dt, B=20)
    bv_b2.append(b2); bv_var.append(var)
    bv_noise.append(noise); bv_total.append(total)
    print(f'  depth={d}  bias²={b2:.4f}  var={var:.4f}  total={total:.4f}  ({time.time()-t0:.1f}s)')

# ── Cell 23 ──────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('Bias-Variance Tradeoff vs max_depth (Decision Tree)', fontsize=13, fontweight='bold')

ax = axes[0]
ax.plot(bv_depths, bv_b2,    'b-o', label='Bias²', linewidth=2)
ax.plot(bv_depths, bv_var,   'r-s', label='Variance', linewidth=2)
ax.plot(bv_depths, bv_total, 'g-^', label='Total MSE', linewidth=2.5)
opt = int(np.argmin(bv_total))
ax.axvline(bv_depths[opt], color='gray', linestyle='--', alpha=0.8)
ax.text(bv_depths[opt]+0.15, max(bv_total)*0.9,
        f'Optimal\ndepth={bv_depths[opt]}', fontsize=9, color='gray')
ax.set_xlabel('max_depth'); ax.set_ylabel('MSE')
ax.set_title('Bias² and Variance vs max_depth')
ax.legend(); ax.grid(True, alpha=0.3)

ax = axes[1]
ax.stackplot(bv_depths, bv_b2, bv_var,
             labels=['Bias²', 'Variance'],
             colors=['steelblue', 'tomato'], alpha=0.75)
ax.plot(bv_depths, bv_total, 'g-^', label='Total MSE', linewidth=2, color='darkgreen')
ax.set_xlabel('max_depth'); ax.set_ylabel('MSE')
ax.set_title('Bias-Variance Composition (Stacked Area)')
ax.legend(loc='upper right'); ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('bias_variance_vs_complexity.png', dpi=150, bbox_inches='tight')
# plt.show()
print('Saved: bias_variance_vs_complexity.png')

# ── Cell 24 ──────────────────────────
print('=' * 72)
print('BIAS-VARIANCE ANALYSIS SUMMARY')
print('=' * 72)

rows = []
for name, b2, var, noise, total in zip(models, bias2s, variances, noises, totals):
    bias_pct = 100 * b2 / (b2 + var + 1e-12)
    var_pct  = 100 * var / (b2 + var + 1e-12)
    if bias_pct > 60:
        diag = 'Underfitting (High Bias)'
    elif var_pct > 60:
        diag = 'Overfitting (High Variance)'
    else:
        diag = 'Balanced'
    rows.append((name, b2, var, total, bias_pct, var_pct, diag))

print(f'{"Model":<16} {"Bias²":>7} {"Var":>7} {"Total":>7} {"Bias%":>7} {"Var%":>7}  Diagnosis')
print('-' * 72)
for name, b2, var, total, bp, vp, diag in rows:
    print(f'{name:<16} {b2:>7.4f} {var:>7.4f} {total:>7.4f} {bp:>6.1f}% {vp:>6.1f}%  {diag}')

print()
print('Key Observations:')
print('  Ridge     : large sample size makes regularization less effective; mostly high-bias')
print('  DTree     : deep tree memorizes data → high variance; shallow → high bias')
print('  RF        : bagging averages out tree variance → lower variance than single DT')
print('  XGBoost   : sequential bias reduction; regularization limits variance')

# ── Cell 25 ──────────────────────────
def cross_validate_folds(model_fn, X, y, k=5):
    """返回每个 fold 的 (train_rmse, val_rmse)。"""
    train_rmses, val_rmses = [], []
    for tr_idx, va_idx in kfold_splits(len(y), k, SEED):
        m = model_fn()
        m.fit(X[tr_idx], y[tr_idx])
        train_rmses.append(rmse(y[tr_idx], m.predict(X[tr_idx])))
        val_rmses.append(rmse(y[va_idx], m.predict(X[va_idx])))
    return train_rmses, val_rmses

print("Collecting per-fold RMSE for CV robustness plot...")

cv_configs = [
    ("Ridge\n(alpha=1.0)",        lambda: RidgeRegressionScratch(alpha=1.0),
     X_ridge, y_ridge),
    ("Decision Tree\n(depth=8)",   lambda: DecisionTreeRegressorScratch(max_depth=8),
     X_dt, y_dt),
    ("Random Forest\n(n=20,d=10)", lambda: RandomForestRegressorScratch(n_estimators=20, max_depth=10),
     X_rf, y_rf),
    ("XGBoost\n(n=50,lr=0.1)",    lambda: XGBoostStyleRegressorScratch(n_estimators=50, learning_rate=0.1, max_depth=4),
     X_xgb, y_xgb),
]

fold_train_data, fold_val_data, model_labels = [], [], []
for label, fn, Xm, ym in cv_configs:
    import time as _t; t0 = _t.time()
    tr_folds, va_folds = cross_validate_folds(fn, Xm, ym)
    fold_train_data.append(tr_folds)
    fold_val_data.append(va_folds)
    model_labels.append(label)
    print(f"  {label.replace(chr(10), ' ')}  val={np.mean(va_folds):.4f}±{np.std(va_folds):.4f}  ({_t.time()-t0:.1f}s)")

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle("5-Fold CV Robustness — Per-Fold RMSE Distribution", fontsize=13, fontweight="bold")

colors = ["steelblue", "tomato", "seagreen", "darkorange"]

# Left: Val RMSE boxplot — 每个点是一个 fold
ax = axes[0]
bp = ax.boxplot(fold_val_data, patch_artist=True, widths=0.5,
                medianprops=dict(color="black", linewidth=2))
for patch, color in zip(bp["boxes"], colors):
    patch.set_facecolor(color); patch.set_alpha(0.7)
for i, (vals, color) in enumerate(zip(fold_val_data, colors), 1):
    ax.scatter([i]*5, vals, color=color, zorder=5, s=50,
               edgecolors="black", linewidth=0.8)
ax.set_xticks(range(1, 5))
ax.set_xticklabels(model_labels, fontsize=9)
ax.set_ylabel("Val RMSE")
ax.set_title("Per-Fold Val RMSE (Box = stability across folds)")
ax.grid(True, axis="y", alpha=0.3)

# Right: Train vs Val mean + std error bar
ax = axes[1]
x = np.arange(len(model_labels))
w = 0.35
train_means = [np.mean(t) for t in fold_train_data]
val_means   = [np.mean(v) for v in fold_val_data]
val_stds    = [np.std(v)  for v in fold_val_data]
ax.bar(x - w/2, train_means, w, label="Train RMSE (mean)", color="steelblue", alpha=0.8)
ax.bar(x + w/2, val_means,   w, label="Val RMSE (mean)",   color="tomato",    alpha=0.8,
       yerr=val_stds, capsize=5, error_kw=dict(elinewidth=1.5))
ax.set_xticks(x)
ax.set_xticklabels(model_labels, fontsize=9)
ax.set_ylabel("RMSE")
ax.set_title("Train vs Val RMSE  (Error bar = CV std)")
ax.legend()
ax.grid(True, axis="y", alpha=0.3)
for xi, (tr, va, std) in enumerate(zip(train_means, val_means, val_stds)):
    gap = va - tr
    ax.text(xi, va + std + max(val_means)*0.01, f"gap={gap:.3f}",
            ha="center", fontsize=8, color="purple", fontweight="bold")

plt.tight_layout()
plt.savefig("cv_robustness.png", dpi=150, bbox_inches="tight")
# plt.show()
print("Saved: cv_robustness.png")

