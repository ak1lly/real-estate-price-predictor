"""Five-fold cross-validation from scratch, using NumPy only.

Each validation fold is standardized using statistics from its training folds.
The test set should be held out *before* calling this module.
"""
import numpy as np
from real_estate_ml.regression import LinearRegression, RidgeRegression, LassoRegression, regression_metrics


def make_folds(n_samples, k=5, seed=42):
    if not (2 <= k <= n_samples):
        raise ValueError('Require 2 <= k <= number of observations')
    indices = np.random.default_rng(seed).permutation(n_samples)
    sizes = np.full(k, n_samples // k, dtype=int)
    sizes[:n_samples % k] += 1
    return np.split(indices, np.cumsum(sizes)[:-1])


def standardize_train_validation(X_train, X_val):
    mean = X_train.mean(axis=0)
    scale = X_train.std(axis=0)
    scale[scale == 0] = 1.0
    return (X_train - mean) / scale, (X_val - mean) / scale


def cross_validate(X, y, model_factory, k=5, seed=42):
    """Return mean validation MAE/RMSE and per-fold scores.

    model_factory is a zero-argument function returning a fresh estimator.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).reshape(-1)
    if X.ndim != 2 or len(X) != len(y) or not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError('X and y must be finite with matching rows')

    folds = make_folds(len(y), k, seed)
    records = []
    for fold_number, val_idx in enumerate(folds, start=1):
        train_idx = np.concatenate([f for j, f in enumerate(folds) if j != fold_number - 1])
        X_train, X_val = standardize_train_validation(X[train_idx], X[val_idx])
        model = model_factory()
        model.fit(X_train, y[train_idx])
        metrics = regression_metrics(y[val_idx], model.predict(X_val))
        records.append({'fold': fold_number, **metrics})

    return {
        'mean_mae': float(np.mean([r['MAE'] for r in records])),
        'mean_rmse': float(np.mean([r['RMSE'] for r in records])),
        'folds': records,
    }


def tune_models(X, y, ridge_alphas=(0.001, 0.01, 0.1, 1, 10, 100),
                lasso_alphas=(10, 100, 500, 1000, 5000, 10000), k=5, seed=42):
    """Search training folds and select by lowest mean validation RMSE."""
    candidates = [('Linear', None, LinearRegression)]
    candidates += [('Ridge', float(a), lambda a=a: RidgeRegression(alpha=a)) for a in ridge_alphas]
    candidates += [('Lasso', float(a), lambda a=a: LassoRegression(alpha=a)) for a in lasso_alphas]
    results = []
    for name, alpha, factory in candidates:
        cv = cross_validate(X, y, factory, k=k, seed=seed)
        results.append({'model': name, 'alpha': alpha, **cv})
    best = min(results, key=lambda row: row['mean_rmse'])
    return best, results


def build_model(name, alpha):
    if name == 'Linear':
        return LinearRegression()
    if name == 'Ridge':
        return RidgeRegression(alpha=alpha)
    if name == 'Lasso':
        return LassoRegression(alpha=alpha)
    raise ValueError(f'Unknown model: {name}')
