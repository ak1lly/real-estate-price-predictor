"""Regression CV tests, including no data leakage and deterministic folds."""
import numpy as np
from real_estate_ml.regression import LinearRegression
from real_estate_ml.cross_validation import make_folds, cross_validate, tune_models, standardize_train_validation

rng = np.random.default_rng(1)
X = rng.normal(size=(103, 4))
y = 120000 + X @ np.array([50000, -14000, 0, 7500]) + rng.normal(0, 200, size=len(X))

folds = make_folds(len(X), 5, 42)
assert [len(f) for f in folds] == [21, 21, 21, 20, 20]
assert sorted(np.concatenate(folds).tolist()) == list(range(len(X)))
assert all(np.array_equal(a,b) for a,b in zip(folds,make_folds(len(X),5,42)))
cv = cross_validate(X, y, LinearRegression, 5)
assert len(cv['folds']) == 5
assert cv['mean_rmse'] < 400, cv
best, results = tune_models(X, y, ridge_alphas=(0.01, 0.1), lasso_alphas=(100, 1000))
assert len(results) == 5
assert best['mean_rmse'] == min(r['mean_rmse'] for r in results)
# Confirm validation features are not used to compute training mean.
a = np.array([[0.], [2.]])
b = np.array([[10000.]])
za, zb = standardize_train_validation(a, b)
assert np.allclose(za.mean(axis=0), 0)
assert zb[0,0] > 1000
print('All five-fold cross-validation tests passed.')
print('Linear CV RMSE:', round(cv['mean_rmse'], 2))
print('Best model:', best['model'], 'alpha:', best['alpha'])
