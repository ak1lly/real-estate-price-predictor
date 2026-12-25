"""Jointly select polynomial degree, model, and regularization via 5-fold CV."""
import numpy as np
from real_estate_ml.regression import regression_metrics
from real_estate_ml.cross_validation import make_folds
from real_estate_ml.polynomial_pipeline import PolynomialRegressionPipeline


def cross_validate_polynomial(X, y, *, model='Ridge', degree=2, alpha=1.0,
                              k=5, seed=42):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).ravel()
    if X.ndim != 2 or X.shape[0] != len(y) or not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError('X and y must be finite with matching sample counts')
    folds = make_folds(len(y), k=k, seed=seed)
    scores = []
    for i, val in enumerate(folds):
        train = np.concatenate([f for j, f in enumerate(folds) if j != i])
        pipeline = PolynomialRegressionPipeline(model=model, degree=degree, alpha=alpha)
        pipeline.fit(X[train], y[train])
        scores.append(regression_metrics(y[val], pipeline.predict(X[val])))
    return {
        'model': model, 'degree': degree, 'alpha': alpha,
        'mean_mae': float(np.mean([s['MAE'] for s in scores])),
        'mean_rmse': float(np.mean([s['RMSE'] for s in scores])),
        'folds': scores,
    }


def tune_polynomial_models(X, y, *, degrees=(1, 2, 3),
                           ridge_alphas=(0.01, 1.0, 100.0),
                           lasso_alphas=(100.0, 1000.0, 5000.0),
                           k=5, seed=42):
    results = []
    for degree in degrees:
        choices = [('Linear', None)]
        choices += [('Ridge', alpha) for alpha in ridge_alphas]
        choices += [('Lasso', alpha) for alpha in lasso_alphas]
        for model, alpha in choices:
            results.append(cross_validate_polynomial(
                X, y, model=model, degree=degree, alpha=alpha, k=k, seed=seed))
    best = min(results, key=lambda r: r['mean_rmse'])
    return best, results
