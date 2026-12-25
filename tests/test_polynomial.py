"""Tests for feature expansion and leakage-safe cross-validation."""
import numpy as np
from real_estate_ml.polynomial_features import PolynomialFeatures
from real_estate_ml.polynomial_pipeline import PolynomialRegressionPipeline
from real_estate_ml.polynomial_cv import cross_validate_polynomial, tune_polynomial_models

X = np.array([[2., 3.], [4., 5.]])
p = PolynomialFeatures(degree=2)
assert p.fit_transform(X).shape == (2, 5)
assert np.allclose(p.transform(X), [[2, 3, 4, 6, 9], [4, 5, 16, 20, 25]])
assert p.get_feature_names_out() == ['x0', 'x1', 'x0^2', 'x0 * x1', 'x1^2']
assert PolynomialFeatures(3).fit_transform(X).shape == (2, 9)

rng = np.random.default_rng(123)
X = rng.uniform(-2, 2, size=(120, 2))
y = 250000 + 11000 * X[:, 0] + 35000 * X[:, 1]**2 + rng.normal(0, 30, len(X))

linear = cross_validate_polynomial(X, y, model='Linear', degree=1)
quadratic = cross_validate_polynomial(X, y, model='Linear', degree=2)
assert quadratic['mean_rmse'] < 100, quadratic
assert quadratic['mean_rmse'] < linear['mean_rmse'] * 0.02
best, results = tune_polynomial_models(X, y, degrees=(1, 2), ridge_alphas=(0.01,),
                                       lasso_alphas=(100,))
assert len(results) == 6
assert best['degree'] == 2
assert best['mean_rmse'] == min(r['mean_rmse'] for r in results)

# Predictions should not change when another validation point is added.
tr = X[:80]
val = X[80:81]
model = PolynomialRegressionPipeline(model='Ridge', degree=2, alpha=0.01)
model.fit(tr, y[:80])
p1 = model.predict(val)
p2 = model.predict(np.vstack([val, [1000., -1000.]]))[:1]
assert np.allclose(p1, p2)
assert model.get_feature_names_out() == ['x0', 'x1', 'x0^2', 'x0 * x1', 'x1^2']
print('All polynomial expansion and cross-validation tests passed.')
print('Degree 1 CV RMSE:', round(linear['mean_rmse'], 2))
print('Degree 2 CV RMSE:', round(quadratic['mean_rmse'], 2))
