import numpy as np
import pandas as pd
from real_estate_ml.dashboard_utils import prepare_housing_data, split_housing_data, fit_and_evaluate
from real_estate_ml.dashboard_utils import FEATURES

rng = np.random.default_rng(13)
n = 80
X = np.column_stack([
    rng.uniform(700, 2800, n), rng.integers(1, 11, n),
    rng.integers(1, 6, n), rng.integers(1, 4, n),
    rng.integers(0, 4, n), rng.integers(1950, 2020, n)
])
y = 20000 + X[:, 0] * 110 + X[:, 1] * 9000 + rng.normal(0, 2000, n)
df = pd.DataFrame(X, columns=FEATURES)
df['SalePrice'] = y
clean = prepare_housing_data(df)
Xtr, Xte, ytr, yte = split_housing_data(clean)
assert len(Xtr) == 64 and len(Xte) == 16
assert not np.shares_memory(Xtr, Xte)
for model, alpha in [('Linear', None), ('Ridge', 1.0), ('Lasso', 100.0)]:
    result = fit_and_evaluate(df, model=model, degree=2, alpha=alpha)
    assert result['predictions'].shape == (16,)
    assert np.isfinite(result['predictions']).all()
    assert result['metrics']['RMSE'] >= 0
    assert len(result['pipeline'].get_feature_names_out()) == 27
try:
    prepare_housing_data(df.drop(columns='SalePrice'))
    raise AssertionError('Missing target should raise')
except ValueError:
    pass
print('Dashboard utility tests passed.')
