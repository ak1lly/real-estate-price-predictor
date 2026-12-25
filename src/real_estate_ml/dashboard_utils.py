"""Data and evaluation helpers for the optional Streamlit dashboard."""
import numpy as np
import pandas as pd
from real_estate_ml.regression import regression_metrics
from real_estate_ml.polynomial_pipeline import PolynomialRegressionPipeline
FEATURES = ["GrLivArea", "OverallQual", "BedroomAbvGr", "FullBath", "GarageCars", "YearBuilt"]


def prepare_housing_data(df, features=FEATURES):
    required = list(features) + ['SalePrice']
    missing = [name for name in required if name not in df.columns]
    if missing:
        raise ValueError('Missing required columns: ' + ', '.join(missing))
    numeric = df[required].apply(pd.to_numeric, errors='coerce').replace([np.inf, -np.inf], np.nan)
    numeric = numeric.dropna()
    if len(numeric) < 20:
        raise ValueError('Dataset needs at least 20 complete labelled property records.')
    return numeric


def split_housing_data(df, features=FEATURES, seed=42, test_fraction=0.2):
    if not 0 < test_fraction < 1:
        raise ValueError('test_fraction must be between 0 and 1')
    n = len(df)
    ids = np.random.default_rng(seed).permutation(n)
    split = int(n * (1 - test_fraction))
    if split < 5 or n - split < 2:
        raise ValueError('Dataset too small for the requested split.')
    train, test = ids[:split], ids[split:]
    X = df[list(features)].to_numpy(dtype=float)
    y = df['SalePrice'].to_numpy(dtype=float)
    return X[train], X[test], y[train], y[test]


def fit_and_evaluate(df, model='Ridge', degree=2, alpha=1.0, seed=42):
    df = prepare_housing_data(df)
    Xtr, Xte, ytr, yte = split_housing_data(df, seed=seed)
    pipeline = PolynomialRegressionPipeline(model=model, degree=degree, alpha=alpha)
    pipeline.fit(Xtr, ytr, feature_names=FEATURES)
    pred = pipeline.predict(Xte)
    return {
        'pipeline': pipeline,
        'X_train': Xtr, 'X_test': Xte,
        'y_train': ytr, 'y_test': yte,
        'predictions': pred,
        'metrics': regression_metrics(yte, pred),
    }


def coefficient_table(pipeline):
    return pd.DataFrame({
        'Feature': pipeline.get_feature_names_out(),
        'Coefficient': pipeline.model_.coef_,
    }).assign(Absolute=lambda d: d['Coefficient'].abs()).sort_values('Absolute', ascending=False)
