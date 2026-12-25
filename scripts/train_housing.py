"""Train/validate from scratch on Kaggle Ames housing.

Usage: python scripts/train_housing.py data/train.csv
Requires: numpy and pandas; no scikit-learn.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from real_estate_ml.regression import regression_metrics
from real_estate_ml.cross_validation import tune_models, build_model, standardize_train_validation

FEATURES = ["GrLivArea", "OverallQual", "BedroomAbvGr", "FullBath", "GarageCars", "YearBuilt"]


def main(csv_path):
    df = pd.read_csv(csv_path)
    df = df[FEATURES + ["SalePrice"]].dropna()
    X = df[FEATURES].to_numpy(dtype=float)
    y = df["SalePrice"].to_numpy(dtype=float)

    # Hold out test set before any model selection.
    indices = np.random.default_rng(42).permutation(len(X))
    split = int(0.8 * len(X))
    X_train, y_train = X[indices[:split]], y[indices[:split]]
    X_test, y_test = X[indices[split:]], y[indices[split:]]

    best, candidates = tune_models(X_train, y_train, k=5, seed=42)
    print('5-fold cross-validation (training data only):')
    print(f"{'Model':<8} {'alpha':>10} {'CV MAE':>14} {'CV RMSE':>14}")
    for result in candidates:
        alpha_label = '-' if result['alpha'] is None else f"{result['alpha']:g}"
        print(f"{result['model']:<8} {alpha_label:>10} "
              f"${result['mean_mae']:>12,.0f} ${result['mean_rmse']:>12,.0f}")

    print(f"\nBest: {best['model']} (alpha={best['alpha']})")
    # Fit training-set normalization, then apply to never-seen test data.
    Z_train, Z_test = standardize_train_validation(X_train, X_test)
    final_model = build_model(best['model'], best['alpha'])
    final_model.fit(Z_train, y_train)
    metrics = regression_metrics(y_test, final_model.predict(Z_test))
    print(f"Hold-out test: MAE=${metrics['MAE']:,.0f}, "
          f"RMSE=${metrics['RMSE']:,.0f}, R2={metrics['R2']:.3f}")
    print('Feature coefficients (per standard deviation):')
    for feature, coef in zip(FEATURES, final_model.coef_):
        print(f'  {feature:<16} {coef:>12,.2f}')


if __name__ == '__main__':
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path('data/train.csv'))
