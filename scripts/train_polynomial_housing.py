"""Ames house price modeling with polynomial regression.

Usage: python scripts/train_polynomial_housing.py data/train.csv
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from real_estate_ml.polynomial_cv import tune_polynomial_models
from real_estate_ml.polynomial_pipeline import PolynomialRegressionPipeline
from real_estate_ml.regression import regression_metrics
from real_estate_ml.dashboard_utils import FEATURES



def main(path, plots=False, plot_dir="plots"):
    df = pd.read_csv(path)
    df = df[FEATURES + ['SalePrice']].dropna()
    X = df[FEATURES].to_numpy(dtype=float)
    y = df['SalePrice'].to_numpy(dtype=float)

    rng = np.random.default_rng(42)
    order = rng.permutation(len(y))
    split = int(0.8 * len(y))
    tr, te = order[:split], order[split:]
    X_train, X_test, y_train, y_test = X[tr], X[te], y[tr], y[te]

    best, candidates = tune_polynomial_models(X_train, y_train)
    print('5-fold CV (training data only):')
    print(f"{'Model':<8} {'Degree':>6} {'Alpha':>10} {'CV MAE':>14} {'CV RMSE':>14}")
    for r in candidates:
        alpha = '-' if r['alpha'] is None else f"{r['alpha']:g}"
        print(f"{r['model']:<8} {r['degree']:>6} {alpha:>10} "
              f"${r['mean_mae']:>12,.0f} ${r['mean_rmse']:>12,.0f}")

    print(f"\nWinner: {best['model']}, degree={best['degree']}, alpha={best['alpha']}")
    final = PolynomialRegressionPipeline(
        model=best['model'], degree=best['degree'], alpha=best['alpha'])
    final.fit(X_train, y_train, feature_names=FEATURES)
    predictions = final.predict(X_test)
    metrics = regression_metrics(y_test, predictions)
    print(f"Hold-out test: MAE=${metrics['MAE']:,.0f}, "
          f"RMSE=${metrics['RMSE']:,.0f}, R2={metrics['R2']:.3f}")
    print(f'Number of expanded features: {len(final.get_feature_names_out())}')
    if plots:
        from real_estate_ml.visualizations import save_diagnostic_plots
        files = save_diagnostic_plots(y_test, predictions, candidates, plot_dir)
        print('\nSaved diagnostic plots:')
        for file in files:
            print(f'  {file}')
    print('Largest absolute standardized-feature coefficients:')
    coef = final.model_.coef_
    names = final.get_feature_names_out()
    for idx in np.argsort(np.abs(coef))[-10:][::-1]:
        print(f'  {names[idx]:<42} {coef[idx]:>12,.2f}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', nargs='?', type=Path, default=Path('data/train.csv'))
    parser.add_argument('--plots', action='store_true', help='Save diagnostic PNG charts')
    parser.add_argument('--plot-dir', default='plots', help='Output folder for charts (default: plots)')
    args = parser.parse_args()
    main(args.path, plots=args.plots, plot_dir=args.plot_dir)
