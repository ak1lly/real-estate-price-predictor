"""Save diagnostic figures for the real-estate regression experiment."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Works on servers and terminals without a display.
import matplotlib.pyplot as plt


def save_diagnostic_plots(y_true, y_pred, candidates, output_dir='plots'):
    """Save four PNG figures and return their paths.

    Expects predictions from an untouched hold-out set and CV candidate records.
    """
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()
    if y_true.shape != y_pred.shape or not len(y_true):
        raise ValueError('Predictions and labels must have the same nonempty shape')
    if not np.isfinite(y_true).all() or not np.isfinite(y_pred).all():
        raise ValueError('Predictions and labels must be finite')
    folder = Path(output_dir)
    folder.mkdir(parents=True, exist_ok=True)
    paths = []

    def save(fig, filename):
        fig.tight_layout()
        path = folder / filename
        fig.savefig(path, dpi=160, bbox_inches='tight')
        plt.close(fig)
        paths.append(path)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(y_true, y_pred, alpha=0.55, s=18)
    lo = min(y_true.min(), y_pred.min())
    hi = max(y_true.max(), y_pred.max())
    ax.plot([lo, hi], [lo, hi], '--', label='Perfect prediction')
    ax.set(xlabel='Actual sale price ($)', ylabel='Predicted sale price ($)',
           title='Hold-out test: actual vs. predicted')
    ax.legend()
    save(fig, 'actual_vs_predicted.png')

    residuals = y_true - y_pred
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(y_pred, residuals, alpha=0.55, s=18)
    ax.axhline(0, linestyle='--')
    ax.set(xlabel='Predicted sale price ($)', ylabel='Actual minus predicted ($)',
           title='Hold-out test: residuals')
    save(fig, 'residuals.png')

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.hist(residuals, bins=min(30, max(5, int(np.sqrt(len(residuals))))), edgecolor='white')
    ax.axvline(0, linestyle='--')
    ax.set(xlabel='Residual ($)', ylabel='Count', title='Hold-out test: residual distribution')
    save(fig, 'residual_distribution.png')

    fig, ax = plt.subplots(figsize=(8, 5))
    models = sorted({r['model'] for r in candidates})
    for model in models:
        rows = [r for r in candidates if r['model'] == model]
        degrees = sorted({r['degree'] for r in rows})
        # For each degree, chart the best CV RMSE among the model's alpha choices.
        values = [min(r['mean_rmse'] for r in rows if r['degree'] == d) for d in degrees]
        ax.plot(degrees, values, marker='o', label=model)
    ax.set(xlabel='Polynomial degree', ylabel='5-fold CV RMSE ($)',
           title='Cross-validation: model complexity')
    ax.set_xticks(sorted({r['degree'] for r in candidates}))
    ax.legend()
    save(fig, 'cv_rmse_by_degree.png')
    return paths
