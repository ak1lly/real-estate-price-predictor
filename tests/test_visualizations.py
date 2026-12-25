"""Smoke test for optional diagnostic chart generation."""
import tempfile
from pathlib import Path
import numpy as np
from real_estate_ml.visualizations import save_diagnostic_plots


def main():
    true = np.array([125000, 175000, 225000, 275000, 325000, 375000], dtype=float)
    predicted = true + np.array([10000, -8000, 4000, -12000, 18000, -5000])
    candidates = [
        {'model': name, 'degree': degree, 'mean_rmse': 12000 + 2000 / degree + j * 700}
        for j, name in enumerate(('Linear', 'Ridge', 'Lasso'))
        for degree in (1, 2, 3)
    ]
    with tempfile.TemporaryDirectory() as temp:
        files = save_diagnostic_plots(true, predicted, candidates, temp)
        assert len(files) == 4
        assert all(Path(p).is_file() and Path(p).stat().st_size > 0 for p in files)
    print('Visualization tests passed')


if __name__ == '__main__':
    main()
