"""Polynomial feature expansion using NumPy, without ML libraries.

For x=[x1,x2] and degree=2: [x1, x2, x1^2, x1*x2, x2^2].
The intercept is omitted because regression.py fits it automatically.
"""
from itertools import combinations_with_replacement
import numpy as np


class PolynomialFeatures:
    def __init__(self, degree=2, include_bias=False):
        if isinstance(degree, bool) or not isinstance(degree, (int, np.integer)) or degree < 1:
            raise ValueError("degree must be a positive integer")
        self.degree = int(degree)
        self.include_bias = bool(include_bias)

    def fit(self, X, feature_names=None):
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0 or not np.isfinite(X).all():
            raise ValueError("X must be a nonempty finite 2D array")
        d = X.shape[1]
        if feature_names is not None and len(feature_names) != d:
            raise ValueError("feature_names must match the number of columns")
        self.n_features_in_ = d
        self.powers_ = []
        if self.include_bias:
            self.powers_.append((0,) * d)
        for order in range(1, self.degree + 1):
            for indices in combinations_with_replacement(range(d), order):
                powers = [0] * d
                for i in indices:
                    powers[i] += 1
                self.powers_.append(tuple(powers))
        self.feature_names_in_ = (list(feature_names) if feature_names is not None
                                  else [f"x{i}" for i in range(d)])
        return self

    def transform(self, X):
        if not hasattr(self, 'powers_'):
            raise ValueError("Call fit before transform")
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.n_features_in_ or not np.isfinite(X).all():
            raise ValueError("X has incorrect shape or non-finite values")
        result = np.empty((X.shape[0], len(self.powers_)), dtype=float)
        for j, powers in enumerate(self.powers_):
            result[:, j] = np.prod(X ** np.asarray(powers)[None, :], axis=1)
        if not np.isfinite(result).all():
            raise ValueError("Nonfinite polynomial features: scale your inputs first")
        return result

    def fit_transform(self, X, feature_names=None):
        return self.fit(X, feature_names).transform(X)

    def get_feature_names_out(self):
        if not hasattr(self, 'powers_'):
            raise ValueError("Call fit before get_feature_names_out")
        names = []
        for powers in self.powers_:
            parts = [f"{name}^{power}" if power > 1 else name
                     for name, power in zip(self.feature_names_in_, powers) if power]
            names.append(' * '.join(parts) if parts else '1')
        return names
