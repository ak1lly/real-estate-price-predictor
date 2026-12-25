"""Leakage-safe preprocessing + polynomial expansion + regression.

The two scalers are fit on training data only:
  raw standardization -> polynomial expansion -> expanded-feature standardization.
"""
import numpy as np
from real_estate_ml.polynomial_features import PolynomialFeatures
from real_estate_ml.cross_validation import build_model


class PolynomialRegressionPipeline:
    def __init__(self, model='Ridge', degree=2, alpha=1.0):
        self.model_name = model
        self.degree = degree
        self.alpha = alpha

    def fit(self, X, y, feature_names=None):
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[0] == 0 or not np.isfinite(X).all():
            raise ValueError('X must be a finite nonempty 2D array')
        self.raw_mean_ = X.mean(axis=0)
        self.raw_std_ = X.std(axis=0)
        self.raw_std_[self.raw_std_ == 0] = 1.0
        Z = (X - self.raw_mean_) / self.raw_std_
        self.polynomial_ = PolynomialFeatures(degree=self.degree)
        Phi = self.polynomial_.fit_transform(Z, feature_names=feature_names)
        self.exp_mean_ = Phi.mean(axis=0)
        self.exp_std_ = Phi.std(axis=0)
        self.exp_std_[self.exp_std_ == 0] = 1.0
        Phi = (Phi - self.exp_mean_) / self.exp_std_
        self.model_ = build_model(self.model_name, self.alpha)
        self.model_.fit(Phi, y)
        return self

    def transform(self, X):
        if not hasattr(self, 'model_'):
            raise ValueError('Call fit before transform')
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.raw_mean_.size or not np.isfinite(X).all():
            raise ValueError('X has incorrect shape or non-finite values')
        Z = (X - self.raw_mean_) / self.raw_std_
        Phi = self.polynomial_.transform(Z)
        return (Phi - self.exp_mean_) / self.exp_std_

    def predict(self, X):
        return self.model_.predict(self.transform(X))

    def get_feature_names_out(self):
        return self.polynomial_.get_feature_names_out()
