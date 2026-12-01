"""Correlation-based feature selection, done the way the paper describes it.

The paper says it keeps "the positive values for further investigation":
features whose Pearson correlation with the target is positive. This
transformer implements exactly that rule, and it is fit on the TRAINING
data only, so the test set never influences which features are kept.

Two things the original code got wrong that this fixes:
- feature_selection.py only plotted heatmaps; it never actually selected or
  dropped anything, so the models still used all 17 features.
- The paper's correlation matrix was computed on the whole dataset, i.e.
  with the test set included (leakage). Here selection happens inside the
  pipeline, fit on train only.

Constant features have an undefined (NaN) correlation and are dropped:
donor_diagnosis_icd10 is constant (every donor is C91.0), so it carries
no information and is always dropped by this rule.
"""

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class PositiveCorrelationSelector(BaseEstimator, TransformerMixin):
    """Keep features with Pearson r > 0 against the target (fit on train)."""

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        self.selected_ = []
        self.correlations_ = {}
        for j in range(X.shape[1]):
            col = X[:, j]
            if np.std(col) == 0:
                self.correlations_[j] = float("nan")  # constant: no signal
                continue
            r = float(np.corrcoef(col, y)[0, 1])
            self.correlations_[j] = r
            if np.isfinite(r) and r > 0:
                self.selected_.append(j)
        return self

    def transform(self, X):
        return np.asarray(X, dtype=float)[:, self.selected_]

    def selected_names(self, feature_names):
        return [feature_names[j] for j in self.selected_]
