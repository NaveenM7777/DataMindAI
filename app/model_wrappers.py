"""
Model wrappers.

LabelEncodedClassifier
----------------------
XGBoost's classifier only accepts numeric class labels (0, 1, 2 ...).
DataMind AI keeps class labels as text ("Male", "Female"), so XGBoost used to
fail and was silently skipped. This wrapper converts labels to numbers
for XGBoost and converts the predictions back, so the rest of the app never
notices.
"""

from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.preprocessing import LabelEncoder


class LabelEncodedClassifier(ClassifierMixin, BaseEstimator):

    def __init__(self, estimator=None):

        self.estimator = estimator

    def fit(self, X, y, **fit_params):

        self.encoder_ = LabelEncoder().fit(y)

        self.estimator_ = clone(self.estimator)

        self.estimator_.fit(X, self.encoder_.transform(y), **fit_params)

        self.classes_ = self.encoder_.classes_

        return self

    def predict(self, X):

        encoded = self.estimator_.predict(X)

        return self.encoder_.inverse_transform(encoded.astype(int))

    def predict_proba(self, X):

        return self.estimator_.predict_proba(X)

    @property
    def feature_importances_(self):

        return self.estimator_.feature_importances_
