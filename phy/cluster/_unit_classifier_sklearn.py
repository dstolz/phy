"""scikit-learn estimator of the unit classifier.

This module imports scikit-learn, an optional dependency: import it lazily, through
`phy.cluster._unit_classifier`.

"""

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import has_fit_parameter


class WaveformFeatureClassifier(ClassifierMixin, BaseEstimator):
    """Classify rows made of a feature vector followed by a canonical waveform.

    Parameters
    ----------
    backend : str
        `hgb`: gradient-boosted trees on the features and the principal components of the
        waveform; missing features are handled natively. `logreg`: logistic regression on
        the same inputs, imputed and standardized. `mlp`: multilayer perceptron on the
        imputed and standardized features and the waveform samples.
    n_features : int
        Number of leading columns that hold the feature vector.
    feature_mask : tuple of bool, optional
        Which of these features to use.
    n_components : int
        Number of principal components of the waveform (`hgb` and `logreg`), 0 to leave the
        waveform out.
    params : dict, optional
        Parameters of the scikit-learn model. For `mlp`, `hidden_units` is the size of the first
        hidden layer; the second one is half as large.

    """

    def __init__(
        self,
        backend='hgb',
        n_features=0,
        feature_mask=None,
        n_components=8,
        random_state=0,
        params=None,
    ):
        self.backend = backend
        self.n_features = n_features
        self.feature_mask = feature_mask
        self.n_components = n_components
        self.random_state = random_state
        self.params = params

    def _split(self, Z):
        Z = np.asarray(Z, dtype=np.float64)
        X = Z[:, : self.n_features]
        if self.feature_mask is not None:
            X = X[:, np.asarray(self.feature_mask, dtype=bool)]
        X = np.where(np.isfinite(X), X, np.nan)
        return X, Z[:, self.n_features :]

    def _inputs(self, Z, fit=False):
        X, W = self._split(Z)
        # A feature that no training row has, such as the raw-derived features of datasets
        # without raw data, carries no information and is left out.
        if fit:
            self.available_ = np.any(np.isfinite(X), axis=0)
        X = X[:, self.available_]
        if self.backend != 'hgb':
            if fit:
                self.imputer_ = SimpleImputer(strategy='median')
                self.scaler_ = StandardScaler()
                X = self.scaler_.fit_transform(self.imputer_.fit_transform(X))
            else:
                X = self.scaler_.transform(self.imputer_.transform(X))
        if self.backend != 'mlp' and not self.n_components:
            W = W[:, :0]
        elif self.backend != 'mlp' and W.shape[1]:
            if fit:
                n_components = min(self.n_components, W.shape[1], max(len(W) - 1, 1))
                self.pca_ = PCA(n_components=n_components, random_state=self.random_state)
                self.pca_.fit(W)
            W = self.pca_.transform(W)
        return np.hstack([X, W])

    def fit(self, Z, y, sample_weight=None):
        params = dict(self.params or {})
        if self.backend == 'hgb':
            estimator = HistGradientBoostingClassifier(random_state=self.random_state, **params)
        elif self.backend == 'logreg':
            estimator = LogisticRegression(max_iter=1000, **params)
        elif self.backend == 'mlp':
            n_hidden = params.pop('hidden_units', 64)
            estimator = MLPClassifier(
                hidden_layer_sizes=(n_hidden, n_hidden // 2),
                max_iter=500,
                random_state=self.random_state,
                **params,
            )
        else:
            raise ValueError(f'Unknown backend `{self.backend}`.')
        inputs = self._inputs(Z, fit=True)
        if sample_weight is not None and has_fit_parameter(estimator, 'sample_weight'):
            estimator.fit(inputs, y, sample_weight=sample_weight)
        else:
            estimator.fit(inputs, y)
        self.estimator_ = estimator
        self.classes_ = estimator.classes_
        return self

    def predict_proba(self, Z):
        return self.estimator_.predict_proba(self._inputs(Z))

    def predict(self, Z):
        return self.classes_[np.argmax(self.predict_proba(Z), axis=1)]
