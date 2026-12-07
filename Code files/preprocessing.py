from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.base import BaseEstimator, TransformerMixin
from .feature_engineering import engineer_features

class DerivedFeatureTransformer(BaseEstimator, TransformerMixin):
    def __init__(self, combination='raw_plus_derived'):
        self.combination = combination
    def fit(self, X, y=None):
        return self
    def transform(self, X):
        return engineer_features(X, self.combination)


def make_estimator(name, random_state=21, params=None):
    params = params or {}
    if name == 'logistic_regression': model = LogisticRegression(max_iter=1000, random_state=random_state, **params)
    elif name == 'random_forest': model = RandomForestClassifier(n_estimators=180, random_state=random_state, n_jobs=-1, class_weight='balanced', **params)
    elif name == 'hist_gradient_boosting': model = HistGradientBoostingClassifier(max_iter=160, random_state=random_state, **params)
    else: raise ValueError(name)
    return model

def build_pipeline(model_name, combination='raw_plus_derived', random_state=21, params=None):
    cols = list(engineer_features.__globals__['FEATURE_COLUMNS'])
    if combination == 'raw': selected = cols
    elif combination == 'selected': selected = cols + ['session_capacity_ratio','traffic_capacity_ratio','network_pressure']
    else: selected = cols + ['session_capacity_ratio','traffic_capacity_ratio','network_pressure','packet_loss_pressure']
    prep = ColumnTransformer([('numeric', Pipeline([('imputer', SimpleImputer(strategy='median')), ('scaler', StandardScaler())]), selected)], remainder='drop')
    return Pipeline([('feature_engineering', DerivedFeatureTransformer(combination)), ('preprocessing', prep), ('model', make_estimator(model_name, random_state, params))])
