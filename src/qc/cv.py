"""Cross-validated out-of-fold scores for tabular feature sets."""
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def make_model(kind):
    if kind == "logreg":
        return make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=2000))
    if kind == "gbm":
        return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200,
                                              l2_regularization=1.0, random_state=0)
    raise ValueError(kind)

def oof_scores(X, y, groups, kind="gbm", n_splits=5, seed=0):
    X = np.asarray(X, float); y = np.asarray(y).astype(int)
    oof = np.zeros(len(y))
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for tr, te in cv.split(X, y, groups):
        m = make_model(kind).fit(X[tr], y[tr]); oof[te] = m.predict_proba(X[te])[:, 1]
    return oof
