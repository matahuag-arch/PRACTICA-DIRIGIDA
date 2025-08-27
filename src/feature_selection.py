from dataclasses import dataclass
from typing import Tuple, Optional, List
import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, chi2, RFE
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

@dataclass
class FSResult:
    X_sel: np.ndarray
    selected_mask: np.ndarray
    selected_names: list

def select_kbest(X: pd.DataFrame, y: np.ndarray, k:int=3) -> FSResult:
    selector = SelectKBest(score_func=chi2, k=min(k, X.shape[1]))
    Xn = X.copy()
    for col in Xn.columns:
        mn = Xn[col].min()
        if mn < 0:
            Xn[col] = Xn[col] - mn
    X_new = selector.fit_transform(Xn, y)
    mask = selector.get_support()
    names = X.columns[mask].tolist()
    return FSResult(X_new, mask, names)

def select_rfe(X: pd.DataFrame, y: np.ndarray, k:int=3, estimator:str="logistic") -> FSResult:
    if estimator == "logistic":
        est = LogisticRegression(max_iter=1000)
    elif estimator == "rf":
        est = RandomForestClassifier(random_state=42)
    else:
        raise ValueError("estimator debe ser 'logistic' o 'rf'")
    rfe = RFE(est, n_features_to_select=min(k, X.shape[1]))
    rfe.fit(X, y)
    mask = rfe.support_
    names = X.columns[mask].tolist()
    return FSResult(X.values[:, mask], mask, names)

def select_model_importance(X: pd.DataFrame, y: np.ndarray, k:int=3) -> FSResult:
    rf = RandomForestClassifier(random_state=42)
    rf.fit(X, y)
    importances = rf.feature_importances_
    idx = np.argsort(importances)[::-1][:min(k, X.shape[1])]
    mask = np.zeros(X.shape[1], dtype=bool)
    mask[idx] = True
    names = X.columns[mask].tolist()
    return FSResult(X.values[:, mask], mask, names)
