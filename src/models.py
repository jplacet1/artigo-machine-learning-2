"""Ensemble: XGBoost, LightGBM e Random Forest combinados por stacking (meta-modelo: regressão logística).

O stacking é temporal: as predições fora da amostra que treinam o meta-modelo vêm
de um TimeSeriesSplit (cada base só vê o passado do bloco que prevê). O
StackingClassifier do scikit-learn não aceita TimeSeriesSplit, por isso a
implementação própria.
"""
import numpy as np
from imblearn.over_sampling import SMOTE
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import TimeSeriesSplit
from xgboost import XGBClassifier

MODELOS = ("xgb", "lgbm", "rf")


def criar_modelo(nome: str, params: dict, seed: int):
    """`peso` (peso da classe fraude) vira scale_pos_weight ou class_weight conforme o modelo."""
    p = dict(params)
    peso = p.pop("peso", 1.0)
    if nome == "xgb":
        return XGBClassifier(**p, scale_pos_weight=peso, tree_method="hist", n_jobs=-1,
                             random_state=seed, verbosity=0)
    if nome == "lgbm":
        return LGBMClassifier(**p, scale_pos_weight=peso, n_jobs=-1, random_state=seed, verbose=-1)
    if nome == "rf":
        return RandomForestClassifier(**p, class_weight={0: 1, 1: peso}, n_jobs=-1, random_state=seed)
    raise ValueError(nome)


def _logit(P):
    P = np.clip(P, 1e-6, 1 - 1e-6)
    return np.log(P / (1 - P))


class StackingTemporal:
    def __init__(self, bases: dict, n_splits=5, smote=False, seed=42):
        self.bases = bases
        self.n_splits = n_splits
        self.smote = smote
        self.seed = seed

    def _ajustar(self, est, X, y):
        if self.smote:  # SMOTE só dentro do bloco de treino
            X, y = SMOTE(sampling_strategy=0.1, random_state=self.seed).fit_resample(X, y)
        return clone(est).fit(X, y)

    def fit(self, X, y):
        oof = np.full((len(X), len(self.bases)), np.nan)
        for tr, va in TimeSeriesSplit(self.n_splits).split(X):
            for j, est in enumerate(self.bases.values()):
                oof[va, j] = self._ajustar(est, X[tr], y[tr]).predict_proba(X[va])[:, 1]
        m = ~np.isnan(oof).any(1)  # o primeiro bloco não tem predição fora da amostra
        self.meta_ = LogisticRegression(max_iter=1000).fit(_logit(oof[m]), y[m])
        self.bases_ = [self._ajustar(est, X, y) for est in self.bases.values()]
        return self

    def predict_proba(self, X):
        P = np.column_stack([b.predict_proba(X)[:, 1] for b in self.bases_])
        return self.meta_.predict_proba(_logit(P))


def criar_stacking(params: dict, seed: int, smote=False) -> StackingTemporal:
    """params: {nome_modelo: hiperparâmetros}. Com SMOTE o peso de classe volta para 1."""
    bases = {}
    for nome in MODELOS:
        p = dict(params[nome])
        if smote:
            p["peso"] = 1.0
        bases[nome] = criar_modelo(nome, p, seed)
    return StackingTemporal(bases, smote=smote, seed=seed)
