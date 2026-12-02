"""Reimplementação dos baselines no protocolo temporal e do cenário com vazamento.

São reimplementações aproximadas a partir da descrição dos artigos; as diferenças
estão documentadas em docs/decisoes.md.

- Khalid et al. (2024): soft voting de SVM, KNN, RF, Bagging e AdaBoost com SMOTE.
- Shanaa e Abdallah (2025): fusão tardia ponderada de XGBoost, RF, autoencoder e
  Isolation Forest (XRAI), com BorderlineSMOTE só no treino supervisionado.
- Zuberi et al. (2026): 33 atributos, StandardScaler, seleção dos 15 melhores por SHAP, SMOTE 1:1 e
  soft voting de regressão logística, duas MLPs, XGBoost e LightGBM (E1 do artigo).
"""
import itertools

import numpy as np
from imblearn.over_sampling import SMOTE, BorderlineSMOTE
from imblearn.pipeline import Pipeline
from imblearn.under_sampling import RandomUnderSampler
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import AdaBoostClassifier, BaggingClassifier, RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import DMatrix, XGBClassifier

# Só no cenário com vazamento: legítimas subamostradas para 20x o nº de fraudes antes do SMOTE
# (variante com undersampling que o próprio Khalid testa). No protocolo temporal o treino é inteiro.
RAZAO_UNDERSAMPLING = 0.05


def votacao_khalid(seed):
    return VotingClassifier([
        ("svm", SVC(probability=True, random_state=seed)),
        ("knn", KNeighborsClassifier(n_neighbors=5)),
        ("rf", RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=seed)),
        ("bag", BaggingClassifier(n_estimators=10, n_jobs=-1, random_state=seed)),
        ("ada", AdaBoostClassifier(n_estimators=100, random_state=seed)),
    ], voting="soft")


def khalid(seed):
    return Pipeline([
        ("smote", SMOTE(random_state=seed)),
        ("scaler", StandardScaler()),
        ("vot", votacao_khalid(seed)),
    ])


COLS_ZUBERI = [f"V{i}" for i in range(1, 29)] + ["Time", "Amount", "Hour_sin", "Hour_cos", "Amount_log"]


def matriz_zuberi(df, idx: dict) -> dict:
    """33 atributos de Zuberi et al. (2026, Eqs. 4–5): os 30 brutos + seno/cosseno da hora inteira e log(1+Amount)."""
    h = (df["Time"] % 86400) // 3600
    X = df[[f"V{i}" for i in range(1, 29)] + ["Time", "Amount"]].assign(
        Hour_sin=np.sin(2 * np.pi * h / 24), Hour_cos=np.cos(2 * np.pi * h / 24), Amount_log=np.log1p(df["Amount"]))
    return {k: (X.loc[i, COLS_ZUBERI].to_numpy(np.float32), df.loc[i, "Class"].to_numpy()) for k, i in idx.items()}


class SelecaoSHAP(BaseEstimator, TransformerMixin):
    """Top-k atributos pela média de |SHAP| no treino (Zuberi, Eq. 7). O surrogate de gradient boosting
    é um XGBoost; o artigo não dá os hiperparâmetros dele, então usamos os do XGBoost do próprio artigo
    (Tabela 2). pred_contribs=True devolve os valores SHAP exatos (TreeSHAP)."""

    def __init__(self, k=15, seed=42):
        self.k = k
        self.seed = seed

    def fit(self, X, y):
        peso = (y == 0).sum() / max((y == 1).sum(), 1)
        m = XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1, scale_pos_weight=peso,
                          tree_method="hist", n_jobs=-1, random_state=self.seed, verbosity=0).fit(X, y)
        shap = m.get_booster().predict(DMatrix(X), pred_contribs=True)[:, :-1]  # última coluna = viés
        self.importancia_ = np.abs(shap).mean(0)
        self.idx_ = np.argsort(-self.importancia_)[: self.k]
        return self

    def transform(self, X):
        return X[:, self.idx_]


def zuberi(seed):
    """E1 Soft Voting de Zuberi et al. (2026), o melhor MCC do artigo, com os hiperparâmetros da Tabela 2.
    Ordem do artigo: StandardScaler -> seleção SHAP -> SMOTE 1:1, tudo ajustado só no treino."""
    vot = VotingClassifier([
        ("lr", LogisticRegression(C=0.001, max_iter=1000)),
        ("mlp64", MLPClassifier((64, 32), alpha=0.01, learning_rate_init=0.005, early_stopping=True, random_state=seed)),
        ("mlp128", MLPClassifier((128, 64, 32), alpha=1e-4, learning_rate_init=0.001, early_stopping=True,
                                 random_state=seed)),
        ("xgb", XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1, tree_method="hist", n_jobs=-1,
                              random_state=seed, verbosity=0)),
        ("lgbm", LGBMClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, is_unbalance=True, n_jobs=-1,
                                random_state=seed, verbose=-1)),
    ], voting="soft")
    return Pipeline([("scaler", StandardScaler()), ("shap", SelecaoSHAP(15, seed)),
                     ("smote", SMOTE(random_state=seed)), ("vot", vot)])


def _ecdf(referencia, x):
    """Posição de x na distribuição de referência, em [0, 1]."""
    r = np.sort(referencia)
    return np.searchsorted(r, x, side="right") / len(r)


def shanaa(base: dict, aug: dict, seed: int):
    """Retorna (p_val, p_teste). Os scores de anomalia vêm das 2 últimas colunas de `aug`."""
    Xtr, ytr = base["treino"]
    Xs, ys = BorderlineSMOTE(random_state=seed).fit_resample(Xtr, ytr)
    xgb = XGBClassifier(n_estimators=300, tree_method="hist", n_jobs=-1, random_state=seed, verbosity=0).fit(Xs, ys)
    rf = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=seed).fit(Xs, ys)
    ref = aug["treino"][0][ytr == 0][:, -2:]  # scores das legítimas do treino

    def componentes(split):
        X = base[split][0]
        S = aug[split][0][:, -2:]
        return np.column_stack([xgb.predict_proba(X)[:, 1], rf.predict_proba(X)[:, 1],
                                _ecdf(ref[:, 0], S[:, 0]), _ecdf(ref[:, 1], S[:, 1])])

    Cv, Ct = componentes("validacao"), componentes("teste")
    yv = base["validacao"][1]
    # pesos calibrados na validação (grade de passo 0,1 no simplex)
    grade = [np.array(w) / 10 for w in itertools.product(range(11), repeat=4) if sum(w) == 10]
    w = max(grade, key=lambda w: average_precision_score(yv, Cv @ w))
    return Cv @ w, Ct @ w, w
