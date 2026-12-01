"""Reimplementação dos baselines no protocolo temporal e do cenário com vazamento.

São reimplementações aproximadas a partir da descrição dos artigos; as diferenças
estão documentadas em docs/decisoes.md.

- Khalid et al. (2024): soft voting de SVM, KNN, RF, Bagging e AdaBoost com SMOTE.
- Shanaa e Abdallah (2025): fusão tardia ponderada de XGBoost, RF, autoencoder e
  Isolation Forest (XRAI), com BorderlineSMOTE só no treino supervisionado.
- Zuberi et al. (2026): SMOTE só no treino + soft voting de RF, XGBoost e LightGBM.
"""
import itertools

import numpy as np
from imblearn.over_sampling import SMOTE, BorderlineSMOTE
from imblearn.pipeline import Pipeline
from imblearn.under_sampling import RandomUnderSampler
from lightgbm import LGBMClassifier
from sklearn.ensemble import AdaBoostClassifier, BaggingClassifier, RandomForestClassifier, VotingClassifier
from sklearn.metrics import average_precision_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

# shortcut: SVM e KNN não escalam para 200 mil linhas em CPU; as legítimas são subamostradas
# para 20x o nº de fraudes antes do SMOTE. Sem prazo, aumentar ou remover esse corte.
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
        ("under", RandomUnderSampler(sampling_strategy=RAZAO_UNDERSAMPLING, random_state=seed)),
        ("smote", SMOTE(random_state=seed)),
        ("scaler", StandardScaler()),
        ("vot", votacao_khalid(seed)),
    ])


def zuberi(seed):
    vot = VotingClassifier([
        ("rf", RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=seed)),
        ("xgb", XGBClassifier(n_estimators=300, tree_method="hist", n_jobs=-1, random_state=seed, verbosity=0)),
        ("lgbm", LGBMClassifier(n_estimators=300, n_jobs=-1, random_state=seed, verbose=-1)),
    ], voting="soft")
    return Pipeline([("smote", SMOTE(random_state=seed)), ("vot", vot)])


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
