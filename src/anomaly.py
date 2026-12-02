"""Isolation Forest e autoencoder treinados só com transações legítimas do treino.

Os scores de anomalia viram duas colunas novas na matriz do ensemble
(feature augmentation):
- if_score: -score_samples do Isolation Forest (maior = mais anômalo)
- ae_score: erro de reconstrução (MSE) do autoencoder

Scores do próprio treino são calculados fora da amostra (cross-fitting em blocos
contíguos). Sem isso, as legítimas do treino teriam erro artificialmente baixo
(o detector já as viu) e o ensemble aprenderia uma relação que não vale no teste.

Os hiperparâmetros dos detectores vêm de src/tune.py (tunar_detector); PADRAO são
os valores da rodada 1, usados quando nenhum é passado.
"""
import numpy as np
import torch
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from torch import nn

NOMES_SCORES = ["if_score", "ae_score"]
PADRAO = dict(if_n_estimators=200, if_max_samples=256, if_max_features=1.0,
              ae_h1=16, ae_h2=8, ae_epocas=20, ae_lr=1e-3)
torch.set_num_threads(2)  # rede pequena: mais threads só disputam CPU com os modelos de árvore


class Autoencoder(nn.Module):
    """Rede densa simétrica d -> h1 -> h2 -> h1 -> d."""

    def __init__(self, d: int, h1=16, h2=8):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, h1), nn.ReLU(), nn.Linear(h1, h2), nn.ReLU(),
            nn.Linear(h2, h1), nn.ReLU(), nn.Linear(h1, d),
        )

    def forward(self, x):
        return self.net(x)


def treinar_autoencoder(Z: np.ndarray, seed: int, epocas=20, lote=1024, lr=1e-3, h1=16, h2=8) -> Autoencoder:
    torch.manual_seed(seed)
    ae = Autoencoder(Z.shape[1], h1, h2)
    opt = torch.optim.Adam(ae.parameters(), lr=lr)
    dados = torch.from_numpy(Z.astype(np.float32))
    g = torch.Generator().manual_seed(seed)
    for _ in range(epocas):
        for i in torch.randperm(len(dados), generator=g).split(lote):
            x = dados[i]
            loss = ((ae(x) - x) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return ae.eval()


def ajustar_if(Z, p, seed):
    return IsolationForest(n_estimators=p["if_n_estimators"], max_samples=min(p["if_max_samples"], len(Z)),
                           max_features=p["if_max_features"], random_state=seed, n_jobs=-1).fit(Z)


def ajustar_ae(Z, p, seed):
    return treinar_autoencoder(Z, seed, p["ae_epocas"], lr=p["ae_lr"], h1=p["ae_h1"], h2=p["ae_h2"])


def score_if(m, Z):
    return -m.score_samples(Z)


def score_ae(ae, Z):
    with torch.no_grad():
        z = torch.from_numpy(Z.astype(np.float32))
        return ((ae(z) - z) ** 2).mean(1).numpy()


class DetectorAnomalia:
    def __init__(self, seed=42, params=None):
        self.seed = seed
        self.p = PADRAO | (params or {})

    def fit(self, X_legit: np.ndarray):
        self.scaler_ = StandardScaler().fit(X_legit)
        Z = self.scaler_.transform(X_legit)
        self.iforest_ = ajustar_if(Z, self.p, self.seed)
        self.ae_ = ajustar_ae(Z, self.p, self.seed)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        Z = self.scaler_.transform(X).astype(np.float32)
        return np.column_stack([score_if(self.iforest_, Z), score_ae(self.ae_, Z)]).astype(np.float32)


def scores_treino_cross_fit(X, y, seed, params=None, n_folds=5) -> np.ndarray:
    """Cada bloco contíguo do treino é pontuado por um detector ajustado nas legítimas dos outros blocos."""
    out = np.empty((len(X), 2), np.float32)
    for tr, te in KFold(n_folds).split(X):
        det = DetectorAnomalia(seed, params).fit(X[tr][y[tr] == 0])
        out[te] = det.transform(X[te])
    return out


def aumentar(dados: dict, seed: int, params=None) -> dict:
    """{split: (X, y)} -> mesmo formato com as 2 colunas de score no fim."""
    Xtr, ytr = dados["treino"]
    det = DetectorAnomalia(seed, params).fit(Xtr[ytr == 0])
    out = {"treino": (np.hstack([Xtr, scores_treino_cross_fit(Xtr, ytr, seed, params)]), ytr)}
    for k in ("validacao", "teste"):
        X, y = dados[k]
        out[k] = (np.hstack([X, det.transform(X)]), y)
    return out
