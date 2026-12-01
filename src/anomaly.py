"""Isolation Forest e autoencoder treinados só com transações legítimas do treino.

Os scores de anomalia viram duas colunas novas na matriz do ensemble
(feature augmentation):
- if_score: -score_samples do Isolation Forest (maior = mais anômalo)
- ae_score: erro de reconstrução (MSE) do autoencoder

Scores do próprio treino são calculados fora da amostra (cross-fitting em blocos
contíguos). Sem isso, as legítimas do treino teriam erro artificialmente baixo
(o detector já as viu) e o ensemble aprenderia uma relação que não vale no teste.
"""
import numpy as np
import torch
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from torch import nn

NOMES_SCORES = ["if_score", "ae_score"]
torch.set_num_threads(2)  # rede pequena: mais threads só disputam CPU com os modelos de árvore


class Autoencoder(nn.Module):
    """Rede densa simétrica d -> 16 -> 8 -> 16 -> d."""

    def __init__(self, d: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, 16), nn.ReLU(), nn.Linear(16, 8), nn.ReLU(),
            nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, d),
        )

    def forward(self, x):
        return self.net(x)


def treinar_autoencoder(Z: np.ndarray, seed: int, epocas=20, lote=1024, lr=1e-3) -> Autoencoder:
    torch.manual_seed(seed)
    ae = Autoencoder(Z.shape[1])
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


class DetectorAnomalia:
    def __init__(self, seed=42, epocas=20):
        self.seed = seed
        self.epocas = epocas

    def fit(self, X_legit: np.ndarray):
        self.scaler_ = StandardScaler().fit(X_legit)
        Z = self.scaler_.transform(X_legit)
        self.iforest_ = IsolationForest(n_estimators=200, random_state=self.seed, n_jobs=-1).fit(Z)
        self.ae_ = treinar_autoencoder(Z, self.seed, self.epocas)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        Z = self.scaler_.transform(X).astype(np.float32)
        s_if = -self.iforest_.score_samples(Z)
        with torch.no_grad():
            z = torch.from_numpy(Z)
            s_ae = ((self.ae_(z) - z) ** 2).mean(1).numpy()
        return np.column_stack([s_if, s_ae]).astype(np.float32)


def scores_treino_cross_fit(X, y, seed, n_folds=5) -> np.ndarray:
    """Cada bloco contíguo do treino é pontuado por um detector ajustado nas legítimas dos outros blocos."""
    out = np.empty((len(X), 2), np.float32)
    for tr, te in KFold(n_folds).split(X):
        det = DetectorAnomalia(seed).fit(X[tr][y[tr] == 0])
        out[te] = det.transform(X[te])
    return out


def aumentar(dados: dict, seed: int) -> dict:
    """{split: (X, y)} -> mesmo formato com as 2 colunas de score no fim."""
    Xtr, ytr = dados["treino"]
    det = DetectorAnomalia(seed).fit(Xtr[ytr == 0])
    out = {"treino": (np.hstack([Xtr, scores_treino_cross_fit(Xtr, ytr, seed)]), ytr)}
    for k in ("validacao", "teste"):
        X, y = dados[k]
        out[k] = (np.hstack([X, det.transform(X)]), y)
    return out
