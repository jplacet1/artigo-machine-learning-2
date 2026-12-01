"""Pré-processamento ajustado só no treino: RobustScaler em Amount e hora do dia derivada de Time.

Time é descartado como atributo bruto: no protocolo temporal o teste sempre tem
Time maior que o treino, então o modelo só extrapolaria.
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler

COLS_V = [f"V{i}" for i in range(1, 29)]
NOMES = COLS_V + ["Amount", "hora"]
SPLITS = ("treino", "validacao", "teste")


def carregar(csv="data/creditcard.csv", splits="data/splits.npz"):
    df = pd.read_csv(csv)
    s = np.load(splits)
    return df, {k: s[k] for k in SPLITS}


class Preprocessador:
    def fit(self, df: pd.DataFrame):
        self.scaler_ = RobustScaler().fit(df[["Amount"]])
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        X = df[COLS_V].copy()
        X["Amount"] = self.scaler_.transform(df[["Amount"]]).ravel()
        X["hora"] = (df["Time"] % 86400) / 3600
        return X.to_numpy(np.float32)


def preparar(df: pd.DataFrame, idx: dict) -> dict:
    """Retorna {split: (X, y)} com o pré-processamento ajustado só no treino."""
    pre = Preprocessador().fit(df.loc[idx["treino"]])
    return {k: (pre.transform(df.loc[idx[k]]), df.loc[idx[k], "Class"].to_numpy()) for k in SPLITS}
