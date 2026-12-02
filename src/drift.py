"""Quantificação do drift entre as divisões, como em Zuberi et al. (2026, Eqs. 16–18).

Nos 15 atributos escolhidos pela seleção SHAP (ajustada no treino), com o treino como referência:
- PSI com 10 bins nos decis do treino, bins vazios trocados por 1e-4;
- KS de duas amostras com correção de Bonferroni (alfa = 0,05/15);
- divergência de Jensen–Shannon (nats) nos mesmos bins;
- teste z de duas proporções para a prevalência de fraude.
"""
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from statsmodels.stats.proportion import proportions_ztest

EPS = 1e-4


def _proporcoes(ref, x, bordas):
    p = np.histogram(ref, bordas)[0] / len(ref)
    q = np.histogram(np.clip(x, bordas[0], bordas[-1]), bordas)[0] / len(x)
    return np.where(p == 0, EPS, p), np.where(q == 0, EPS, q)


def psi_js(ref, x, bins=10):
    bordas = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    p, q = _proporcoes(ref, x, bordas)
    psi = float(np.sum((q - p) * np.log(q / p)))
    p, q = p / p.sum(), q / q.sum()
    m = (p + q) / 2
    js = float(0.5 * np.sum(p * np.log(p / m)) + 0.5 * np.sum(q * np.log(q / m)))
    return psi, js


def faixa_psi(v):
    return "sem mudança" if v < 0.10 else "moderada" if v < 0.25 else "grande"


def tabela_drift(Xtr, outros: dict, nomes: list) -> pd.DataFrame:
    """outros: {nome_split: X}. Uma linha por atributo e split comparado."""
    linhas = []
    for split, X in outros.items():
        for j, nome in enumerate(nomes):
            psi, js = psi_js(Xtr[:, j], X[:, j])
            ks = ks_2samp(Xtr[:, j], X[:, j])
            linhas.append({"Atributo": nome, "Comparação": f"treino→{split}", "PSI": psi, "Faixa PSI": faixa_psi(psi),
                           "KS": ks.statistic, "KS p": ks.pvalue, "Rejeita H0 (Bonferroni)": ks.pvalue < 0.05 / len(nomes),
                           "JS (nats)": js})
    return pd.DataFrame(linhas)


def prevalencia(ys: dict) -> pd.DataFrame:
    """ys: {split: y}. Teste z de duas proporções do treino contra cada outro split."""
    ytr = ys["treino"]
    linhas = [{"Split": "treino", "Fraudes": int(ytr.sum()), "N": len(ytr), "Prevalência": ytr.mean(), "p (vs. treino)": None}]
    for k, y in ys.items():
        if k != "treino":
            p = proportions_ztest([ytr.sum(), y.sum()], [len(ytr), len(y)])[1]
            linhas.append({"Split": k, "Fraudes": int(y.sum()), "N": len(y), "Prevalência": y.mean(), "p (vs. treino)": p})
    return pd.DataFrame(linhas)
