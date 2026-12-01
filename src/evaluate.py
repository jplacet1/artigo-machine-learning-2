"""Métricas (AUPRC, MCC, F1, F2, precisão, recall, ROC-AUC), limiar ótimo,
bootstrap pareado com IC 95% e teste de McNemar."""
import numpy as np
from sklearn.metrics import (average_precision_score, f1_score, fbeta_score, matthews_corrcoef,
                             precision_score, recall_score, roc_auc_score)
from statsmodels.stats.contingency_tables import mcnemar


def limiar_otimo(y, p) -> float:
    """Limiar que maximiza o MCC (calculado na validação). Varre todos os valores distintos de p."""
    ordem = np.argsort(-p, kind="stable")
    ps, ys = p[ordem], y[ordem].astype(np.float64)
    tp = np.cumsum(ys)
    fp = np.cumsum(1 - ys)
    P, N = ys.sum(), len(ys) - ys.sum()
    fn, tn = P - tp, N - fp
    with np.errstate(invalid="ignore", divide="ignore"):
        mcc = (tp * tn - fp * fn) / np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    ultimo = np.r_[ps[1:] != ps[:-1], True]  # só cortes entre valores distintos
    mcc = np.where(ultimo & np.isfinite(mcc), mcc, -np.inf)
    return float(ps[np.argmax(mcc)])


def mcc_rapido(y, pred) -> float:
    tp = np.sum(pred & (y == 1)); fp = np.sum(pred & (y == 0))
    fn = np.sum(~pred & (y == 1)); tn = np.sum(~pred & (y == 0))
    den = np.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    return float((tp * tn - fp * fn) / den) if den else 0.0


def metricas(y, p, limiar) -> dict:
    pred = p >= limiar
    return {
        "AUPRC": average_precision_score(y, p),
        "MCC": matthews_corrcoef(y, pred),
        "F1": f1_score(y, pred, zero_division=0),
        "F2": fbeta_score(y, pred, beta=2, zero_division=0),
        "Precisao": precision_score(y, pred, zero_division=0),
        "Recall": recall_score(y, pred, zero_division=0),
        "ROC_AUC": roc_auc_score(y, p),
    }


def bootstrap_pareado(y, PA, PB, limA, limB, n=1000, seed=0) -> dict:
    """Diferença (A - B) de AUPRC e MCC com IC 95%.

    PA, PB: listas de probabilidades no teste, uma por semente. Cada reamostragem usa
    os mesmos índices para os dois modelos e a diferença é a média entre sementes.
    """
    rng = np.random.default_rng(seed)
    PA, PB = np.asarray(PA), np.asarray(PB)
    predA, predB = PA >= np.asarray(limA)[:, None], PB >= np.asarray(limB)[:, None]
    difs = {"AUPRC": [], "MCC": []}
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        yi = y[i]
        if yi.sum() == 0:
            continue
        difs["AUPRC"].append(np.mean([average_precision_score(yi, a[i]) - average_precision_score(yi, b[i])
                                      for a, b in zip(PA, PB)]))
        difs["MCC"].append(np.mean([mcc_rapido(yi, a[i]) - mcc_rapido(yi, b[i]) for a, b in zip(predA, predB)]))
    out = {}
    for m, d in difs.items():
        d = np.array(d)
        out[m] = {"dif_media": float(d.mean()), "ic95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]}
    return out


def teste_mcnemar(y, predA, predB) -> dict:
    a_ok, b_ok = predA == y, predB == y
    tabela = [[np.sum(a_ok & b_ok), np.sum(a_ok & ~b_ok)], [np.sum(~a_ok & b_ok), np.sum(~a_ok & ~b_ok)]]
    discordantes = tabela[0][1] + tabela[1][0]
    r = mcnemar(tabela, exact=discordantes < 25)
    return {"A_certo_B_errado": int(tabela[0][1]), "A_errado_B_certo": int(tabela[1][0]),
            "estatistica": float(r.statistic), "p_valor": float(r.pvalue)}
