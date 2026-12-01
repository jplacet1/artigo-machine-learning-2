import numpy as np
from sklearn.metrics import matthews_corrcoef

from src.evaluate import bootstrap_pareado, limiar_otimo, mcc_rapido
from src.evaluate import teste_mcnemar as mcnemar_


def test_limiar_otimo_bate_com_busca_exaustiva():
    rng = np.random.default_rng(0)
    y = (rng.random(500) < 0.05).astype(int)
    p = np.clip(y * 0.3 + rng.random(500) * 0.7, 0, 1)
    lim = limiar_otimo(y, p)
    melhor = max(matthews_corrcoef(y, p >= t) for t in np.unique(p))
    assert np.isclose(matthews_corrcoef(y, p >= lim), melhor)


def test_mcc_rapido_igual_sklearn():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 300)
    pred = rng.random(300) < 0.4
    assert np.isclose(mcc_rapido(y, pred), matthews_corrcoef(y, pred))


def test_bootstrap_modelo_igual_da_diferenca_zero_e_mcnemar_p1():
    rng = np.random.default_rng(2)
    y = (rng.random(400) < 0.1).astype(int)
    p = rng.random(400)
    r = bootstrap_pareado(y, [p], [p], [0.5], [0.5], n=50)
    assert r["AUPRC"]["ic95"] == [0.0, 0.0] and r["MCC"]["ic95"] == [0.0, 0.0]
    assert mcnemar_(y, p >= 0.5, p >= 0.5)["p_valor"] == 1.0
