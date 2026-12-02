import numpy as np

from src.anomaly import aumentar
from src.tune import tunar_detector


def _dados(n=1500, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 30)).astype(np.float32)
    y = (rng.random(n) < 0.05).astype(int)
    X[y == 1] += 3  # fraudes deslocadas: um detector razoável precisa separá-las
    return X, y


def test_tunar_detector_devolve_params_e_auprc_acima_do_acaso():
    X, y = _dados()
    for tipo, chaves in (("if", {"if_n_estimators", "if_max_samples", "if_max_features"}),
                         ("ae", {"ae_h1", "ae_h2", "ae_epocas", "ae_lr"})):
        params, auprc, n = tunar_detector(tipo, X, y, n_trials=2)
        assert set(params) == chaves and n == 2
        assert auprc > 0.2  # acaso seria ~0,05


def test_aumentar_aceita_params_dos_detectores():
    X, y = _dados()
    dados = {"treino": (X[:900], y[:900]), "validacao": (X[900:1200], y[900:1200]), "teste": (X[1200:], y[1200:])}
    det = dict(if_n_estimators=50, if_max_samples=128, ae_h1=12, ae_h2=4, ae_epocas=2)
    out = aumentar(dados, 42, det)
    assert all(out[k][0].shape[1] == 32 for k in out)
