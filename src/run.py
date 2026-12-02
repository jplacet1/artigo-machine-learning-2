"""Orquestra os experimentos.

    python -m src.run tune  [--trials 100] [--timeout 1200]  # detectores e ensemble -> results/params.json
    python -m src.run final [--seeds 5]                       # modelos finais  -> results/preds/
    python -m src.run report                                  # tabelas e figuras -> results/

Cada etapa salva o que produz e pula o que já existe, então pode ser retomada.
"""
import argparse
import json
import time
from pathlib import Path

from src.anomaly import aumentar
from src.features import carregar, preparar
from src.models import MODELOS
from src.tune import tunar, tunar_detector

RESULTS = Path("results")
PARAMS = RESULTS / "params.json"
SEED_BASE = 42


def dados_base():
    df, idx = carregar()
    return preparar(df, idx)


def params_detectores(params: dict) -> dict:
    """Hiperparâmetros otimizados dos detectores, sem as chaves de registro (_*)."""
    return {k: v for k, v in params.get("detectores", {}).items() if not k.startswith("_")}


def etapa_tune(trials: int, timeout: int | None):
    RESULTS.mkdir(exist_ok=True)
    params = json.loads(PARAMS.read_text()) if PARAMS.exists() else {}
    base = dados_base()
    Xtr, ytr = base["treino"]
    for tipo in ("if", "ae"):  # detectores primeiro: os scores da variante com_scores dependem deles
        if f"_{tipo}_cv_auprc" in params.get("detectores", {}):
            continue
        t0 = time.time()
        print(f"== detector {tipo}", flush=True)
        melhores, valor, n = tunar_detector(tipo, Xtr, ytr, n_trials=trials, seed=SEED_BASE)
        d = params.setdefault("detectores", {})
        d.update(melhores, **{f"_{tipo}_cv_auprc": valor, f"_{tipo}_trials": n})
        PARAMS.write_text(json.dumps(params, indent=2))
        print(f"   {tipo}: AUPRC CV={valor:.4f} em {n} trials ({time.time() - t0:.0f}s)", flush=True)
    det = params_detectores(params)
    variantes = {"sem_scores": lambda: base, "com_scores": lambda: aumentar(base, SEED_BASE, det)}
    for variante, obter in variantes.items():
        if all(m in params.get(variante, {}) for m in MODELOS):
            continue
        X, y = obter()["treino"]
        params.setdefault(variante, {})
        for nome in MODELOS:
            if nome in params[variante]:
                continue
            t0 = time.time()
            print(f"== {variante} / {nome}", flush=True)
            melhores, valor, n = tunar(nome, X, y, n_trials=trials, seed=SEED_BASE, timeout=timeout)
            params[variante][nome] = melhores
            params[variante][f"_{nome}_cv_auprc"] = valor
            params[variante][f"_{nome}_trials"] = n
            PARAMS.write_text(json.dumps(params, indent=2))
            print(f"   {nome}: AUPRC CV={valor:.4f} em {n} trials ({time.time() - t0:.0f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("etapa", choices=["tune", "final", "report"])
    ap.add_argument("--trials", type=int, default=100)
    ap.add_argument("--timeout", type=int, default=None, help="segundos por modelo")
    ap.add_argument("--seeds", type=int, default=5)
    a = ap.parse_args()
    if a.etapa == "tune":
        etapa_tune(a.trials, a.timeout)
    elif a.etapa == "final":
        from src.experimentos import etapa_final
        etapa_final(a.seeds)
    else:
        from src.experimentos import etapa_report
        etapa_report()


if __name__ == "__main__":
    main()
