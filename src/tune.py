"""Otimização bayesiana com Optuna (TPE), TimeSeriesSplit de 5 folds no treino, objetivo AUPRC.

O ajuste do limiar de decisão na validação está em src/evaluate.py (limiar_otimo).
"""
import numpy as np
import optuna
from sklearn.metrics import average_precision_score
from sklearn.model_selection import TimeSeriesSplit

from src.models import criar_modelo


def espaco(trial: optuna.Trial, nome: str, peso_max: float) -> dict:
    p = {"peso": trial.suggest_float("peso", 1.0, peso_max, log=True)}
    if nome == "xgb":
        p |= dict(
            n_estimators=trial.suggest_int("n_estimators", 100, 600),
            max_depth=trial.suggest_int("max_depth", 3, 10),
            learning_rate=trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            subsample=trial.suggest_float("subsample", 0.5, 1.0),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.5, 1.0),
            min_child_weight=trial.suggest_float("min_child_weight", 1, 20, log=True),
        )
    elif nome == "lgbm":
        p |= dict(
            n_estimators=trial.suggest_int("n_estimators", 100, 600),
            num_leaves=trial.suggest_int("num_leaves", 8, 128, log=True),
            learning_rate=trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            subsample=trial.suggest_float("subsample", 0.5, 1.0),
            subsample_freq=1,
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.5, 1.0),
            min_child_samples=trial.suggest_int("min_child_samples", 10, 200, log=True),
            reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 10, log=True),
        )
    elif nome == "rf":
        # shortcut: espaço do RF limitado (max_samples=0.5, max_features<=0.5) para caber no prazo em CPU
        p |= dict(
            n_estimators=trial.suggest_int("n_estimators", 100, 300),
            max_depth=trial.suggest_int("max_depth", 4, 20),
            min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 20),
            max_features=trial.suggest_float("max_features", 0.1, 0.5),
            max_samples=0.5,
        )
    return p


def tunar(nome, X, y, n_trials=25, seed=42, n_splits=5, timeout=None):
    peso_max = float((y == 0).sum() / (y == 1).sum())

    def objetivo(trial):
        params = espaco(trial, nome, peso_max)
        scores = []
        for i, (tr, va) in enumerate(TimeSeriesSplit(n_splits).split(X)):
            m = criar_modelo(nome, params, seed).fit(X[tr], y[tr])
            scores.append(average_precision_score(y[va], m.predict_proba(X[va])[:, 1]))
            trial.report(float(np.mean(scores)), i)
            if trial.should_prune():
                raise optuna.TrialPruned()
        return float(np.mean(scores))

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=seed),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5),
    )
    study.optimize(
        objetivo, n_trials=n_trials, timeout=timeout,
        callbacks=[lambda s, t: print(f"  [{nome}] trial {t.number:2d} {t.state.name:8s} "
                                      f"AUPRC={t.value if t.value is not None else float('nan'):.4f} "
                                      f"melhor={s.best_value:.4f}", flush=True)],
    )
    # devolve também os parâmetros fixos (ex.: subsample_freq) que não são sugeridos
    melhores = espaco(optuna.trial.FixedTrial(study.best_params), nome, peso_max)
    return melhores, study.best_value, len(study.trials)


def espaco_detector(trial: optuna.Trial, tipo: str) -> dict:
    if tipo == "if":
        return dict(
            if_n_estimators=trial.suggest_int("if_n_estimators", 100, 500),
            if_max_samples=trial.suggest_int("if_max_samples", 64, 4096, log=True),
            if_max_features=trial.suggest_float("if_max_features", 0.5, 1.0),
        )
    h1 = trial.suggest_int("ae_h1", 12, 28)
    return dict(
        ae_h1=h1,
        ae_h2=trial.suggest_int("ae_h2", 2, 10),
        ae_epocas=trial.suggest_int("ae_epocas", 10, 50),
        ae_lr=trial.suggest_float("ae_lr", 1e-4, 1e-2, log=True),
    )


def tunar_detector(tipo, X, y, n_trials=100, seed=42, n_splits=5):
    """Detector ajustado nas legítimas do passado; seu score é avaliado como detector de fraude
    (AUPRC) no bloco seguinte do TimeSeriesSplit. Não usa rótulos para treinar, só para avaliar."""
    from sklearn.preprocessing import StandardScaler
    from src.anomaly import ajustar_ae, ajustar_if, score_ae, score_if
    ajustar, score = (ajustar_if, score_if) if tipo == "if" else (ajustar_ae, score_ae)

    def objetivo(trial):
        p = espaco_detector(trial, tipo)
        scores = []
        for i, (tr, va) in enumerate(TimeSeriesSplit(n_splits).split(X)):
            legit = X[tr][y[tr] == 0]
            sc = StandardScaler().fit(legit)
            m = ajustar(sc.transform(legit), p, seed)
            scores.append(average_precision_score(y[va], score(m, sc.transform(X[va]))))
            trial.report(float(np.mean(scores)), i)
            if trial.should_prune():
                raise optuna.TrialPruned()
        return float(np.mean(scores))

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=5))
    study.optimize(objetivo, n_trials=n_trials,
                   callbacks=[lambda s, t: print(f"  [{tipo}] trial {t.number:2d} {t.state.name:8s} "
                                                 f"AUPRC={t.value if t.value is not None else float('nan'):.4f} "
                                                 f"melhor={s.best_value:.4f}", flush=True)])
    return study.best_params, study.best_value, len(study.trials)
