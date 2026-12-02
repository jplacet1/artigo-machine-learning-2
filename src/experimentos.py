"""Etapas `final` e `report` de src/run.py."""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler

from src import baselines, drift
from src.anomaly import aumentar
from src.evaluate import bootstrap_pareado, limiar_otimo, metricas, teste_mcnemar
from src.features import Preprocessador, carregar
from src.models import criar_modelo, criar_stacking
from src.run import PARAMS, RESULTS, SEED_BASE, dados_base, params_detectores

PREDS = RESULTS / "preds"
CONFIGS = {
    "proposta": "Proposta (stacking + scores de anomalia)",
    "sem_scores": "Ablação: stacking sem scores",
    "proposta_smote": "Proposta com SMOTE nos folds",
    "zuberi": "Zuberi et al. (2026)",
    "shanaa": "Shanaa e Abdallah (2025)",
    "khalid": "Khalid et al. (2024)",
}


def _rodar(nome, base, aug, zub, params, seed):
    """Treina no treino e devolve (p_val, p_teste). `zub` é a matriz de 33 atributos de Zuberi."""
    if nome == "shanaa":
        p_val, p_teste, _ = baselines.shanaa(base, aug, seed)
        return p_val, p_teste
    if nome == "proposta":
        dados, m = aug, criar_stacking(params["com_scores"], seed)
    elif nome == "sem_scores":
        dados, m = base, criar_stacking(params["sem_scores"], seed)
    elif nome == "proposta_smote":
        dados, m = aug, criar_stacking(params["com_scores"], seed, smote=True)
    elif nome == "zuberi":
        dados, m = zub, baselines.zuberi(seed)
    else:
        dados, m = base, getattr(baselines, nome)(seed)
    m.fit(*dados["treino"])
    return m.predict_proba(dados["validacao"][0])[:, 1], m.predict_proba(dados["teste"][0])[:, 1]


def etapa_final(n_seeds: int):
    PREDS.mkdir(parents=True, exist_ok=True)
    params = json.loads(PARAMS.read_text())
    base = dados_base()
    zub = baselines.matriz_zuberi(*carregar())
    np.save(PREDS / "y_teste.npy", base["teste"][1])
    if not (RESULTS / "drift.csv").exists():
        etapa_drift(zub)
    for seed in range(SEED_BASE, SEED_BASE + n_seeds):
        pendentes = [c for c in CONFIGS if not (PREDS / f"{c}_s{seed}.npz").exists()]
        if not pendentes:
            continue
        print(f"== semente {seed}: scores de anomalia", flush=True)
        aug = aumentar(base, seed, params_detectores(params))
        for nome in pendentes:
            p_val, p_teste = _rodar(nome, base, aug, zub, params, seed)
            lim = limiar_otimo(base["validacao"][1], p_val)
            np.savez(PREDS / f"{nome}_s{seed}.npz", p_teste=p_teste, limiar=lim)
            r = metricas(base["teste"][1], p_teste, lim)
            print(f"   {nome:15s} AUPRC={r['AUPRC']:.4f} MCC={r['MCC']:.4f}", flush=True)
    if not (RESULTS / "vazamento.json").exists():
        etapa_vazamento(params, n_seeds)


def etapa_drift(zub):
    """Drift entre as divisões nos 15 atributos SHAP de Zuberi (seleção ajustada no treino, semente 42)."""
    print("== drift (PSI, KS, JS) nos atributos SHAP", flush=True)
    Xtr, ytr = zub["treino"]
    sc = StandardScaler().fit(Xtr)
    sel = baselines.SelecaoSHAP(15, SEED_BASE).fit(sc.transform(Xtr), ytr)
    nomes = [baselines.COLS_ZUBERI[i] for i in sel.idx_]
    X = {k: sel.transform(sc.transform(zub[k][0])) for k in zub}
    tab = drift.tabela_drift(X["treino"], {"validacao": X["validacao"], "teste": X["teste"]}, nomes)
    tab.to_csv(RESULTS / "drift.csv", index=False)
    drift.prevalencia({k: zub[k][1] for k in zub}).to_csv(RESULTS / "prevalencia.csv", index=False)
    print(f"   atributos SHAP: {', '.join(nomes)}", flush=True)


def etapa_vazamento(params, n_seeds: int):
    """Objetivo secundário: o mesmo modelo avaliado com protocolo vazado e com protocolo temporal."""
    out = {}
    for seed in range(SEED_BASE, SEED_BASE + n_seeds):
        print(f"== cenário com vazamento, semente {seed}", flush=True)
        for k, v in _vazamento_semente(params, seed).items():
            out.setdefault(k, []).append(v)
            print(f"   {k:15s} AUPRC={v['AUPRC']:.4f} MCC={v['MCC']:.4f}", flush=True)
    (RESULTS / "vazamento.json").write_text(json.dumps(out, indent=2))


def _vazamento_semente(params, seed):
    df, idx = carregar()
    out = {}

    # Protocolo dos baselines: pré-processamento e balanceamento na base inteira, depois split aleatório 80/20.
    X_all = Preprocessador().fit(df).transform(df)
    y_all = df["Class"].to_numpy()

    Xu, yu = RandomUnderSampler(sampling_strategy=baselines.RAZAO_UNDERSAMPLING, random_state=seed).fit_resample(X_all, y_all)
    Xb, yb = SMOTE(random_state=seed).fit_resample(Xu, yu)
    Xtr, Xte, ytr, yte = train_test_split(Xb, yb, test_size=0.2, stratify=yb, random_state=seed)
    sc = StandardScaler().fit(Xtr)
    m = baselines.votacao_khalid(seed).fit(sc.transform(Xtr), ytr)
    out["khalid_vazado"] = metricas(yte, m.predict_proba(sc.transform(Xte))[:, 1], 0.5)

    p_xgb = dict(params["sem_scores"]["xgb"], peso=1.0)
    Xb, yb = SMOTE(random_state=seed).fit_resample(X_all, y_all)
    Xtr, Xte, ytr, yte = train_test_split(Xb, yb, test_size=0.2, stratify=yb, random_state=seed)
    m = criar_modelo("xgb", p_xgb, seed).fit(Xtr, ytr)
    out["xgb_vazado"] = metricas(yte, m.predict_proba(Xte)[:, 1], 0.5)

    base = dados_base()
    Xs, ys = SMOTE(random_state=seed).fit_resample(*base["treino"])
    m = criar_modelo("xgb", p_xgb, seed).fit(Xs, ys)
    lim = limiar_otimo(base["validacao"][1], m.predict_proba(base["validacao"][0])[:, 1])
    out["xgb_temporal"] = metricas(base["teste"][1], m.predict_proba(base["teste"][0])[:, 1], lim)
    return out


def _carregar_preds():
    y = np.load(PREDS / "y_teste.npy")
    preds = {}
    for c in CONFIGS:
        arqs = sorted(PREDS.glob(f"{c}_s[0-9]*.npz"))
        if arqs:
            dados = [np.load(a) for a in arqs]
            preds[c] = {"p": [d["p_teste"] for d in dados], "lim": [float(d["limiar"]) for d in dados]}
    return y, preds


def etapa_report():
    y, preds = _carregar_preds()

    # 1. Métricas no teste: média ± desvio entre sementes
    linhas = []
    for c, d in preds.items():
        ms = pd.DataFrame([metricas(y, p, l) for p, l in zip(d["p"], d["lim"])])
        linhas.append({"Modelo": CONFIGS[c], "n_sementes": len(ms),
                       **{k: f"{ms[k].mean():.3f} ± {ms[k].std(ddof=1) if len(ms) > 1 else 0:.3f}" for k in ms}})
    tabela = pd.DataFrame(linhas)
    tabela.to_csv(RESULTS / "tabela_metricas.csv", index=False)

    # 2. Proposta vs. cada alternativa: bootstrap pareado + McNemar (primeira semente)
    comps = []
    for c in preds:
        if c == "proposta":
            continue
        A, B = preds["proposta"], preds[c]
        s = min(len(A["p"]), len(B["p"]))
        b = bootstrap_pareado(y, A["p"][:s], B["p"][:s], A["lim"][:s], B["lim"][:s])
        mc = teste_mcnemar(y, A["p"][0] >= A["lim"][0], B["p"][0] >= B["lim"][0])
        comps.append({
            "Proposta vs.": CONFIGS[c],
            "ΔAUPRC [IC 95%]": f"{b['AUPRC']['dif_media']:+.3f} [{b['AUPRC']['ic95'][0]:+.3f}, {b['AUPRC']['ic95'][1]:+.3f}]",
            "ΔMCC [IC 95%]": f"{b['MCC']['dif_media']:+.3f} [{b['MCC']['ic95'][0]:+.3f}, {b['MCC']['ic95'][1]:+.3f}]",
            "AUPRC significativo": "sim" if b["AUPRC"]["ic95"][0] > 0 or b["AUPRC"]["ic95"][1] < 0 else "não",
            "MCC significativo": "sim" if b["MCC"]["ic95"][0] > 0 or b["MCC"]["ic95"][1] < 0 else "não",
            "McNemar p": f"{mc['p_valor']:.3f}",
        })
    comparacoes = pd.DataFrame(comps)
    comparacoes.to_csv(RESULTS / "comparacoes.csv", index=False)

    # 3. Vazamento
    md_vaz = ""
    if (RESULTS / "vazamento.json").exists():
        vaz = json.loads((RESULTS / "vazamento.json").read_text())
        if "khalid" in preds:
            k = preds["khalid"]
            vaz["khalid_temporal"] = [metricas(y, p, l) for p, l in zip(k["p"], k["lim"])]
        nomes = {"khalid_vazado": "Khalid — split aleatório, SMOTE antes", "khalid_temporal": "Khalid — protocolo temporal",
                 "xgb_vazado": "XGBoost — split aleatório, SMOTE antes", "xgb_temporal": "XGBoost — protocolo temporal"}
        linhas_v = []
        for k in nomes:
            if k in vaz:
                mv = pd.DataFrame(vaz[k])
                linhas_v.append({"Cenário": nomes[k], "n_sementes": len(mv),
                                 **{m: f"{mv[m].mean():.3f} ± {mv[m].std(ddof=1) if len(mv) > 1 else 0:.3f}" for m in mv}})
        dv = pd.DataFrame(linhas_v)
        dv.to_csv(RESULTS / "vazamento.csv", index=False)
        md_vaz = "\n## Efeito do vazamento (média ± desvio entre sementes)\n\n" + dv.to_markdown(index=False) + "\n"

    # Drift entre as divisões (Zuberi et al., 2026)
    md_drift = ""
    if (RESULTS / "drift.csv").exists():
        d = pd.read_csv(RESULTS / "drift.csv")
        resumo = d.groupby("Comparação").agg(**{
            "PSI médio": ("PSI", "mean"), "PSI máx.": ("PSI", "max"),
            "PSI moderada": ("Faixa PSI", lambda s: int((s == "moderada").sum())),
            "PSI grande": ("Faixa PSI", lambda s: int((s == "grande").sum())),
            "KS rejeita (Bonferroni)": ("Rejeita H0 (Bonferroni)", "sum"),
            "JS médio (nats)": ("JS (nats)", "mean")}).reset_index()
        prev = pd.read_csv(RESULTS / "prevalencia.csv")
        md_drift = ("\n## Drift entre as divisões (15 atributos SHAP; detalhe por atributo em drift.csv)\n\n"
                    + resumo.to_markdown(index=False, floatfmt=".3f") + "\n\n"
                    + prev.to_markdown(index=False, floatfmt=".4g") + "\n")

    # 4. Curvas Precisão–Recall (primeira semente)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for c, d in preds.items():
        pr, rc, _ = precision_recall_curve(y, d["p"][0])
        ax.plot(rc, pr, label=CONFIGS[c], lw=2 if c == "proposta" else 1)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precisão")
    ax.set_title("Curvas Precisão–Recall no teste (semente 42)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS / "curvas_pr.png", dpi=200)

    md = ("# Resultados\n\nGerado por `python -m src.run report`. Teste cronológico: "
          f"{len(y)} transações, {int(y.sum())} fraudes.\n\n## Métricas no teste (média ± desvio entre sementes)\n\n"
          + tabela.to_markdown(index=False)
          + "\n\n## Proposta vs. alternativas (bootstrap pareado, 1000 reamostragens; McNemar na semente 42)\n\n"
          + comparacoes.to_markdown(index=False) + "\n" + md_vaz + md_drift
          + "\n![Curvas PR](curvas_pr.png)\n")
    (RESULTS / "resultados.md").write_text(md, encoding="utf-8")
    print(md)
