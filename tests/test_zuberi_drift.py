import json

import numpy as np
import pandas as pd

from src import baselines, drift, experimentos


def _df(n=2000, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(rng.normal(size=(n, 28)), columns=[f"V{i}" for i in range(1, 29)])
    df["Time"] = np.sort(rng.uniform(0, 172800, n))
    df["Amount"] = rng.exponential(80, n)
    df["Class"] = (rng.random(n) < 0.05).astype(int)
    df.loc[df["Class"] == 1, ["V1", "V2"]] += 3
    return df


def test_matriz_zuberi_tem_33_atributos():
    df = _df()
    out = baselines.matriz_zuberi(df, {"treino": df.index[:10]})
    assert out["treino"][0].shape == (10, 33)
    j = baselines.COLS_ZUBERI.index("Amount_log")
    assert np.allclose(out["treino"][0][:, j], np.log1p(df["Amount"][:10]), atol=1e-5)


def test_selecao_shap_acha_atributos_informativos_e_pipeline_roda():
    df = _df()
    d = baselines.matriz_zuberi(df, {"treino": df.index[:1500], "teste": df.index[1500:]})
    X, y = d["treino"]
    sel = baselines.SelecaoSHAP(15).fit(X, y)
    topo = {baselines.COLS_ZUBERI[i] for i in sel.idx_[:2]}
    assert topo == {"V1", "V2"}
    p = baselines.zuberi(42).fit(X, y).predict_proba(d["teste"][0])[:, 1]
    assert p.shape == (500,) and ((p >= 0) & (p <= 1)).all()


def test_psi_js_zero_sem_mudanca_e_alto_com_deslocamento():
    rng = np.random.default_rng(0)
    a = rng.normal(size=20000)
    psi0, js0 = drift.psi_js(a, rng.normal(size=20000))
    psi1, js1 = drift.psi_js(a, rng.normal(1, 1, 20000))
    assert psi0 < 0.01 and js0 < 0.01
    assert psi1 > 0.25 and js1 > js0
    assert drift.faixa_psi(0.05) == "sem mudança" and drift.faixa_psi(0.3) == "grande"


def test_relatorio_roda_com_vazamento_em_varias_sementes(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    y = (rng.random(3000) < 0.02).astype(int)
    preds = tmp_path / "preds"
    preds.mkdir()
    np.save(preds / "y_teste.npy", y)
    for c in ("proposta", "sem_scores", "khalid"):
        for s in (42, 43):
            np.savez(preds / f"{c}_s{s}.npz", p_teste=np.clip(y * 0.6 + rng.random(3000) * 0.5, 0, 1), limiar=0.5)
    m = {"AUPRC": 1.0, "MCC": 1.0, "F1": 1.0, "F2": 1.0, "Precisao": 1.0, "Recall": 1.0, "ROC_AUC": 1.0}
    (tmp_path / "vazamento.json").write_text(json.dumps({"xgb_vazado": [m, m], "khalid_vazado": [m, m]}))
    X = rng.normal(size=(500, 2))
    drift.tabela_drift(X, {"teste": X + 1}, ["a", "b"]).to_csv(tmp_path / "drift.csv", index=False)
    drift.prevalencia({"treino": y, "teste": y}).to_csv(tmp_path / "prevalencia.csv", index=False)
    monkeypatch.setattr(experimentos, "RESULTS", tmp_path)
    monkeypatch.setattr(experimentos, "PREDS", preds)
    experimentos.etapa_report()
    md = (tmp_path / "resultados.md").read_text(encoding="utf-8")
    assert "Khalid — protocolo temporal" in md and "Drift entre as divisões" in md
