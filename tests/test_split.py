import numpy as np
import pandas as pd

from src.split import split_cronologico


def test_split_cronologico_sem_sobreposicao_e_em_ordem():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"Time": rng.permutation(1000).astype(float), "Class": 0})
    s = split_cronologico(df)

    assert [len(s[k]) for k in ("treino", "validacao", "teste")] == [700, 150, 150]
    todos = np.concatenate(list(s.values()))
    assert len(np.unique(todos)) == len(df)  # nenhuma linha repetida ou perdida
    # todo o treino vem antes da validação, que vem antes do teste
    assert df.loc[s["treino"], "Time"].max() < df.loc[s["validacao"], "Time"].min()
    assert df.loc[s["validacao"], "Time"].max() < df.loc[s["teste"], "Time"].min()
