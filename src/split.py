"""Divisão cronológica treino/validação/teste (70/15/15) pelo atributo Time.

Uso:
    python -m src.split data/creditcard.csv

Salva os índices em data/splits.npz para que todos os experimentos usem
exatamente a mesma divisão.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

FRACOES = (0.70, 0.15, 0.15)


def split_cronologico(df: pd.DataFrame, fracoes=FRACOES) -> dict[str, np.ndarray]:
    """Ordena por Time e corta em blocos contíguos. Retorna índices do df original."""
    ordem = df.sort_values("Time", kind="stable").index.to_numpy()
    n = len(ordem)
    corte_treino = int(n * fracoes[0])
    corte_val = int(n * (fracoes[0] + fracoes[1]))
    return {
        "treino": ordem[:corte_treino],
        "validacao": ordem[corte_treino:corte_val],
        "teste": ordem[corte_val:],
    }


def main(caminho_csv: str, saida: str = "data/splits.npz") -> None:
    df = pd.read_csv(caminho_csv)
    splits = split_cronologico(df)
    np.savez(saida, **splits)
    for nome, idx in splits.items():
        parte = df.loc[idx]
        print(f"{nome:10s} n={len(idx):6d}  fraudes={int(parte['Class'].sum()):4d} "
              f"({parte['Class'].mean():.4%})  Time=[{parte['Time'].min():.0f}, {parte['Time'].max():.0f}]")
    print(f"índices salvos em {Path(saida).resolve()}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/creditcard.csv")
