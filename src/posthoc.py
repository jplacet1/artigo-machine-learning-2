"""Análise estatística posterior (post hoc) sobre as predições salvas da rodada 2.

Foi escrita em 02/12/2026, depois da avaliação final, e não participa da seleção nem da
otimização de nenhum modelo: não treina nada, não escolhe hiperparâmetros nem limiares e
não altera nenhum número das tabelas principais. Lê apenas results/preds/ (probabilidades
no teste e limiar escolhido na validação, por semente) e os rótulos do teste, usados só
para medir, como em qualquer métrica de teste.

    python -m src.posthoc      # -> results/posthoc.md

1. Limiares escolhidos na validação e falsos positivos no teste, por semente. Nenhum
   limiar é ajustado com os rótulos do teste.
2. McNemar exato da proposta contra cada alternativa em todas as sementes
   (o relatório principal usa só a semente 42).
3. IC do bootstrap pareado de ΔAUPRC e de ΔMCC em 95% e em 99,5% (Bonferroni para a família
   de 10 comparações: cinco alternativas × duas métricas).
"""
from pathlib import Path

import numpy as np
from statsmodels.stats.contingency_tables import mcnemar

PREDS = Path("results/preds")
CONFIGS = ["proposta", "sem_scores", "proposta_smote", "zuberi", "shanaa", "khalid"]
SEEDS = range(42, 47)


def mcc(y, pred):
    tp = np.sum(pred & (y == 1)); fp = np.sum(pred & (y == 0))
    fn = np.sum(~pred & (y == 1)); tn = np.sum(~pred & (y == 0))
    den = np.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    return float((tp * tn - fp * fn) / den) if den else 0.0


class APRapida:
    """AUPRC (average precision) de um vetor de scores sob reamostragem, a partir das contagens de
    cada transação na reamostragem. Mesma definição do scikit-learn (degraus nos scores distintos)."""

    def __init__(self, y, p):
        self.ordem = np.argsort(-p, kind="stable")
        ps, self.ys = p[self.ordem], y[self.ordem].astype(float)
        fim = np.flatnonzero(np.r_[ps[1:] != ps[:-1], True])       # último índice de cada score distinto
        corte = np.searchsorted(fim, np.flatnonzero(self.ys)[-1]) + 1  # nada depois da última fraude importa
        self.fim = fim[:corte]
        self.n = self.fim[-1] + 1
        self.ordem, self.ys = self.ordem[:self.n], self.ys[:self.n]

    def __call__(self, w):
        ws = w[self.ordem]
        tp, tot = np.cumsum(ws * self.ys)[self.fim], np.cumsum(ws)[self.fim]
        prec = np.divide(tp, tot, out=np.zeros_like(tp), where=tot > 0)
        return float(np.sum(np.diff(tp, prepend=0.0) * prec) / tp[-1])


def main():
    y = np.load(PREDS / "y_teste.npy").astype(int)
    P = {c: [(d["p_teste"], float(d["limiar"])) for d in (np.load(PREDS / f"{c}_s{s}.npz") for s in SEEDS)]
         for c in CONFIGS}
    md = ["# Análises post hoc\n", "Gerado por `python -m src.posthoc` a partir de `results/preds/`. Análise estatística posterior à avaliação final: "
          "não participa da seleção nem da otimização de nenhum modelo, e nenhum limiar é ajustado com os rótulos do teste.\n",
          "## 1. Limiar da validação por semente\n",
          "| Modelo | Limiares (por semente) | FP no teste (por semente) | MCC (limiar da validação) |",
          "|---|---|---|---|"]
    for c in CONFIGS:
        m = [mcc(y, p >= l) for p, l in P[c]]
        fp = [int(np.sum((p >= l) & (y == 0))) for p, l in P[c]]
        md.append(f"| {c} | {', '.join(f'{l:.3f}' for _, l in P[c])} | {', '.join(map(str, fp))} | "
                  f"{np.mean(m):.3f} ± {np.std(m, ddof=1):.3f} |")
    md += ["\n## 2. McNemar exato, proposta vs. alternativa, por semente (42 a 46)\n",
           "| Alternativa | p por semente |", "|---|---|"]
    for c in CONFIGS[1:]:
        ps = []
        for (pa, la), (pb, lb) in zip(P["proposta"], P[c]):
            a, b = (pa >= la) == (y == 1), (pb >= lb) == (y == 1)
            t = [[np.sum(a & b), np.sum(a & ~b)], [np.sum(~a & b), np.sum(~a & ~b)]]
            ps.append(f"{mcnemar(t, exact=True).pvalue:.3f}")
        md.append(f"| {c} | {', '.join(ps)} |")
    rng = np.random.default_rng(0)
    difs = {c: [] for c in CONFIGS[1:]}
    difs_ap = {c: [] for c in CONFIGS[1:]}
    AP = {c: [APRapida(y, p) for p, _ in P[c]] for c in CONFIGS}
    for _ in range(2000):
        i = rng.integers(0, len(y), len(y))
        yi = y[i]
        if yi.sum() == 0:
            continue
        mp = [mcc(yi, (p >= l)[i]) for p, l in P["proposta"]]
        w = np.bincount(i, minlength=len(y)).astype(float)
        ap = [f(w) for f in AP["proposta"]]
        for c in difs:
            difs[c].append(np.mean([a - mcc(yi, (p >= l)[i]) for a, (p, l) in zip(mp, P[c])]))
            difs_ap[c].append(np.mean([a - f(w) for a, f in zip(ap, AP[c])]))
    md += ["\n## 3. Diferenças (proposta − alternativa), bootstrap pareado com 2000 reamostragens\n",
           "Família de dez comparações (cinco alternativas × AUPRC e MCC): Bonferroni leva cada intervalo de 95% para 99,5%.\n",
           "| Alternativa | Métrica | Diferença | IC 95% | IC 99,5% (Bonferroni) | Exclui zero com Bonferroni |", "|---|---|---|---|---|---|"]
    for nome, tab in (("AUPRC", difs_ap), ("MCC", difs)):
        for c, d in tab.items():
            q = lambda a: f"[{np.percentile(d, a):+.3f}, {np.percentile(d, 100 - a):+.3f}]"
            sig = "sim" if np.percentile(d, 0.25) > 0 or np.percentile(d, 99.75) < 0 else "não"
            md.append(f"| {c} | {nome} | {np.mean(d):+.3f} | {q(2.5)} | {q(0.25)} | {sig} |")
    Path("results/posthoc.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
