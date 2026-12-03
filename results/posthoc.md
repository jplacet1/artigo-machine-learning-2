# Análises post hoc

Gerado por `python -m src.posthoc` a partir de `results/preds/`. Análise estatística posterior à avaliação final: não participa da seleção nem da otimização de nenhum modelo, e nenhum limiar é ajustado com os rótulos do teste.

## 1. Limiar da validação por semente

| Modelo | Limiares (por semente) | FP no teste (por semente) | MCC (limiar da validação) |
|---|---|---|---|
| proposta | 0.382, 0.646, 0.370, 0.626, 0.686 | 13, 2, 6, 2, 3 | 0.797 ± 0.028 |
| sem_scores | 0.412, 0.554, 0.410, 0.481, 0.577 | 7, 4, 6, 5, 5 | 0.802 ± 0.008 |
| proposta_smote | 0.371, 0.324, 0.229, 0.251, 0.234 | 7, 11, 10, 10, 12 | 0.766 ± 0.010 |
| zuberi | 0.705, 0.594, 0.717, 0.787, 0.611 | 1, 7, 3, 1, 4 | 0.793 ± 0.018 |
| shanaa | 0.494, 0.562, 0.567, 0.596, 0.410 | 2, 1, 1, 1, 1 | 0.841 ± 0.012 |
| khalid | 0.577, 0.581, 0.575, 0.594, 0.646 | 16, 11, 10, 8, 3 | 0.741 ± 0.039 |

## 2. McNemar exato, proposta vs. alternativa, por semente (42 a 46)

| Alternativa | p por semente |
|---|---|
| sem_scores | 0.109, 1.000, 1.000, 0.625, 0.500 |
| proposta_smote | 0.344, 0.065, 0.375, 0.109, 0.065 |
| zuberi | 0.238, 0.289, 1.000, 1.000, 0.688 |
| shanaa | 0.006, 0.125, 0.219, 1.000, 0.125 |
| khalid | 0.377, 0.049, 0.210, 0.092, 1.000 |

## 3. Diferenças (proposta − alternativa), bootstrap pareado com 2000 reamostragens

Família de dez comparações (cinco alternativas × AUPRC e MCC): Bonferroni leva cada intervalo de 95% para 99,5%.

| Alternativa | Métrica | Diferença | IC 95% | IC 99,5% (Bonferroni) | Exclui zero com Bonferroni |
|---|---|---|---|---|---|
| sem_scores | AUPRC | -0.005 | [-0.014, +0.003] | [-0.020, +0.006] | não |
| proposta_smote | AUPRC | -0.002 | [-0.021, +0.015] | [-0.033, +0.020] | não |
| zuberi | AUPRC | -0.011 | [-0.038, +0.014] | [-0.051, +0.026] | não |
| shanaa | AUPRC | -0.015 | [-0.036, +0.004] | [-0.049, +0.012] | não |
| khalid | AUPRC | +0.033 | [-0.004, +0.084] | [-0.011, +0.115] | não |
| sem_scores | MCC | -0.005 | [-0.027, +0.017] | [-0.035, +0.031] | não |
| proposta_smote | MCC | +0.032 | [-0.005, +0.072] | [-0.018, +0.090] | não |
| zuberi | MCC | +0.003 | [-0.044, +0.053] | [-0.058, +0.077] | não |
| shanaa | MCC | -0.045 | [-0.074, -0.021] | [-0.091, -0.016] | sim |
| khalid | MCC | +0.056 | [-0.004, +0.123] | [-0.041, +0.165] | não |
