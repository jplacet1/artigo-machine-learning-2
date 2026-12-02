# Resultados

Gerado por `python -m src.run report`. Teste cronológico: 42722 transações, 52 fraudes.

## Métricas no teste (média ± desvio entre sementes)

| Modelo                                   |   n_sementes | AUPRC         | MCC           | F1            | F2            | Precisao      | Recall        | ROC_AUC       |
|:-----------------------------------------|-------------:|:--------------|:--------------|:--------------|:--------------|:--------------|:--------------|:--------------|
| Proposta (stacking + scores de anomalia) |            5 | 0.761 ± 0.003 | 0.819 ± 0.012 | 0.813 ± 0.011 | 0.759 ± 0.013 | 0.923 ± 0.028 | 0.727 ± 0.016 | 0.974 ± 0.003 |
| Ablação: stacking sem scores             |            5 | 0.764 ± 0.006 | 0.817 ± 0.016 | 0.811 ± 0.014 | 0.758 ± 0.006 | 0.919 ± 0.043 | 0.727 ± 0.009 | 0.975 ± 0.006 |
| Proposta com SMOTE nos folds             |            5 | 0.761 ± 0.003 | 0.762 ± 0.022 | 0.760 ± 0.021 | 0.739 ± 0.021 | 0.801 ± 0.071 | 0.727 ± 0.034 | 0.975 ± 0.003 |
| Zuberi et al. (2026)                     |            5 | 0.769 ± 0.005 | 0.810 ± 0.029 | 0.806 ± 0.026 | 0.764 ± 0.019 | 0.893 ± 0.079 | 0.738 ± 0.029 | 0.958 ± 0.010 |
| Shanaa e Abdallah (2025)                 |            5 | 0.777 ± 0.007 | 0.844 ± 0.011 | 0.837 ± 0.011 | 0.775 ± 0.014 | 0.965 ± 0.021 | 0.738 ± 0.017 | 0.966 ± 0.014 |
| Khalid et al. (2024)                     |            5 | 0.754 ± 0.004 | 0.773 ± 0.026 | 0.764 ± 0.022 | 0.702 ± 0.010 | 0.900 ± 0.062 | 0.665 ± 0.011 | 0.970 ± 0.002 |

## Proposta vs. alternativas (bootstrap pareado, 1000 reamostragens; McNemar na semente 42)

| Proposta vs.                 | ΔAUPRC [IC 95%]         | ΔMCC [IC 95%]           | AUPRC significativo   | MCC significativo   |   McNemar p |
|:-----------------------------|:------------------------|:------------------------|:----------------------|:--------------------|------------:|
| Ablação: stacking sem scores | -0.003 [-0.010, +0.002] | +0.001 [-0.008, +0.012] | não                   | não                 |       0.375 |
| Proposta com SMOTE nos folds | -0.000 [-0.018, +0.014] | +0.057 [+0.027, +0.092] | não                   | sim                 |       0.022 |
| Zuberi et al. (2026)         | -0.008 [-0.032, +0.012] | +0.008 [-0.031, +0.041] | não                   | não                 |       1     |
| Shanaa e Abdallah (2025)     | -0.016 [-0.040, +0.004] | -0.025 [-0.051, -0.007] | não                   | sim                 |       1     |
| Khalid et al. (2024)         | +0.006 [-0.033, +0.049] | +0.045 [-0.008, +0.101] | não                   | não                 |       1     |

## Efeito do vazamento (semente 42)

| Cenário                                |   AUPRC |   MCC |    F1 |    F2 |   Precisao |   Recall |   ROC_AUC |
|:---------------------------------------|--------:|------:|------:|------:|-----------:|---------:|----------:|
| Khalid — split aleatório, SMOTE antes  |   1     | 0.985 | 0.993 | 0.993 |      0.991 |    0.994 |     1     |
| Khalid — protocolo temporal            |   0.752 | 0.809 | 0.795 | 0.717 |      0.972 |    0.673 |     0.969 |
| XGBoost — split aleatório, SMOTE antes |   1     | 1     | 1     | 1     |      1     |    1     |     1     |
| XGBoost — protocolo temporal           |   0.766 | 0.799 | 0.791 | 0.729 |      0.923 |    0.692 |     0.961 |

![Curvas PR](curvas_pr.png)
