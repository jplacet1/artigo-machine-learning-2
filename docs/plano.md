# Plano de Execução

Passo a passo para executar o projeto seguindo a [proposta](proposta.md) e o [enunciado](enunciado.md).

> ⚠️ **Prazo:** pelo cronograma da proposta, a Semana 4 terminava em 24/11. Confirmar com o professor a data real de entrega da AV2.

## 0. Declaração de uso de IA (contínuo, obrigatório)

Registrar **todo** uso de IA em [`declaracao-ia.md`](declaracao-ia.md): ferramenta, prompt e como a resposta influenciou o projeto. Sem esse anexo a nota é **zero**. Atualizar a cada sessão, não no fim.

## 1. Ambiente

```bash
python3 -m venv .venv && source .venv/bin/activate   # ou: uv venv
pip install -r requirements.txt
pytest -q
```

## 2. Dados e protocolo (base de tudo)

1. Baixar a base: `kaggle datasets download mlg-ulb/creditcardfraud -p data --unzip`
2. Gerar a divisão cronológica 70/15/15: `python -m src.split data/creditcard.csv` → salva `data/splits.npz`.
   Todos os experimentos carregam esses índices, para que todos usem a mesma divisão.
3. EDA em `notebooks/` (distribuição de Time/Amount, taxa de fraude por split).
4. `src/features.py`: RobustScaler em Amount + hora do dia derivada de Time, com `fit` **só no treino**.
5. **O teste fica guardado.** Usado uma única vez, na avaliação final.

## 3. Baselines (antes da proposta)

Em `src/baselines.py`:

- **Zuberi et al. (2026):** soft voting no protocolo temporal. É a régua honesta.
- **Khalid et al. (2024):** duas vezes, com vazamento (split aleatório + SMOTE antes da divisão) e sem vazamento. Mede a inflação das métricas (objetivo secundário).
- **Shanaa e Abdallah (2025):** fusão tardia (pontuação ponderada) de autoencoder + Isolation Forest + XGBoost + RF.

## 4. Proposta

1. `src/anomaly.py`: Isolation Forest e autoencoder treinados só com legítimas do treino; scores viram atributos novos.
2. `src/models.py`: XGBoost, LightGBM e Random Forest + stacking (meta-modelo: regressão logística). Desbalanceamento por peso de classe; SMOTE só dentro dos folds, como comparação.
3. `src/tune.py`: Optuna (TPE), TimeSeriesSplit de 5 folds no treino, objetivo AUPRC. Ajuste do limiar de decisão na validação.
4. Ablação: com × sem scores de anomalia.

## 5. Avaliação final

Em `src/evaluate.py`:

- Métricas: AUPRC (principal), MCC, F1, F2, precisão, recall, ROC-AUC.
- 5 sementes por configuração (média ± desvio padrão).
- Bootstrap pareado (IC 95%) da diferença de AUPRC e MCC vs. cada baseline + teste de McNemar.
- Hipótese confirmada se o IC da diferença não contiver zero.

## 6. Artigo (template SBC)

Em `artigo/`, com o template LaTeX oficial da SBC (no Overleaf: "SBC Conferences Template"). Reaproveitar a proposta:

| Seção do artigo | Fonte na proposta |
|---|---|
| Introdução | Seção 3 |
| Trabalhos Relacionados | Seções 4 e 4.1 |
| Metodologia | Seção 5 + Figura 1 |
| Resultados e Discussões | Saídas de `src/evaluate.py` |
| Anexo: Declaração de IA | [`declaracao-ia.md`](declaracao-ia.md) |

## Divisão de trabalho

Os passos 2 e 3 podem rodar em paralelo. Exemplo: uma pessoa faz split/features e o baseline de Zuberi; a outra faz autoencoder e Isolation Forest. A interface comum é `data/splits.npz`.
