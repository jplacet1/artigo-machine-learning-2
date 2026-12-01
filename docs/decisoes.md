# Decisões técnicas e desvios em relação à proposta

Registro das escolhas de implementação e do porquê de cada uma. Serve para a seção de Metodologia/Limitações do artigo e para a Etapa 3 da avaliação (clareza nas decisões).

## Protocolo

| Decisão | Por quê |
|---|---|
| Divisão cronológica 70/15/15 por `Time` (`src/split.py`), índices salvos em `data/splits.npz` | Mesmo esquema de Zuberi et al. (2026). Índices fixos garantem que todos os modelos veem a mesma divisão. |
| Resultado: treino 199.364 (384 fraudes, 0,193%), validação 42.721 (56, 0,131%), teste 42.722 (52, 0,122%) | A taxa de fraude cai ao longo do tempo (*drift*). Com 52 fraudes no teste, os ICs do bootstrap serão largos: limitação a declarar. |
| `Time` bruto não é atributo; só a hora do dia | No protocolo temporal o teste sempre tem `Time` maior que o treino, então o modelo só extrapolaria. |
| RobustScaler em `Amount` ajustado só no treino | Evita vazamento por pré-processamento (Hayat e Magnier, 2025). |
| Limiar de decisão escolhido na validação, maximizando o MCC | O MCC é a métrica secundária da hipótese. O 0,5 padrão não faz sentido com 0,17% de positivos. |

## Scores de anomalia (`src/anomaly.py`)

| Decisão | Por quê |
|---|---|
| Isolation Forest (200 árvores) e autoencoder 30→16→8→16→30 (ReLU, Adam, 20 épocas, MSE), treinados só com legítimas do treino, entrada padronizada | Conforme a proposta. |
| Scores do **próprio treino** calculados por *cross-fitting* (5 blocos contíguos: cada bloco é pontuado por um detector ajustado nas legítimas dos outros) | Sem isso, as legítimas do treino teriam erro de reconstrução artificialmente baixo (o detector já as viu). O ensemble aprenderia uma relação que não vale na validação/teste. Validação e teste são pontuados pelo detector ajustado em todas as legítimas do treino. |
| **Desvio:** hiperparâmetros dos detectores fixos, sem Optuna | Prazo. Otimizar os detectores exigiria recalcular os scores (6 treinos de autoencoder) a cada trial. Declarar como limitação. |

## Ensemble e otimização (`src/models.py`, `src/tune.py`)

| Decisão | Por quê |
|---|---|
| Stacking implementado à mão (`StackingTemporal`) com TimeSeriesSplit de 3 blocos para as predições fora da amostra | O `StackingClassifier` do scikit-learn não aceita TimeSeriesSplit. Assim cada modelo base só vê o passado do bloco que prevê. 3 blocos em vez de 5 por custo. |
| Meta-modelo: regressão logística sobre o logit das probabilidades | Conforme a proposta. O logit deixa as entradas na escala da regressão. |
| Optuna (TPE, semente 42), TimeSeriesSplit 5 folds, objetivo AUPRC média, MedianPruner | Conforme a proposta. O pruner corta trials ruins após os primeiros folds. |
| Peso da classe fraude (`scale_pos_weight` / `class_weight`) otimizado entre 1 e neg/pos | Tratamento de desbalanceamento previsto na proposta. |
| **Desvio:** 25 trials e limite de 15 min por modelo | Prazo em CPU. |
| **Desvio:** espaço do Random Forest restrito (`max_samples=0.5`, `max_features ≤ 0,5`, profundidade ≤ 20) | Um trial com o espaço amplo passou de 5 min. |
| Otimização separada para a matriz com e sem scores | Ablação justa: cada variante recebe seus melhores hiperparâmetros. |
| Variante com SMOTE (`sampling_strategy=0.1`) só dentro dos blocos de treino, peso de classe = 1 e hiperparâmetros da variante com scores | Comparação prevista na proposta. Reusar hiperparâmetros evita mais uma otimização. |

## Baselines (`src/baselines.py`)

Todos são **reimplementações aproximadas** a partir dos artigos, no mesmo protocolo temporal e com o limiar escolhido na validação, como a proposta.

| Baseline | Implementação | Diferença em relação ao artigo |
|---|---|---|
| Khalid et al. (2024) | Soft voting: SVM (RBF), KNN (k=5), RF (100), Bagging (10), AdaBoost (100); SMOTE só no treino | **Legítimas subamostradas para 20× o nº de fraudes antes do SMOTE**: SVM e KNN não escalam para 200 mil linhas em CPU. Soft voting (o artigo não deixa claro) para ter probabilidades e AUPRC. |
| Shanaa e Abdallah (2025) | Fusão tardia ponderada de XGBoost, RF, autoencoder e Isolation Forest; BorderlineSMOTE só no treino; scores de anomalia normalizados pela distribuição das legítimas do treino; pesos escolhidos na validação (grade 0,1) | Os pesos exatos do XRAI não estão disponíveis; são calibrados na validação. Usa os mesmos detectores da proposta. |
| Zuberi et al. (2026) | SMOTE só no treino + soft voting de RF (200), XGBoost (300) e LightGBM (300) | Sem a seleção de atributos por SHAP e sem a análise de *drift* (PSI/KS/JS). Componentes do voting a conferir no artigo. |

## Cenário com vazamento (objetivo secundário)

Reproduz o protocolo criticado por Hayat e Magnier (2025): pré-processamento e balanceamento (subamostragem + SMOTE) **na base inteira**, depois divisão aleatória 80/20 estratificada, limiar 0,5. Feito com o voting de Khalid e com o XGBoost otimizado, e comparado com os mesmos modelos no protocolo temporal. Uma semente.

## Avaliação (`src/evaluate.py`)

| Decisão | Por quê |
|---|---|
| 5 sementes (42–46) por configuração; média ± desvio | Conforme a proposta. A semente muda os modelos, o autoencoder e o SMOTE. |
| Bootstrap pareado (1000 reamostragens): a cada reamostragem, diferença média entre sementes de AUPRC e MCC | Mesmas reamostragens para os dois modelos, como a proposta. Calcular a diferença por semente evita depender de uma semente só. |
| McNemar na semente 42 (exato quando há menos de 25 discordâncias) | Precisa de um par de vetores de predição; usamos a primeira semente. |
| Hipótese confirmada se o IC 95% da diferença não contém zero | Critério da proposta. |
| Otimização com 1 semente (42); só o treino final usa 5 | Prazo. |
