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

## Rodada 2 (registrada em 01/12/2026, antes de rodar)

A rodada 1 tinha cortes por prazo (listados acima como **Desvio**). A dupla decidiu refazer os experimentos para seguir a proposta sem esses cortes. O motivo é cumprir a proposta, não melhorar os números: o teste da rodada 1 já tinha sido visto, e a hipótese não se confirmou. Por isso:

- a configuração abaixo foi fixada **antes** de rodar, e o resultado da rodada 2 é o resultado principal do artigo, seja ele melhor ou pior;
- os resultados da rodada 1 ficam em `results/rodada1/`, e o artigo cita que ela existiu e o que mudou;
- a divisão é a mesma (o vetor de rótulos do teste é idêntico ao da rodada 1).

| Mudança | Rodada 1 | Rodada 2 | Por quê |
|---|---|---|---|
| Otimização dos detectores | Hiperparâmetros fixos | Optuna (TPE, 100 trials), TimeSeriesSplit de 5 folds no treino. Objetivo: AUPRC do próprio score de anomalia (detector ajustado nas legítimas do passado e avaliado como detector de fraude no bloco seguinte). Isolation Forest e autoencoder otimizados separadamente | A proposta pede a otimização dos detectores. Otimizar pelo próprio score custa ~30 s por trial; otimizar pela AUPRC do ensemble custaria ~10× mais. |
| Espaço dos detectores | — | IF: n_estimators 100–500, max_samples 64–4096, max_features 0,5–1. AE: camadas d→h1→h2→h1→d com h1 12–28, h2 2–10, 10–50 épocas, lr 1e-4–1e-2 | Mantém a rede densa simétrica da proposta. |
| Trials do ensemble | 25, com limite de 15 min por modelo (o LightGBM parou em 13) | 100, sem limite de tempo | A proposta não fixa número; 100 sem corte por tempo deixa todos os modelos com a mesma busca. |
| Blocos internos do stacking | 3 | 5 | Mesmo número de folds do TimeSeriesSplit da otimização. |
| Khalid et al. (2024), protocolo temporal | Legítimas subamostradas (20× as fraudes) antes do SMOTE | SMOTE no treino inteiro, sem subamostragem (~398 mil linhas; ~1 h por semente) | Fiel ao melhor resultado relatado pelo artigo (SMOTE). |
| Cenário com vazamento | 1 semente | 5 sementes (42–46), média ± desvio | A proposta pede 5 sementes por configuração. O Khalid vazado mantém a subamostragem (variante com undersampling que o próprio artigo testa); sem ela seriam ~8 h a mais. Por isso o contraste vazado × temporal mais limpo é o do XGBoost. |
| Zuberi et al. (2026) | Soft voting de RF, XGBoost e LightGBM com SMOTE, sem seleção por SHAP e sem análise de drift | Reproduz o E1 Soft Voting do artigo (melhor MCC, 0,806): 33 atributos (V1–V28, Time, Amount, seno e cosseno da hora inteira, log(1+Amount)); StandardScaler; os 15 atributos de maior média \|SHAP\| no treino; SMOTE 1:1; soft voting de regressão logística L2 (C=0,001), MLP 64-32 (α=0,01, lr=0,005), MLP 128-64-32 (α=1e-4, lr=0,001), XGBoost (200 árvores, profundidade 6, lr 0,1) e LightGBM (100 árvores, profundidade 6, lr 0,1). Tudo ajustado só no treino (`src/baselines.py`) | Fidelidade ao baseline, a partir do texto do artigo (Seções de metodologia e Tabela 2). |
| Análise de drift | Não havia | PSI (10 decis do treino, ε=1e-4), KS de duas amostras com Bonferroni (α=0,05/15) e Jensen–Shannon (nats) nos 15 atributos SHAP, treino→validação e treino→teste, e teste z de duas proporções da prevalência (`src/drift.py`, `results/drift.csv`) | Mesmo protocolo de Zuberi et al. (2026). Não usa nenhum modelo, só as distribuições. |

Diferenças que restam no Zuberi, porque o artigo não especifica ou porque mantemos o protocolo comum: (1) o *surrogate* de gradient boosting da seleção SHAP é um XGBoost com os hiperparâmetros da Tabela 2 do artigo, já que os dele não são informados; (2) as MLPs usam o *early stopping* do scikit-learn, com 10% do treino reamostrado como validação interna, porque o artigo diz só "early stopping on validation loss"; (3) o limiar é escolhido na validação pelo MCC, como em todos os modelos deste trabalho, e não pelo F2 como no artigo.

Continuam iguais: espaço de busca dos modelos de árvore (o do Random Forest limitado a `max_samples=0.5` e `max_features ≤ 0,5`; a proposta não fixa o espaço), otimização com a semente 42 e treino final com 5 sementes, limiar escolhido na validação pelo MCC.

**Ambiente:** Windows 11, Ryzen 5 5600X (12 threads), 16 GB, sem GPU utilizável (Radeon RX 6600: XGBoost e PyTorch só aceleram em CUDA, e o LightGBM instalado não tem suporte a GPU). Tempos medidos só com dados de treino: detector completo 9 s; trial de 5 folds com os parâmetros da rodada 1: XGBoost 9 s, LightGBM 5 s, Random Forest 47 s.

## Revisão do artigo (02/12/2026)

Nenhum experimento foi refeito e nenhum número das tabelas principais mudou.

| Decisão | Por quê |
|---|---|
| Artigo migrado do template SBC Conferences para o SBC Reviews 2025 (`artigo/sbcreviews-2025.cls`), com Resultados e Discussão em seções separadas | É o template indicado pelo professor (`Template_SBC_Reviews_2025`). |
| `src/posthoc.py` (saída em `results/posthoc.md`): limiares da validação e falsos positivos por semente, McNemar em todas as sementes (valores nominais, exploratórios) e IC de ΔAUPRC e ΔMCC com Bonferroni para a família de dez comparações | Usa só as predições salvas e os limiares da validação. A dupla descartou a comparação com o limiar ideal no teste, que usaria os rótulos do teste para ajustar o limiar; a sensibilidade ao limiar entra no artigo como limitação. |
| Texto do vazamento: o XGBoost vazado tem MCC e precisão de 0,9994 a 0,9997 (não 1,000), e a diferença para o protocolo temporal mistura vazamento, prevalência do teste (cerca de 50% contra 0,12%) e divisão aleatória | O experimento não separa os três fatores; o artigo passa a dizer isso. |
| Removida a frase que atribuía a vantagem de Shanaa e Abdallah à fusão tardia dos scores | Os pesos da fusão não são salvos por `baselines.shanaa`, então a afirmação não pode ser verificada. |
| `arquitetura.png`: retirado o texto "(uma vez)" da caixa de avaliação final | O teste foi usado nas duas rodadas. |
| Conferido o artigo de Zuberi et al. (Tabelas 1 e 9, em nature.com): o top-15 original é V14, V4, V8, V12, Amount_log, Hour_sin, V10, V19, V13, V3, V25, V17, V28, V24 e V23, sem `Time` | A nossa seleção coincide em 10 de 15 e inclui `Time`, que é artefato da reimplementação (surrogate não especificado no artigo). O artigo passou a dizer isso e a registrar que os valores de drift deles (PSI 0,26 em Hour_sin, 0,08 em V3) são bem menores que os nossos, sem causa identificada. A seleção não foi alterada, para não ajustar o baseline depois de ver o teste. |
