# Proposta de Projeto de Pesquisa — Machine Learning 2

> Versão em Markdown de [`Proposta de Projeto - ML2.pdf`](Proposta%20de%20Projeto%20-%20ML2.pdf). O projeto deve seguir esta proposta e o [enunciado](enunciado.md).

## 1. Informações Gerais

| | |
|---|---|
| **Título Provisório do Projeto** | Scores de anomalia não supervisionados como atributos para ensembles otimizados na detecção de fraude em cartão de crédito sob validação temporal |
| **Integrantes da Equipe** | 1. Henrique Valença Bouwman – Matrícula: 2025100250<br>2. João Pedro Lins Lacet Dias – Matrícula: 2025100527 |

## 2. Aderência à Ementa

- [x] **Métodos de Ensemble Learning:** o classificador principal será um ensemble heterogêneo com modelos de *boosting* (XGBoost e LightGBM) e *bagging* (Random Forest), combinados por *stacking* com um meta-modelo de regressão logística. Esse ensemble será comparado com o *voting* de Khalid et al. (2024) e com o *soft voting* de Zuberi et al. (2026).
- [x] **Aprendizado Não-Supervisionado:** um Isolation Forest e um autoencoder serão treinados somente com as transações legítimas do período de treino. O score de anomalia de cada um (comprimento médio de caminho e erro de reconstrução) entra como atributo novo na matriz usada pelo ensemble, ou seja, o não supervisionado é usado para gerar atributos (*feature augmentation*), e não apenas para dar a decisão final.
- [ ] Aprendizado Semi-Supervisionado: não será aplicado.
- [ ] Aprendizado por Transferência (Transfer Learning): não será aplicado.
- [x] **Otimização de Modelos de Machine Learning:** os hiperparâmetros dos modelos do ensemble e dos detectores de anomalia serão ajustados por otimização bayesiana (Optuna, amostrador TPE), usando validação cruzada temporal (*TimeSeriesSplit*) dentro do treino e AUPRC como função objetivo. O limiar de decisão também será otimizado no conjunto de validação, em vez de usar o 0,5 padrão.

## 3. Contextualização e Problema de Pesquisa

A fraude em cartão de crédito é um problema de classificação com desbalanceamento extremo: na base pública mais usada na área, a da Universidade Livre de Bruxelas (ULB), só 0,172% das transações são fraudes (Dal Pozzolo et al., 2015). Nesse cenário, um modelo que diz "legítima" para tudo já tem 99,8% de acurácia, então acurácia e até ROC-AUC dizem pouco sobre a utilidade real do modelo. Além disso, os dados são uma série temporal: o modelo é treinado com transações passadas e precisa funcionar nas futuras, quando o padrão das fraudes pode ter mudado.

O problema que motiva este projeto é metodológico. Uma parte relevante dos trabalhos recentes reporta resultados quase perfeitos (acurácia acima de 99,9% e F1 próximo de 100%) usando divisão aleatória e aplicando SMOTE ou *undersampling* na base inteira antes de separar treino e teste. Hayat e Magnier (2025) mostram que, com esse vazamento de dados (*data leakage*), até uma rede sem camada oculta passa de 93% de recall, ou seja, o número reflete o erro de protocolo e não a qualidade do modelo. Quando o protocolo é corrigido, com divisão cronológica e pré-processamento ajustado só no treino, os resultados caem para valores bem mais realistas, como o MCC de 0,806 obtido por Zuberi et al. (2026).

Ao mesmo tempo, abordagens híbridas que combinam detectores de anomalia não supervisionados com classificadores supervisionados vêm mostrando ganhos (Shanaa; Abdallah, 2025), mas foram avaliadas sem um protocolo temporal explícito e combinam os modelos só no nível da pontuação final. Ainda não está claro se esse ganho se mantém quando a avaliação é feita do jeito certo. Responder isso é relevante tanto para a comunidade científica, que precisa de comparações reprodutíveis, quanto para instituições financeiras, que precisam de modelos que funcionem em transações futuras e com uma taxa de falsos positivos aceitável.

## 4. Artigos de Referência (Baselines)

Os três artigos abaixo foram escolhidos por usarem a mesma base de dados (ULB/Kaggle), o que permite a comparação direta, e por representarem três momentos diferentes do problema: um ensemble com protocolo vazado, um modelo híbrido supervisionado + não supervisionado e um protocolo temporal sem vazamento.

| # | Título, Autores, Ano e Veículo (Conferência/Revista) | Qual é a principal contribuição do artigo? | Qual lacuna/limitação este artigo deixou? |
|---|---|---|---|
| 1 | KHALID, A. R.; OWOH, N.; UTHMANI, O.; ASHAWA, M.; OSAMOR, J.; ADEJOH, J. Enhancing Credit Card Fraud Detection: An Ensemble Machine Learning Approach. *Big Data and Cognitive Computing*, v. 8, n. 1, art. 6, 2024. DOI: [10.3390/bdcc8010006](https://doi.org/10.3390/bdcc8010006). | Propõe um ensemble por votação que combina SVM, KNN, Random Forest, Bagging e Boosting, testando *undersampling* e SMOTE para tratar o desbalanceamento. Também compara custo computacional (tempo e memória). Com SMOTE, reporta 99,96% de acurácia e precisão, recall e F1 de 100% no teste. | O balanceamento é aplicado na base inteira antes da divisão 80/20, o que coloca no teste amostras sintéticas geradas a partir de dados de treino (vazamento). A divisão não é temporal e a avaliação se apoia em métricas pouco informativas para 0,17% de positivos (acurácia, ROC-AUC). Não há uso de sinais não supervisionados nem otimização sistemática de hiperparâmetros. |
| 2 | SHANAA, M.; ABDALLAH, S. A Hybrid Anomaly Detection Framework Combining Supervised and Unsupervised Learning for Credit Card Fraud Detection. *F1000Research*, v. 14, art. 664, 2025. DOI: [10.12688/f1000research.166350.2](https://doi.org/10.12688/f1000research.166350.2). | Apresenta o framework XRAI, que combina autoencoder e Isolation Forest (não supervisionados) com XGBoost e Random Forest (supervisionados) por meio de uma pontuação ponderada. Aplica BorderlineSMOTE só no treino supervisionado. Reporta F1 de 0,941, MCC de 0,941 e ROC-AUC de 0,989 na classe fraude. | A estratégia de divisão treino/teste não é explicitada e não há validação temporal. A fusão é feita só no nível da pontuação final (fusão tardia), sem testar os scores de anomalia como atributos do classificador. Os autores reconhecem a dificuldade de calibrar os pesos e os limiares e não reportam AUPRC. |
| 3 | ZUBERI, N.; RAHMAN, M. M.; RASHID, S. U.; AHSAN, M. N.; RAHMAN, M. S.; MOLLAH, M. H. O. R. A robust machine learning framework for detecting temporal drift in financial fraud prevention. *Scientific Reports*, v. 16, art. 27776, 2026. DOI: [10.1038/s41598-026-58285-5](https://doi.org/10.1038/s41598-026-58285-5). | Define um protocolo rigoroso: divisão cronológica 70/15/15, pré-processamento, seleção de atributos por SHAP e *oversampling* ajustados só no treino, além de medir o *drift* com PSI, Kolmogorov–Smirnov e Jensen–Shannon. Compara estratégias de *oversampling* e modelos; o melhor MCC (0,806) e ROC-AUC (0,970) vêm de um *soft voting*. | Concentra a melhoria no balanceamento e na escolha de modelos, sem explorar sinais não supervisionados (scores de anomalia) como atributos. Por isso, o trabalho serve como o baseline "honesto": define o protocolo e os números realistas que a nossa proposta precisa superar. |

### 4.1 Revisão de Literatura

A literatura recente sobre detecção de fraude em cartão de crédito pode ser organizada em três linhas. A primeira, e mais numerosa, busca melhorar o desempenho com modelos mais complexos ou ensembles. Taha e Malebary (2020) usaram otimização bayesiana dos hiperparâmetros de um LightGBM, mostrando que o ajuste sistemático faz diferença em bases desbalanceadas. Bakhtiari, Nasiri e Vahidi (2023) combinaram modelos de *gradient boosting* (LightGBM e LiteMORT) por média ponderada na base IEEE-CIS e obtiveram ganhos sobre os modelos individuais. Khalid et al. (2024) seguem a mesma lógica com um ensemble por votação e chegam a métricas próximas de 100%. Essa linha mostra que ensembles de árvores são a escolha natural para dados tabulares, o que também é sustentado por Grinsztajn, Oyallon e Varoquaux (2022), que mostram que modelos baseados em árvores ainda superam redes profundas em dados tabulares de tamanho médio.

A segunda linha é crítica e trata da validade dos resultados. Hayat e Magnier (2025) revisam 20 trabalhos e mostram quatro problemas recorrentes: vazamento por pré-processamento antes da divisão, falta de detalhes que permitam reproduzir o experimento, ausência de validação temporal e foco em recall sem olhar a precisão. Kabane (2024) também discute como o momento do *resampling* afeta o desempenho do XGBoost nessa base, embora seja um *preprint* em que parte dos números com vazamento vem de outros estudos. Saito e Rehmsmeier (2015) já tinham mostrado que, em bases desbalanceadas, a curva Precisão–Recall (e a AUPRC) é mais informativa do que a curva ROC. Zuberi et al. (2026) colocam essas recomendações em prática com um protocolo cronológico e mostram que, feito o protocolo do jeito certo, os resultados ficam bem abaixo dos 99% comuns na literatura.

A terceira linha combina aprendizado supervisionado e não supervisionado. Detectores como o Isolation Forest (Liu; Ting; Zhou, 2008) e o autoencoder não precisam de rótulo e conseguem identificar transações fora do padrão, inclusive tipos de fraude que não aparecem no treino. Shanaa e Abdallah (2025) somam esses detectores a classificadores supervisionados e relatam ganhos, mas fazem a fusão só na pontuação final e sem divisão temporal explícita.

Juntando as três linhas, aparece uma lacuna clara: os trabalhos com protocolo rigoroso (Zuberi et al., 2026) não exploram sinais não supervisionados, e os trabalhos híbridos (Shanaa; Abdallah, 2025) não usam um protocolo temporal e sem vazamento. Este projeto ocupa esse espaço ao testar, sob o mesmo protocolo cronológico, se usar scores de anomalia como atributos de um ensemble otimizado traz um ganho real, e de quanto é esse ganho quando comparado com o que é reportado com protocolo vazado.

## 5. Proposta de Inovação e Metodologia Preliminar

**Proposta/Hipótese:** sob um protocolo temporal e sem vazamento, adicionar como atributos os scores de anomalia do Isolation Forest e do autoencoder (ajustados só com dados do treino) a um ensemble de *boosting* e *bagging* otimizado por busca bayesiana aumenta a AUPRC e o MCC no teste em relação (i) ao mesmo ensemble sem esses scores e (ii) às abordagens dos artigos de referência reproduzidas no mesmo protocolo. Como objetivo secundário, o grupo vai medir quanto as métricas são infladas quando se usa o protocolo dos baselines (divisão aleatória com SMOTE antes da divisão), reproduzindo esse cenário de forma controlada.

**Base de Dados (Dataset):** *Credit Card Fraud Detection* (ULB / Worldline), disponível publicamente no Kaggle ([mlg-ulb/creditcardfraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)). São 284.807 transações de cartões europeus feitas em dois dias de setembro de 2013, com 492 fraudes (0,172%). Tem 30 atributos: V1 a V28 (componentes de PCA, anonimizados), Time (segundos desde a primeira transação) e Amount (valor), além do rótulo Class. É a mesma base dos três baselines, o que permite a comparação direta. A divisão será cronológica pelo atributo Time em treino (70%), validação (15%) e teste (15%), no mesmo esquema de Zuberi et al. (2026).

**Técnicas/Algoritmos a serem utilizados:**

1. Pré-processamento com RobustScaler em Amount e atributo de hora do dia derivado de Time, ambos ajustados só no treino;
2. Isolation Forest e autoencoder (rede densa simétrica) treinados com as transações legítimas do treino, cujos scores viram atributos novos;
3. XGBoost, LightGBM e Random Forest combinados por *stacking* (meta-modelo: regressão logística), com o desbalanceamento tratado por peso de classe (*scale_pos_weight* / *class_weight*) e, como comparação, SMOTE aplicado só dentro dos folds de treino;
4. Otimização bayesiana com Optuna (TPE), com TimeSeriesSplit de 5 folds no treino e AUPRC como objetivo;
5. Ajuste do limiar de decisão na validação;
6. Reprodução dos três baselines no mesmo protocolo;
7. Ablação com e sem os scores de anomalia.

Implementação em Python com scikit-learn, XGBoost, LightGBM, PyTorch e Optuna, com código aberto no GitHub e sementes fixas.

**Métricas de Avaliação:** a métrica principal será a AUPRC (área sob a curva Precisão–Recall), por ser a mais adequada para 0,17% de positivos. Também serão reportados MCC, F1 e F2 da classe fraude, precisão, recall e ROC-AUC (essa última só para comparar com a literatura). O teste será usado uma única vez, no final. Para que a comparação seja estatisticamente fundamentada, cada configuração será rodada com 5 sementes, reportando média e desvio padrão. No teste, a diferença de AUPRC e de MCC entre a proposta e cada baseline será estimada por *bootstrap* pareado (as mesmas reamostragens para os dois modelos), com intervalo de confiança de 95%, e as predições serão comparadas pelo teste de McNemar. A hipótese será considerada confirmada se o intervalo da diferença não contiver zero.

A Figura 1 resume a arquitetura metodológica da solução.

```mermaid
flowchart TD
    A["Base Credit Card Fraud (ULB/Kaggle)<br>284.807 transações · 0,172% fraudes"] --> B["Divisão cronológica por Time<br>Treino 70% · Validação 15% · Teste 15%"]
    B --> C["Pré-processamento ajustado só no treino<br>RobustScaler(Amount) · hora do dia"]
    N["treinados apenas com<br>transações legítimas do treino"] -.- U
    subgraph U["Aprendizado não supervisionado"]
        AE["Autoencoder<br>(erro de reconstrução)"]
        IF["Isolation Forest"]
    end
    C --> AE
    C --> IF
    C --> M["Matriz aumentada<br>atributos originais + scores de anomalia"]
    AE --> M
    IF --> M
    O["Otimização bayesiana (Optuna/TPE)<br>TimeSeriesSplit no treino · objetivo AUPRC"]
    subgraph E["Ensemble learning"]
        XGB["XGBoost"]
        LGB["LightGBM"]
        RF["Random Forest"]
        S["Stacking<br>(meta-modelo: reg. logística)"]
        XGB --> S
        LGB --> S
        RF --> S
    end
    M --> XGB
    M --> LGB
    M --> RF
    O -.-> XGB
    O -.-> LGB
    O -.-> RF
    S --> T["Ajuste do limiar de decisão<br>na validação"]
    T --> F["Avaliação final no teste (uma vez)<br>AUPRC · MCC · F1/F2 · Precision · Recall · ROC-AUC<br>bootstrap pareado (IC 95%) · McNemar · 5 sementes"]
    BL["Baselines reproduzidos no mesmo protocolo<br>Khalid et al. (2024) · Shanaa & Abdallah (2025) · Zuberi et al. (2026)"] -. comparação .-> F
    AB["Ablação: com × sem scores de anomalia<br>protocolo temporal × split aleatório com SMOTE antes"] -.-> F
```

*Figura 1 – Arquitetura metodológica proposta. Fonte: elaborado pelo grupo.*

## 6. Cronograma de Execução

| Semana / Período | Macro/Tarefa | Responsável(is) |
|---|---|---|
| Semana 1 (06/10 – 19/10) | Revisão bibliográfica final, download e análise exploratória da base, implementação do protocolo de divisão cronológica e do pré-processamento sem vazamento. | Henrique e João Pedro |
| Semana 2 (20/10 – 02/11) | Reprodução dos baselines (Khalid et al., 2024; Shanaa e Abdallah, 2025; Zuberi et al., 2026) no protocolo temporal e no cenário com vazamento. | Henrique e João Pedro |
| Semana 3 (03/11 – 16/11) | Treino do Isolation Forest e do autoencoder, geração dos scores, montagem do ensemble com stacking e otimização com Optuna. Ablação com e sem scores. | Henrique e João Pedro |
| Semana 4 (17/11 – 24/11) | Avaliação final no teste, bootstrap pareado e teste de McNemar, tabelas e gráficos, escrita do artigo no template SBC e publicação do código no GitHub. | Henrique e João Pedro |

## 7. Registro Inicial de Uso de IA

Nesta fase de planejamento, a dupla usou o Claude (Anthropic), no modo Cowork do app de desktop, com acesso à pasta local da disciplina. O uso se concentrou em seis pontos, registrados abaixo com os prompts utilizados.

| Ferramenta | Prompt Utilizado | Como a resposta influenciou o planejamento? |
|---|---|---|
| Claude (Anthropic) – Cowork | **1. Identificação e seleção de temas:** “Preciso realizar a atividade referente à Proposta do Projeto. Analise os arquivos disponíveis na pasta, especialmente as diretrizes da atividade, o modelo de entrega e o plano de ensino. Com base nesses documentos, sugira possíveis temas de projeto que sejam viáveis de executar, considerando o prazo, a disponibilidade de datasets públicos, a possibilidade de reprodução dos experimentos e a relação com os conteúdos da disciplina.” | A IA analisou as diretrizes, o modelo de entrega e o plano de ensino e sugeriu três possibilidades de tema. A dupla avaliou as sugestões e descartou o tema relacionado à base da Neoenergia, pois o dataset não é público, o que dificultaria a reprodução do projeto. Entre as alternativas, foi selecionado o tema de detecção de fraude em cartões de crédito, por apresentar datasets públicos e possibilidade de desenvolvimento dentro do prazo disponível. |
| Claude (Anthropic) – Cowork | **2. Pesquisa e seleção de referências:** “Considerando o prazo reduzido para a entrega da Proposta do Projeto, pesquise artigos científicos recentes sobre detecção de fraude em cartões de crédito, priorizando trabalhos que utilizem datasets públicos e que possam servir como baseline para o nosso projeto. Resuma os principais métodos, datasets e resultados apresentados e indique quais trabalhos seriam mais adequados para utilizarmos como referência.” | A IA pesquisou e resumiu trabalhos científicos relacionados ao tema, permitindo identificar referências e abordagens que poderiam ser utilizadas como base para o projeto. A dupla analisou as sugestões e selecionou os trabalhos considerados mais adequados, incluindo os baselines de Khalid et al. (2024), Shanaa e Abdallah (2025) e Zuberi et al. (2026), além de artigos utilizados na revisão bibliográfica. |
| Claude (Anthropic) – Cowork | **3. Idealização da solução:** “Com base no problema de detecção de fraude em cartões de crédito, nos artigos selecionados e nos conteúdos da disciplina, ajude-nos a estruturar uma proposta de solução. Sugira quais etapas o projeto deve contemplar, quais técnicas e métodos de machine learning podem ser utilizados e quais tecnologias seriam adequadas para implementar e avaliar a solução. Considere a viabilidade de execução dentro do prazo disponível.” | A IA auxiliou a dupla na estruturação da proposta de solução, apresentando possibilidades de métodos, técnicas e tecnologias que poderiam ser utilizadas. As sugestões serviram como apoio para definir as principais etapas do projeto e direcionar as decisões técnicas, que posteriormente foram avaliadas e selecionadas pela dupla de acordo com a viabilidade e os objetivos definidos. |
| Claude (Anthropic) – Cowork | **4. Construção do fluxograma de arquitetura:** “Considerando a solução proposta para detecção de fraude em cartões de crédito, organize a arquitetura do projeto em um fluxograma. Indique a sequência das principais etapas, desde a entrada e preparação dos dados até o treinamento, avaliação e apresentação dos resultados. O fluxograma deve ser simples, claro e adequado para representar a arquitetura geral da solução.” | A IA ajudou a organizar visualmente a arquitetura da solução, estruturando o fluxo entre as etapas de aquisição e preparação dos dados, processamento, aplicação dos modelos, avaliação e apresentação dos resultados. A partir dessa sugestão, a dupla construiu e ajustou o fluxograma utilizado na documentação do projeto. |
| Claude (Anthropic) – Cowork | **5. Planejamento do cronograma:** “Com base na proposta de solução, nos métodos definidos, nas etapas necessárias para desenvolvimento e no prazo disponível, elabore um cronograma prático para execução do projeto. Divida as atividades em etapas, como preparação dos dados, pré-processamento, implementação dos modelos, experimentos, avaliação, análise dos resultados e documentação. Distribua as atividades de forma realista, considerando possíveis etapas de revisão e ajustes.” | A IA auxiliou na elaboração de um cronograma prático e organizado, permitindo dividir o projeto em etapas menores e estabelecer uma sequência lógica para sua execução. O cronograma sugerido foi adaptado pela dupla de acordo com o prazo disponível, servindo como referência para organizar o desenvolvimento, os experimentos, as análises e a documentação final. |
| Claude (Anthropic) – Cowork | **6. Revisão e correção da proposta:** “Revise o documento da Proposta do Projeto considerando as diretrizes da atividade e o plano de ensino. Identifique erros de escrita, trechos pouco claros, inconsistências, problemas de organização e possíveis informações que precisem ser corrigidas ou complementadas. Não reescreva o projeto nem altere seu conteúdo sem necessidade; apenas sugira correções e melhorias para que possamos revisar o documento.” | A IA foi utilizada como apoio na revisão e correção do documento produzido pela dupla. As sugestões ajudaram a identificar ajustes de redação, organização e coerência, além de pontos que precisavam ser verificados. A dupla analisou as sugestões, realizou as alterações pertinentes e conferiu as referências, as áreas da ementa, o cronograma e as demais informações antes da versão final. |

## Referências

- BAKHTIARI, S.; NASIRI, Z.; VAHIDI, J. Credit card fraud detection using ensemble data mining methods. *Multimedia Tools and Applications*, v. 82, n. 19, p. 29057–29075, 2023. DOI: 10.1007/s11042-023-14698-2.
- DAL POZZOLO, A.; CAELEN, O.; JOHNSON, R. A.; BONTEMPI, G. Calibrating probability with undersampling for unbalanced classification. In: *IEEE Symposium Series on Computational Intelligence (SSCI)*, 2015.
- GRINSZTAJN, L.; OYALLON, E.; VAROQUAUX, G. Why do tree-based models still outperform deep learning on typical tabular data? In: *Advances in Neural Information Processing Systems (NeurIPS) – Datasets and Benchmarks Track*, 2022.
- HAYAT, K.; MAGNIER, B. Data Leakage and Deceptive Performance: A Critical Examination of Credit Card Fraud Detection Methodologies. *Mathematics*, v. 13, n. 16, art. 2563, 2025. DOI: 10.3390/math13162563.
- KABANE, S. Impact of Sampling Techniques and Data Leakage on XGBoost Performance in Credit Card Fraud Detection. arXiv:2412.07437, 2024.
- KHALID, A. R. et al. Enhancing Credit Card Fraud Detection: An Ensemble Machine Learning Approach. *Big Data and Cognitive Computing*, v. 8, n. 1, art. 6, 2024. DOI: 10.3390/bdcc8010006.
- LIU, F. T.; TING, K. M.; ZHOU, Z.-H. Isolation Forest. In: *IEEE International Conference on Data Mining (ICDM)*, p. 413–422, 2008.
- SAITO, T.; REHMSMEIER, M. The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets. *PLoS ONE*, v. 10, n. 3, e0118432, 2015.
- SHANAA, M.; ABDALLAH, S. A Hybrid Anomaly Detection Framework Combining Supervised and Unsupervised Learning for Credit Card Fraud Detection. *F1000Research*, v. 14, art. 664, 2025. DOI: 10.12688/f1000research.166350.2.
- TAHA, A. A.; MALEBARY, S. J. An Intelligent Approach to Credit Card Fraud Detection Using an Optimized Light Gradient Boosting Machine. *IEEE Access*, v. 8, p. 25579–25587, 2020.
- ZUBERI, N. et al. A robust machine learning framework for detecting temporal drift in financial fraud prevention. *Scientific Reports*, v. 16, art. 27776, 2026. DOI: 10.1038/s41598-026-58285-5.
