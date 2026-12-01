# Projeto Final da Disciplina: Machine Learning 2

Este documento estabelece as diretrizes, etapas, requisitos mínimos e critérios de avaliação para o projeto final da disciplina.

## 1. Visão Geral do Projeto

O projeto final exige rigor metodológico da pesquisa científica com a aplicação prática dos algoritmos estudados ao longo do semestre. O objetivo central é a elaboração de um artigo científico completo que possa ser submetido à **Revista Eletrônica de Iniciação Científica em Computação da Sociedade Brasileira de Computação (SBC)**. O trabalho deve se basear na literatura atualizada e demonstrar domínio sobre os temas de aprendizado de máquina.

## 2. Requisitos Mínimos Obrigatórios

- **Aderência à Ementa:** O projeto deve abordar e aplicar obrigatoriamente, no mínimo, duas das seguintes áreas da ementa:
  - Métodos de Ensemble Learning
  - Aprendizado Não-Supervisionado
  - Aprendizado Semi-Supervisionado
  - Aprendizado por Transferência (Transfer Learning)
  - Otimização de Modelos de Machine Learning
- **Base de Literatura:** Os alunos devem selecionar entre 2 e 3 artigos científicos de referência recentes (2020 à 2026). O projeto deve partir desses artigos, propondo melhorias metodológicas, otimização de resultados ou a solução de um problema/lacuna ainda não discutido pelos autores originais.
- **Rigor Metodológico:** O projeto deve apresentar uma revisão de literatura e uma seção de metodologia de pesquisa detalhada e clara, permitindo a total reprodutibilidade do experimento (bases de dados, pré-processamento, configuração de hiperparâmetros e métricas de avaliação).
- **Formato de Submissão:** O trabalho final deve ser obrigatoriamente entregue na forma de um artigo científico redigido no template oficial da SBC, com código fonte aberto.
- **Declaração de Uso de IA:** É obrigatória a inclusão de um apêndice/anexo que contenha uma declaração explícita sobre o uso de Inteligência Artificial na concepção, codificação ou redação do projeto. O grupo deve documentar todos os prompts utilizados e justificar as decisões tomadas a partir das saídas geradas pela IA. **O descumprimento desta regra acarretará nota zero no projeto.**

## 3. Detalhamento das Etapas de Avaliação e Pontuação

A nota total do projeto é de **10,0 pontos**, distribuída nas categorias a seguir.

### Etapa 1: Planejamento e Ideação do Projeto (Valor: 4,0 pontos na AV1)

Nesta etapa, avalia-se a capacidade de formular um problema de pesquisa relevante e estruturar a base teórica do projeto. Os critérios avaliados incluem:

- **Escolha dos Artigos Base (0,5 pt):** Qualidade, relevância e atualidade dos 2 ou 3 artigos de referência escolhidos.
- **Revisão de Literatura (1,5 pts):** Profundidade e clareza da síntese crítica dos trabalhos relacionados e como eles se conectam ao problema proposto.
- **Proposta de Inovação/Melhoria (2,0 pts):** Clareza na definição da lacuna de pesquisa e na proposta de solução.

### Etapa 2: Solução Apresentada e Requisitos Mínimos (Valor: 4,0 pontos na AV2)

Avalia a execução técnica, a codificação, a análise quantitativa e a redação final do artigo. Os critérios são:

- **Implementação e Metodologia (1,5 pts):** Uso correto de pelo menos dois temas da ementa. Rigor técnico no treinamento, teste e validação dos modelos.
- **Resultados e Comparação (1,5 pts):** Qualidade da análise dos resultados, com tabelas e gráficos adequados. Comparação direta, justa e estatisticamente fundamentada com os resultados dos artigos de referência (baselines).
- **Formatação e Redação (1,0 pt):** Adequação estrita ao template da SBC, qualidade da escrita científica, clareza e estrutura lógica do texto.

### Etapa 3: Organização, Orientação e Clareza nas Decisões (Valor: 2,0 pontos na AV2)

Avalia a postura acadêmica e profissional da equipe ao longo do semestre de desenvolvimento do projeto:

- **Participação nas Orientações (1,0 pt):** Presença regular, pontualidade nas entregas parciais e engajamento durante as reuniões de orientação.
- **Clareza nas Tomadas de Decisão (1,0 pt):** Maturidade do grupo ao justificar escolhas de arquitetura, tratamento de dados e uso de bibliotecas de ML, demonstrando domínio do que está sendo implementado.

## 4. Resumo da Distribuição de Notas

| Categoria de Avaliação | Critérios e Entregáveis Avaliados | Pontuação Máxima |
|---|---|---|
| Planejamento e Ideação | Relevância do problema, revisão de literatura, fundamentação teórica e desenho experimental. | 4,0 pontos |
| Solução Apresentada | Implementação técnica, aplicação dos métodos da ementa, validação dos resultados e formatação SBC. | 4,0 pontos |
| Organização e Processo | Frequência nas orientações, cumprimento do cronograma e maturidade nas decisões técnicas. | 2,0 pontos |
| Declaração de IA | Histórico completo de prompts, ferramentas usadas e reflexão sobre saídas (Apêndice/Anexo). | **OBRIGATÓRIO (Pena de Nota Zero)** |
| **Nota Total** | | **10,0 pontos** |

## 5. Estrutura Obrigatória do Artigo Científico (Padrão SBC)

1. **Resumo e Abstract:** Visão geral do problema, metodologia e principais resultados obtidos.
2. **Introdução:** Contextualização do tema, motivação, definição do problema (baseado na lacuna dos artigos de referência) e objetivos do trabalho.
3. **Trabalhos Relacionados:** Discussão aprofundada dos artigos selecionados.
4. **Metodologia:** Detalhamento do pipeline de Machine Learning (Ensemble, Transfer Learning, Unsupervised, Semi-Supervised, Otimização). Deve garantir total reprodutibilidade.
5. **Resultados e Discussões:** Apresentação quantitativa e qualitativa dos resultados. Comparação com as abordagens baseline.
6. **Conclusão e Trabalhos Futuros:** Fechamento apontando se a hipótese foi validada, limitações encontradas e sugestões para continuidade.
7. **Referências Bibliográficas:** Formatação padronizada.
8. **Anexo (No GitHub) — Declaração de Uso de Inteligência Artificial:** Registro completo (tabelado ou em texto estruturado) dos prompts usados, respostas obtidas e como isso afetou o desenvolvimento do código e do texto.
