# Declaração de Uso de Inteligência Artificial

Anexo obrigatório do projeto (ver [enunciado](enunciado.md), seção 2). Registra todos os prompts usados, as respostas obtidas e como afetaram o código e o texto.

O registro da fase de planejamento (prompts 1 a 6, Claude no modo Cowork) está na seção 7 da [proposta](proposta.md#7-registro-inicial-de-uso-de-ia).

## Fase de execução

| # | Data | Ferramenta | Prompt utilizado | Como a resposta influenciou o projeto? |
|---|---|---|---|---|
| 7 | 01/12/2026 | Claude Code (Anthropic), extensão do VS Code | “cria pra mim um repositorio do artigo cientifico de Machine learning 2, privado, vou compartilhar com o henrique bouwman” | Criação deste repositório privado no GitHub. |
| 8 | 01/12/2026 | Claude Code (Anthropic) | “ja coloqe a seguinte documentaçao, transformando em markdown(obs: a parte 4 eh uma tabela): [texto do enunciado]” | Conversão do enunciado para [`enunciado.md`](enunciado.md). |
| 9 | 01/12/2026 | Claude Code (Anthropic) | “Adicione esta documentação, essa eh a proposta do projeto e temos que seguir ele e o enunciado” / “adicione ao repo em markdown” | Conversão da proposta (PDF) para [`proposta.md`](proposta.md). A Figura 1 foi redesenhada em Mermaid. |
| 10 | 01/12/2026 | Claude Code (Anthropic) | “como começar a fazer esse projeto e artigo cientifico?” | A IA sugeriu a ordem de execução (protocolo e baselines antes da proposta), a estrutura de pastas e a divisão de trabalho. A dupla adotou o plano registrado em [`plano.md`](plano.md). |
| 11 | 01/12/2026 | Claude Code (Anthropic) | “beleza, coloque esse passo a passo no repo, tambem crie o esqueleto do repositorio” | Criação de `docs/plano.md`, da estrutura `src/`, `tests/`, `notebooks/`, `artigo/`, de `requirements.txt` e da implementação e teste de `src/split.py` (divisão cronológica 70/15/15). |
| 12 | 01/12/2026 | Claude Code (Anthropic) | “uma pergunta: eh possivel terminar ainda hoje?” | A IA estimou o tempo e propôs cortes de escopo (menos trials no Optuna, subamostragem no baseline de Khalid). A dupla aceitou os cortes, registrados em [`decisoes.md`](decisoes.md). |
| 13 | 01/12/2026 | Claude Code (Anthropic) | “pode começar, kaggle ta configurado e nao tem GPU” | A IA implementou o pipeline (`src/`): scores de anomalia com cross-fitting, stacking temporal, Optuna, baselines, avaliação com bootstrap e McNemar, e o rascunho do artigo em `artigo/main.tex`. As decisões e desvios estão em [`decisoes.md`](decisoes.md) e precisam ser revisadas e defendidas pela dupla. |
| 14 | 01/12/2026 | Claude Code (Anthropic) | “se eu precisar sair antes, tem como fazer uma skill no repositorio ou uma documentação pra eu mandar o claude continuar no pc de casa?” | Criação do `CLAUDE.md` com o estado do projeto e as instruções para continuar em outra máquina. |
| 15 | 01/12/2026 | Claude Code (Anthropic) | “suba tudo para o github, vou continuar de casa” / “continue rodando, quando terminar, suba tudo pro github” | A IA concluiu a execução dos experimentos, corrigiu um erro no relatório (a média da proposta incluía as sementes da variante com SMOTE) e publicou os resultados em `results/`. |
| 16 | 01/12/2026 | Claude Code (Anthropic) | “ja terminou tudo?” | Verificação do estado do repositório; nenhuma mudança no projeto. |
| 17 | 01/12/2026 | Claude Code (Anthropic) | “pode fechar o artigo agora” | A IA preencheu Resumo, Abstract, tabelas, discussão e conclusão de `artigo/main.tex` com os números de `results/resultados.md`. A interpretação dos resultados (redundância dos scores com os componentes PCA, instabilidade do limiar com SMOTE) é hipótese da IA e precisa ser revisada pela dupla. |

<!-- Adicionar uma linha por prompt. Na última coluna, justificar o que foi aceito, alterado ou descartado. -->
