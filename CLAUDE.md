# Projeto: artigo científico de Machine Learning 2

Dupla: Henrique Valença Bouwman e João Pedro Lins Lacet Dias (CESAR School). Artigo no template SBC sobre detecção de fraude em cartão de crédito.

## Leia antes de qualquer coisa

- `docs/enunciado.md`: regras da disciplina e critérios de nota.
- `docs/proposta.md`: proposta aprovada. **O projeto tem que seguir a proposta e o enunciado.**
- `docs/decisoes.md`: decisões de implementação e desvios da proposta, com o porquê.
- `docs/plano.md`: passo a passo geral.

## Regras que não podem ser quebradas

1. **Declaração de uso de IA é obrigatória (nota zero se faltar).** Todo prompt dado ao Claude nesta sessão deve virar uma linha em `docs/declaracao-ia.md`, com o texto do prompt e como a resposta influenciou o projeto. Faça isso antes do commit final.
2. **O conjunto de teste é usado uma vez só.** Não reajuste hiperparâmetros, limiares ou modelos olhando o resultado do teste. Se a hipótese não se confirmar, isso é resultado e vai para o artigo como está.
3. Não mude o protocolo (divisão cronológica 70/15/15 em `data/splits.npz`, pré-processamento só no treino). Qualquer desvio novo vai para `docs/decisoes.md`.
4. Rode uma coisa pesada de cada vez: processos paralelos disputam a CPU e o LightGBM fica até 100x mais lento.

## Estado em 01/12/2026, 17h

- Otimização (Optuna) concluída: `results/params.json`.
- Etapa final em andamento: 6 configurações × 5 sementes (42–46). Predições salvas em `results/preds/<config>_s<semente>.npz`. Cada semente leva ~23 min em CPU de 12 núcleos.
- Depois da etapa final, roda sozinho o cenário com vazamento (`results/vazamento.json`).
- O PC do laboratório faz commit e push de `results/` a cada 10 min enquanto roda. Rode `git pull` para ver o estado mais recente.
- Prévia (semente 42): todos os modelos entre 0,75 e 0,77 de AUPRC no teste. A proposta não superou os baselines; a hipótese provavelmente não se confirma.

## Como continuar em outra máquina

```bash
git pull
uv venv .venv && uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/kaggle datasets download mlg-ulb/creditcardfraud -p data --unzip
.venv/bin/python -m src.split data/creditcard.csv      # determinístico: gera a mesma divisão
.venv/bin/python -m pytest -q tests
```

Depois, conforme o que já existir em `results/`:

1. **Faltam predições** (menos de 30 arquivos `.npz` em `results/preds/`, sem contar `y_teste.npy`): só rode isto se o PC do laboratório **não** estiver mais rodando, para não duplicar trabalho:
   `.venv/bin/python -u -m src.run final --seeds 5 > results/log_final.txt 2>&1`
   A etapa pula o que já existe e retoma de onde parou. Sem tempo, `--seeds 3` é aceitável, desde que declarado em `docs/decisoes.md` e no artigo.
2. **Gerar tabelas e figura:** `.venv/bin/python -m src.run report` produz `results/resultados.md`, os CSVs e `results/curvas_pr.png`.
3. **Fechar o artigo** (`artigo/main.tex`):
   - Substituir todos os `\todo{...}` pelos números de `results/resultados.md` (tabelas de métricas, comparações e vazamento) e escrever a discussão.
   - Copiar `results/curvas_pr.png` para `artigo/figuras/`.
   - Preencher Resumo, Abstract e Conclusão com o resultado real: hipótese confirmada ou não (critério: IC 95% do bootstrap não contém zero) e quanto o vazamento infla as métricas.
   - Compilar no Overleaf com o template "SBC Conferences" (traz `sbc-template.sty` e `sbc.bst`).
4. **Atualizar `docs/declaracao-ia.md`** com os prompts da sessão e fazer commit e push.

## Git

Repo privado `jplacet1/artigo-machine-learning-2`. Push por HTTPS com a conta jplacet1. Mensagens de commit em português, no formato `tipo: descrição`.
