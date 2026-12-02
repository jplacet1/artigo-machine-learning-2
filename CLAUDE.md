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

## Estado em 02/12/2026: rodada 2 concluída, artigo atualizado

- **A dupla decidiu refazer os experimentos sem os cortes da rodada 1**, para seguir a proposta à risca. A configuração foi fixada antes de rodar, em `docs/decisoes.md` (seção "Rodada 2"). O resultado da rodada 2 é o principal do artigo.
- Rodada 2 terminou (`results/`, 30 arquivos em `results/preds/`). **A hipótese de novo não se confirmou:** proposta AUPRC 0,763 ± 0,004 e MCC 0,797 ± 0,028; contra a ablação, ΔAUPRC −0,005 [−0,014; +0,004] e ΔMCC −0,005 [−0,026; +0,015]. Shanaa e Abdallah é o melhor (AUPRC 0,778, MCC 0,841) e supera a proposta em MCC (−0,045 [−0,076; −0,021], McNemar p=0,006). Zuberi reimplementado: MCC 0,793 (artigo: 0,806). Vazamento (5 sementes): XGBoost 0,771/0,808 no temporal contra 1,000/1,000 vazado.
- `artigo/main.tex` já tem os números da rodada 2 e cita a rodada 1. Falta: a dupla revisar o texto e compilar no Overleaf (o TinyTeX local não tem o template SBC nem o `babel-portuges`); commit e push dos resultados.
- **Rodada 1** (abaixo) fica em `results/rodada1/`.
- Resultado da rodada 1: **a hipótese não se confirmou.** Proposta: AUPRC 0,761 ± 0,003 e MCC 0,819 ± 0,012. Diferença para a ablação sem scores: ΔAUPRC −0,003 [−0,010; +0,002], ΔMCC +0,001 [−0,008; +0,012], ambos com IC contendo zero. O melhor modelo foi o baseline de Shanaa e Abdallah (AUPRC 0,777, MCC 0,844); a proposta ficou significativamente abaixo dele em MCC. A proposta é significativamente melhor que a própria variante com SMOTE em MCC (+0,057).
- Vazamento: com divisão aleatória e SMOTE antes, Khalid chega a AUPRC 1,000 e MCC 0,985, e o XGBoost a AUPRC 1,000 e MCC 1,000. No protocolo temporal, o mesmo XGBoost tem AUPRC 0,766 e MCC 0,799. Esse contraste é o achado mais forte do trabalho.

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

1. **Faltam predições** (menos de 30 arquivos `.npz` em `results/preds/`):
   `.venv/bin/python -u -m src.run final --seeds 5 >> results/log_final.txt 2>&1`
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
