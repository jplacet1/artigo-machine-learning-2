# artigo-machine-learning-2
Artigo científico - Machine Learning 2

**Tema:** Scores de anomalia não supervisionados como atributos para ensembles otimizados na detecção de fraude em cartão de crédito sob validação temporal.

O projeto segue dois documentos:

- [Enunciado do projeto](docs/enunciado.md)
- [Proposta do projeto](docs/proposta.md) ([PDF original](docs/Proposta%20de%20Projeto%20-%20ML2.pdf))
- [Plano de execução](docs/plano.md)
- [Decisões técnicas e desvios](docs/decisoes.md)
- [Como continuar (para o Claude Code)](CLAUDE.md)
- [Declaração de uso de IA](docs/declaracao-ia.md) (obrigatória: atualizar a cada uso)

## Estrutura

```
data/        base do Kaggle e splits.npz (não versionados)
src/         código: split, features, anomaly, models, tune, baselines, evaluate
tests/       testes (pytest)
notebooks/   análise exploratória
artigo/      LaTeX no template SBC
docs/        enunciado, proposta, plano, declaração de IA
```

## Início rápido

```bash
pip install -r requirements.txt
kaggle datasets download mlg-ulb/creditcardfraud -p data --unzip
python -m src.split data/creditcard.csv
pytest -q
```
