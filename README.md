# Previsão da intenção de compra em comércio eletrônico

Trabalho final de Inteligência Computacional (UFPA, Campus Castanhal), modalidade A: evolução do
Trabalho 1 (classificação).

Prevê se uma sessão de uma loja virtual termina em compra, comparando **Regressão Logística**,
**Random Forest** e **Perceptron Multicamadas (MLP)**. Em relação ao Trabalho 1, que usou busca em grade
e uma única divisão 80/20:

- inclui o **MLP** como terceiro classificador;
- ajusta os hiperparâmetros dos três modelos com um **Algoritmo Genético** próprio ([`ag.py`](ag.py));
- avalia por **validação cruzada aninhada estratificada** (5 partições externas × 3 internas),
  relatando média e desvio padrão;
- usa peso balanceado por classe nos três modelos (15,6% das sessões têm compra).

## Resultados

Média ± desvio padrão nas 5 partições externas (12.205 sessões):

| Modelo | Precisão | Revocação | F1 | AUC | F1 sem PageValues |
|---|---|---|---|---|---|
| Referência ("não comprou") | — | 0,000 | 0,000 | 0,500 | — |
| Regressão Logística | 0,577 ± 0,015 | 0,791 ± 0,022 | 0,667 ± 0,016 | 0,916 ± 0,007 | 0,392 |
| Random Forest | **0,616 ± 0,018** | 0,754 ± 0,023 | **0,678 ± 0,013** | **0,931 ± 0,008** | 0,386 |
| MLP | 0,544 ± 0,029 | **0,820 ± 0,022** | 0,653 ± 0,022 | 0,920 ± 0,007 | 0,403 |

A Random Forest teve o maior F1 em 4 das 5 partições; o MLP, o menor em todas. Os três modelos dependem
quase só de PageValues. Detalhes em [`resultados/resumo.txt`](resultados/resumo.txt) e no artigo.

## Dados

[Online Shoppers Purchasing Intention Dataset](https://archive.ics.uci.edu/dataset/468) (UCI Machine
Learning Repository, licença CC BY 4.0), de Sakar et al. (2019), *Neural Computing and Applications*
31, 6893–6908. Cópia em [`dados/online_shoppers_intention.csv`](dados/online_shoppers_intention.csv):
12.330 sessões, das quais 125 duplicadas são removidas no início do experimento.

## Arquivos

| Arquivo | O que faz |
|---|---|
| `ag.py` | Algoritmo Genético (codificação real, torneio, BLX-α, mutação gaussiana, elitismo) |
| `experimento.py` | Validação cruzada aninhada com os 3 modelos, McNemar, ablação sem PageValues e figuras |
| `resultados/` | Métricas por partição, hiperparâmetros escolhidos, histórico do AG e previsões fora do treino |
| `comparar_buscas.py` | Compara o AG com a busca aleatória de mesmo orçamento (`resultados_busca_aleatoria/`) |
| `figuras_artigo.py` | Figuras do artigo (vírgula decimal) a partir dos resultados salvos |
| `figuras/` | Convergência do AG, F1 por partição e curvas ROC |
| `artigo/` | Artigo no modelo da SBC (LaTeX e Word) e o gerador do `.docx` |

## Como reproduzir

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

.venv/bin/python ag.py                     # autoteste do AG (função esfera)
.venv/bin/python experimento.py --rapido   # teste rápido: amostra e AG pequenos (~15 s)
.venv/bin/python experimento.py            # execução completa (~25 min com 8 processos)
.venv/bin/python experimento.py --busca-aleatoria   # referência: busca aleatória (~25 min)
.venv/bin/python comparar_buscas.py        # AG x busca aleatória
```

Todas as sementes são fixas (42). O número de avaliações do AG em paralelo é `N_JOBS` em `experimento.py`.

## Autores

Arthur Maciel, Arthur Azevedo e Ruan Pablo
