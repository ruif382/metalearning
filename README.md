# llm-geo-metalearning

Sistema de **meta-aprendizagem** que recomenda, para cada tarefa de qualidade de dados
geoespaciais, qual **LLM local** tende a detectar melhor os registros defeituosos sob as
dimensões da norma **ISO 19157**. Mais do que um recomendador, o trabalho é um **estudo
comparativo** dos fatores que governam esse metamodelo: a **formulação** da recomendação
(A1/A2), o **algoritmo** (KNN/RF) e a **categoria de meta-features** (genéricas,
geoespaciais/qualidade, dificuldade).

## Pergunta de pesquisa

Qual o efeito de cada categoria de meta-features, em particular dos descritores específicos
do domínio (geoespaciais/qualidade) frente aos genéricos, sobre a qualidade da recomendação?

**Achado principal:** sob generalização a um dataset-pai não visto (leave-one-parent-out), as
**features geoespaciais são as que melhor generalizam**. Os landmarkers de dificuldade, apesar
de dominarem a importância de impureza, transferem mal para um dataset novo (possível vazamento
de grupo, já que são computados sobre a geometria compartilhada entre as dimensões de um pai).

## Dados

35 tarefas = **7 datasets-pai × 5 dimensões ISO 19157**, nomeadas
`<dataset_pai>_<dimensão>` (ex.: `osm_delaware_positional_accuracy`). O alvo de nível base é a
máscara de registros defeituosos; o desempenho de cada LLM (`gemma2:9b`, `llama3.1:8b`,
`qwen2.5:7b`) é o F1 nessa detecção. A matriz de desempenho vem do `vendor/llm-comparison`
(nível base) e é carregada via `src/sources.py`.

## Estrutura

| Caminho | Conteúdo |
|---|---|
| `notebook.ipynb` | Pipeline completo: meta-features, baselines, abordagens A1/A2, comparação das 16 combinações, importância e leave-one-parent-out |
| `src/sources.py` | Seleciona a matriz de desempenho a carregar |
| `dataset/` | Caches: `meta_dataset.csv`, `meta_features_geo.csv`, `meta_features_extra.csv`, `llm_performances.csv` |
| `report/` | Artigo SBC (`relatorio.pdf`) e slides (`slides.pdf`) com fontes LaTeX |
| `vendor/llm-comparison/` | Pipeline de nível base que gera a matriz de F1 dos LLMs |
| `docs/` | Documentos de referência (landmarkers, melhorias do metamodelo, etc.) |
| `results/` | Saídas de avaliação (`meta_eval.csv`, `src_per_task.csv`) |

## Como rodar

```bash
# ambiente: pymfe 0.4.4, scikit-learn 1.8.0, scipy 1.17.1 (Python 3.13)
pip install -r requirements.txt

# pipeline completo (caches presentes; ~17 min)
jupyter nbconvert --to notebook --execute --inplace notebook.ipynb \
    --ExecutePreprocessor.timeout=500
```

Os caches em `dataset/` evitam re-extrair as meta-features e re-rodar os LLMs. Para forçar a
re-extração, há flags `FORCE_REEXTRACT*` nas células dos Passos 2 (pymfe), 3b (geoespaciais) e
3c (dificuldade).

## Protocolo e métricas

- **Avaliação:** Leave One Out (n=35), com pré-processamento ajustado por partição (sem vazamento).
- **Validação por grupo:** leave-one-parent-out (7 folds) para medir a generalização a um
  dataset-pai não visto.
- **Métricas:** LA@1 e LA@1 quasi-linear (acerto da recomendação), F1 base (efeito real da
  recomendação) e correlação de ranking de Spearman (qualidade do ranking completo).

## Categorias de meta-features

1. **Genéricas** (pymfe: general/statistical/info-theory/clustering): descrevem a tabela de atributos.
2. **Geoespaciais e de qualidade**: densidade espacial, Moran's I dos defeitos, taxa de poluição,
   entropia da máscara, complexidade da geometria.
3. **Dificuldade / landmarkers**: F1 de classificadores baratos detectando o defeito, mais medidas
   de detectabilidade (ver `docs/landmarkers_dificuldade.md`).

## Relatório

O artigo completo (modelo SBC) está em `report/relatorio.pdf` e os slides em `report/slides.pdf`.
Os fontes LaTeX e as figuras ficam em `report/` (pasta ignorada pelo git; compilável com
`tectonic relatorio.tex`).

## Limites conhecidos

Com n=35 e LOO, o erro-padrão das métricas é ≈ 0,08, então diferenças de uma ou duas tarefas não
são conclusivas. O teto observado de LA@1 quasi-linear (~0,66) é um limite de **dados**, não de
modelagem; a alavanca estrutural é gerar mais meta-instâncias.
