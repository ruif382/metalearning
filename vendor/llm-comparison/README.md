# Comparação de LLMs em Qualidade de Dados Geoespaciais

> Dependência **vendorizada** do projeto `llm-geo-metalearning`. Este pacote produz o
> **nível base** do estudo: a matriz de desempenho (F1) de LLMs locais detectando
> registros defeituosos em dados geoespaciais. Essa matriz é o alvo que o metamodelo do
> projeto-pai aprende a prever.

Matriz completa: **5 LLMs locais × 5 datasets vetoriais × 5 dimensões de qualidade ISO 19157**.

Para cada célula (modelo, dataset, dimensão):
1. Amostra N feições do dataset de referência;
2. Polui-as de forma determinística para aquela dimensão (gerando uma máscara de defeito *ground-truth*);
3. Pede ao LLM, em lotes, que sinalize cada feição;
4. Calcula precisão / recall / F1 / acurácia de subtipo / latência.

## Eixos da matriz

| Eixo | Membros |
|---|---|
| **Modelos** (Ollama) | `llama3.1:8b`, `qwen2.5:7b`, `mistral-nemo:12b`, `gemma2:9b`, `phi3.5:3.8b` |
| **Datasets** (vetoriais) | `osm_portugal`, `natural_earth`, `nyc_taxi`, `ais`, `geonames` |
| **Dimensões** (ISO 19157) | `completeness`, `logical_consistency`, `positional_accuracy`, `temporal_quality`, `thematic_accuracy` |

## Instalação

```bash
# 1. Instalar o Ollama
brew install ollama
ollama serve &           # manter rodando

# 2. Baixar os cinco modelos (~24 GB no total)
for m in llama3.1:8b qwen2.5:7b mistral-nemo:12b gemma2:9b phi3.5:3.8b; do ollama pull $m; done

# 3. Dependências Python
pip install -r requirements.txt

# 4. Baixar os datasets (os que falharem caem em amostras sintéticas)
python download_data.py
```

## Execução

```bash
# Teste rápido: um modelo, um dataset, uma dimensão, 30 feições
python run_experiment.py --models phi3.5:3.8b --datasets natural_earth \
    --dimensions completeness --sample-size 30

# Conferir Ollama + modelos sem rodar
python run_experiment.py --check

# Matriz completa (125 células, retomável)
python run_experiment.py
```

Saída: `results/matrix.csv` + `results/report.md`. Re-execuções pulam células em cache;
use `--force` para refazer.

### Agregação para meta-aprendizagem

`aggregate_metalearning.py` consolida as execuções em `results/matrix-metalearning.csv`,
que é exatamente a matriz consumida pelo `notebook.ipynb` do projeto-pai (carregada via
`src/sources.py`, fonte `"metalearning"`). Os *bundles* sintéticos em `data/synthetic`
também são lidos diretamente pelo notebook para extrair as meta-features geoespaciais e de
dificuldade.

## Estrutura

```
llm-comparison/
├── config.py              # eixos + hiperparâmetros
├── datasets/              # um loader por dataset -> DatasetBundle
├── pollution/             # um poluidor por dimensão -> PollutionResult
├── llm/                   # cliente Ollama + prompts por dimensão
├── evaluation/            # métricas + agregador da matriz
├── download_data.py
├── run_experiment.py
└── aggregate_metalearning.py   # consolida a matriz para o metamodelo
```

## Catálogo de poluição

| Dimensão | Subtipos de defeito |
|---|---|
| completeness | `missing_geometry`, `null_required_attr` |
| logical_consistency | `duplicate_id`, `self_intersection`, `degenerate_geom`, `invalid_combo` |
| positional_accuracy | `jitter_small` (~10 m), `jitter_large` (~1 km), `coord_swap`, `out_of_bounds` |
| temporal_quality | `null_timestamp`, `future_timestamp`, `out_of_order`, `huge_gap` |
| thematic_accuracy | `wrong_class`, `out_of_vocab`, `class_flip` |

## Métricas

Por célula: `precision`, `recall`, `f1` sobre o sinal binário de defeito; `subtype_accuracy`
condicional aos verdadeiros-positivos; `parse_failure_rate` (respostas JSON malformadas);
`mean_latency_s`.

O agregador produz um *leaderboard* geral mais rankings por dimensão e por dataset, mostrando
onde cada modelo se destaca ou falha.
