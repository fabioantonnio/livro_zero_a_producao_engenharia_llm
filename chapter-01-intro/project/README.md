# Classificador de Intenção de Texto — Do Zero ao Deploy

Projeto integrador do Capítulo 1 do livro "Do Zero à Produção: Engenharia de LLMs".

## Estrutura

```
project/
├── config.yaml              # Hiperparâmetros, paths, seeds
├── data/
│   ├── download.py          # Baixa e salva splits estratificados
│   └── explore.ipynb        # EDA: distribuição classes, comprimento, idiomas
├── features/
│   └── text_preprocessing.py # Limpeza, tokenização, vocabulary
├── models/
│   ├── baseline_tfidf.py    # TF-IDF + LogisticRegression (scikit-learn)
│   ├── baseline_mlp.py      # MLP em embeddings pré-treinados
│   └── baseline_llm.py      # Few-shot com GPT-4o-mini / Llama-3.1-8B
├── train.py                 # Loop único: python train.py --model tfidf
├── eval.py                  # Métricas + matriz confusão + error analysis
├── serve.py                 # FastAPI / Gradio demo
├── Dockerfile               # Container reprodutível
├── requirements.txt         # Dependências pinadas
├── .github/workflows/ci.yml # Testes + lint + treino smoke
└── README.md                # Como rodar, resultados, decisões
```

## Como rodar

Todos os comandos abaixo devem ser executados a partir da pasta `chapter-01-intro/` (a pasta pai de `project/`).

### 1. Instalar dependências
```bash
pip install -r requirements.txt
```

### 2. Baixar dados
```bash
python data/download.py
```

### 3. Treinar baseline TF-IDF
```bash
python train.py --model tfidf
```

### 4. Avaliar modelo
```bash
python eval.py models/baseline_tfidf.pkl
```

### 5. Servir API
```bash
python serve.py
```
Acesse http://localhost:8000/docs para testar a API interativa.

## Critérios de Sucesso

| Modelo | Val Acc (target) | Test Acc | Latência (CPU) | Tamanho |
|--------|------------------|----------|----------------|---------|
| TF-IDF + LR | ≥ 88% | ≥ 87% | < 10ms | ~5 MB |
| MLP + SBERT | ≥ 93% | ≥ 92% | < 50ms | ~50 MB |
| LLM Few-shot | ≥ 90% | ≥ 89% | ~500ms (API) | N/A |

## Repositório do Livro

https://github.com/fabioantonnio/livro_zero_a_producao_engenharia_llm
