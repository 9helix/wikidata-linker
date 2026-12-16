# Entity Linking Results

## Hardware

| Component | Details |
| --- | --- |
| CPU | AMD Ryzen 5 5600 6-Core Processor (6 cores / 12 threads) |
| GPU | NVIDIA GeForce RTX 3060 Ti (8192 MiB) |

LLM placement: Ollama allocated 26% of the model to CPU and 74% to GPU.

## Models

| Stage | Model | Parameters |
| --- | --- | ---: |
| Bi-encoder | `BAAI/bge-large-en-v1.5` | 335.1M |
| Cross-encoder | `Alibaba-NLP/gte-reranker-modernbert-base` | 149.6M |
| GLiNKER | `knowledgator/gliner-linker-base-v1.0` | 306.7M |
| LLM reranker | `ifm/k2-horizon:latest` | 9.0B (Ollama metadata) |

## Dataset stats

| Dataset | Examples | NIL values | Linked values | Gold in search top 10 | Candidate recall@3 | Candidate recall@5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 1671 | 853 | 818 | 554 | 61.25% | 63.45% |

## Results

| Dataset | Method | Overall accuracy | In-KB accuracy@1 | In-KB recall@3 | In-KB recall@5 | NIL precision | NIL recall | Latency mean (ms) | Latency median (ms) | Latency p95 (ms) | NIL threshold |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | Baseline 1 - always NIL | 51.05% | 0.00% | - | - | 51.05% | 100.00% | 0.000 | 0.000 | 0.000 | - |
| Original | Baseline 2 - first Wikidata search result | 23.82% | 48.66% | 61.25% | 63.45% | - | 0.00% | 0.001 | 0.001 | 0.002 | - |
| Original | Baseline 3 - string similarity (Levenshtein) | 56.07% | 52.08% | 80.93% | 87.29% | 86.76% | 59.91% | 0.012 | 0.011 | 0.025 | 0.90 |
| Original | Candidate 1 - bi-encoder | 60.08% | 32.64% | 86.06% | 93.03% | 64.31% | 86.40% | 14.088 | 14.088 | 14.088 | 0.79 |
| Original | Candidate 2 - cross-encoder | 58.65% | 40.71% | 89.00% | 95.35% | 66.36% | 75.85% | 16.450 | 16.450 | 16.450 | 0.82 |
| Original | Candidate 3 - glinker | 64.33% | 44.99% | 91.93% | 97.31% | 68.18% | 82.88% | 684.547 | 684.547 | 684.547 | 0.87 |
| Original | Candidate 4 - LLM reranker (JSON relevance) | 72.17% | 71.03% | 91.08% | 93.77% | 84.46% | 73.27% | 3903.863 | 3903.863 | 3903.863 | 0.90 |

## Plots

### Risk-coverage curve - Levenshtein baseline

![Risk-coverage curve - Levenshtein baseline](plots/risk_coverage.png)

### Risk-coverage curve - bi-encoder

![Risk-coverage curve - bi-encoder](plots/risk_coverage_embeddings.png)

### Risk-coverage curve - cross-encoder

![Risk-coverage curve - cross-encoder](plots/risk_coverage_cross_encoder.png)

### Risk-coverage curve - glinker

![Risk-coverage curve - glinker](plots/risk_coverage_glinker.png)

### Risk-coverage curve - LLM reranker

![Risk-coverage curve - LLM reranker](plots/risk_coverage_llm.png)

### Latency vs in-KB accuracy@1 - Original

![Latency vs in-KB accuracy@1 - Original](plots/latency_vs_accuracy.png)
