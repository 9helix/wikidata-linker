# Entity Linking Results

## Dataset stats

| Dataset | Examples | NIL values | Linked values | Gold in search top 10 | Candidate recall@3 | Candidate recall@5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 1671 | 853 | 818 | 554 | 61.25% | 63.45% |
| Deduplicated | 1348 | 734 | 614 | 406 | 59.93% | 61.89% |

## Results

| Dataset | Method | Overall accuracy | In-KB accuracy@1 | In-KB recall@3 | In-KB recall@5 | NIL precision | NIL recall | Latency mean (ms) | Latency median (ms) | Latency p95 (ms) | NIL threshold |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | Baseline 1 - always NIL | 51.05% | 0.00% | - | - | 51.05% | 100.00% | 0.000 | 0.000 | 0.000 | - |
| Original | Baseline 2 - first Wikidata search result | 23.82% | 48.66% | 61.25% | 63.45% | - | 0.00% | 0.001 | 0.001 | 0.002 | - |
| Original | Baseline 3 - string similarity (Levenshtein) | 56.07% | 52.08% | 80.93% | 87.29% | 86.76% | 59.91% | 0.014 | 0.013 | 0.032 | 0.90 |
| Original | Candidate 1 - bi-encoder | 60.08% | 32.64% | 86.06% | 93.03% | 64.31% | 86.40% | 12.062 | 12.062 | 12.062 | 0.79 |
| Original | Candidate 2 - cross-encoder | 58.65% | 40.71% | 89.00% | 95.35% | 66.36% | 75.85% | 16.020 | 16.020 | 16.020 | 0.82 |
| Original | Candidate 3 - glinker | 64.33% | 44.99% | 91.93% | 97.31% | 68.18% | 82.88% | 681.374 | 681.374 | 681.374 | 0.87 |
| Deduplicated | Baseline 1 - always NIL | 54.45% | 0.00% | - | - | 54.45% | 100.00% | 0.000 | 0.000 | 0.000 | - |
| Deduplicated | Baseline 2 - first Wikidata search result | 21.66% | 47.56% | 59.93% | 61.89% | - | 0.00% | 0.002 | 0.001 | 0.002 | - |
| Deduplicated | Baseline 3 - string similarity (Levenshtein) | 59.20% | 51.79% | 81.92% | 88.60% | 86.96% | 65.40% | 0.014 | 0.013 | 0.034 | 0.90 |
| Deduplicated | Candidate 1 - bi-encoder | 61.87% | 32.74% | 86.16% | 93.00% | 67.85% | 86.24% | 12.062 | 12.062 | 12.062 | 0.79 |
| Deduplicated | Candidate 2 - cross-encoder | 60.98% | 43.65% | 90.39% | 95.60% | 71.21% | 75.48% | 16.020 | 16.020 | 16.020 | 0.82 |
| Deduplicated | Candidate 3 - glinker | 66.25% | 45.60% | 91.53% | 97.07% | 71.95% | 83.51% | 681.374 | 681.374 | 681.374 | 0.87 |

## Plots

### Risk-coverage curve - Levenshtein baseline

![Risk-coverage curve - Levenshtein baseline](risk_coverage.png)

### Risk-coverage curve - bi-encoder

![Risk-coverage curve - bi-encoder](risk_coverage_embeddings.png)

### Risk-coverage curve - cross-encoder

![Risk-coverage curve - cross-encoder](risk_coverage_cross_encoder.png)

### Risk-coverage curve - glinker

![Risk-coverage curve - glinker](risk_coverage_glinker.png)
