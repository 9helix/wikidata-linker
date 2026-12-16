# Entity Linking

Experiments for entity linking over `data/el_dataset.jsonl` (see `docs/EL_DATASET_USAGE.md` for the dataset format). Each row is one mention in a sentence with up to 10 Wikidata candidate entities. Every method ranks the candidates for that mention, and the top-ranked candidate is linked only if its score reaches a NIL threshold.

## Repository layout

| Path | Purpose |
|---|---|
| `linker.py` | CLI entry point (delegates to `entity_linking.cli`) |
| `entity_linking/config.py` | Paths, model names, thresholds, LLM schema |
| `entity_linking/data.py` | Dataset loading, filtering, deduplication, stats |
| `entity_linking/evaluation.py` | Ranking prediction, metrics, thresholds, risk-coverage data |
| `entity_linking/experiment.py` | Runs all methods, optional deduplicated evaluation, report/plot orchestration |
| `entity_linking/plots.py` | Risk-coverage plots and latency-vs-target-metric Pareto plot |
| `entity_linking/report.py` | Hardware detection, report parser, and Markdown report writer |
| `entity_linking/cli.py` | Argument parsing |
| `entity_linking/encoders.py` | Pair formatting and bi-/cross-encoder scoring |
| `entity_linking/methods/` | One module per method: baselines, bi-encoder, cross-encoder, glinker, LLM |
| `data/` | Dataset and origin files |
| `docs/` | Dataset usage manual and notes |
| `scripts/` | Dataset builder, viewer (`el_example.py`), and large-dataset candidate comparison (`check_large_dataset_candidates.py`) |
| `results/` | Generated `report.md` and plots in `results/plots/` |
| `cache/llm/` | Cached LLM JSON responses (ignored by git via `*.jsonl`) |

## Shared inputs and outputs

**Per-row inputs** (from `data/el_dataset.jsonl`, filtered to exclude `unlinkable` and `skipped` rows):

| Field | Used by |
|---|---|
| `sentence`, `start`, `end`, `mention` | all rerankers |
| `ner_type` | bi-encoder, cross-encoder, glinker |
| `candidates[].qid`, `label`, `aliases`, `description` | all candidate scorers |
| `candidates[].rank` | glinker (popularity tie-break) |
| `candidates[].injected` | baseline 2 (injected gold is excluded from the search result) |
| `status`, `gold` | evaluation only |

**Output:** a ranked list of `(score, qid)` pairs per row. Scores are in `[0, 1]` for all methods, so the same NIL-threshold search (`best_nil_threshold`, thresholds `0.05..1.00`) and risk-coverage curves apply to all of them.

## Methods

| Method | Model / library | Inputs to the scorer | Score |
|---|---|---|---|
| **Baseline 1 — always NIL** | none | none | links nothing |
| **Baseline 2 — first Wikidata search result** | none | first non-injected candidate in stored search order | 1.0 for that candidate |
| **Baseline 3 — string similarity** | `Levenshtein.ratio` | mention vs. each candidate's `label` and `aliases`; takes the maximum ratio | `[0, 1]` |
| **Candidate 1 — bi-encoder** | `BAAI/bge-large-en-v1.5` (sentence-transformers) | query: `mention` + `ner_type`; candidate: `label: description` | cosine similarity of normalized embeddings |
| **Candidate 2 — cross-encoder** | `Alibaba-NLP/gte-reranker-modernbert-base` | query: `Mention: [M]mention[/M] \| Type: ner_type \| Context: sentence` with the mention tagged `[M]...[/M]`; candidate: `Label \| Aliases (up to 3) \| Description` | sigmoid of the model logit |
| **Candidate 3 — glinker** | `knowledgator/gliner-linker-base-v1.0` via `glinker` | sentence and mention span `[start, end]`; one prompt per candidate: `label: description` (or `label` if no description) | GLiNER-linker score; ties broken by candidate `rank` (`popularity = 11 - rank`) |
| **Candidate 4 — LLM reranker** | Ollama model, default `ifm/k2-horizon:latest` | prompt: full sentence with `[[mention]]`, one line per candidate `Candidate N: label \| aliases: ... \| description`; asks for JSON `{"scores": [{"candidate": N, "relevance": 0-10}]}` using a JSON schema | relevance / 10, clamped to `[0, 1]`; missing/invalid entries get 0 |

`--llm-only` runs only the LLM phase, prints the dataset-stats and results tables to the terminal, and regenerates `results/plots/risk_coverage_llm.png` and `results/plots/latency_vs_accuracy*.png` without rewriting `results/report.md`. Other methods' latency/accuracy metrics are read from `--report` (default `results/report.md`); `--other-results` can supply or override metrics and optional `risk_coverage` arrays as JSON (file path, inline JSON, or `-` for stdin). Without stored latency, the LLM row shows `-` until `--remeasure-llm-latency` is used.

The LLM reranker caches raw JSON responses and their measured call latency in `cache/llm/<model>.jsonl`, keyed by model, prompt, schema and score scale, so interrupted runs resume and reruns avoid repeated calls while still reporting the original model latency. Malformed responses are not cached. Cache entries written before latency was recorded have no stored latency; rerun with `--remeasure-llm-latency` once to measure and store it.

## Evaluation and plots

By default only the original dataset is evaluated. `--deduplicated` additionally evaluates the version deduplicated by lowercased mention (reusing rankings by row id; no extra model/LLM calls). Metrics: overall accuracy, in-KB accuracy@1, in-KB recall@3/@5, NIL precision/recall, and latency (mean/median/p95).

Generated outputs in `results/`:
- `report.md` — includes a Hardware section with detected CPU/GPU details, the LLM placement note (by default `Ollama allocated 26% of the model to CPU and 74% to GPU`; configured in `config.LLM_PLACEMENT_NOTE`), and a Models section listing the bi-encoder, cross-encoder, GLiNKER, and LLM model names with parameter counts
- `plots/risk_coverage*.png` — risk-coverage curves per method
- `plots/latency_vs_accuracy.png` (and `latency_vs_accuracy_deduplicated.png` with `--deduplicated`) — mean latency vs in-KB accuracy@1 for all methods, with the Pareto front highlighted

The Pareto plot can also be generated separately from an existing `results/report.md` without rerunning any method. Choose the target metric with `--pareto-metric`: `in_kb_accuracy` (default), `overall_accuracy`, `recall_at_3`, `recall_at_5`, `nil_precision`, or `nil_recall`. The plot is saved under `results/plots/latency_vs_<metric>.png` (with `_deduplicated` suffix when that dataset is present in the report); the default `in_kb_accuracy` keeps the `latency_vs_accuracy.png` filename.

## Running

```bash
# full evaluation on the original dataset; writes results/report.md and results/plots/
.venv/bin/python linker.py

# also evaluate on the deduplicated dataset
.venv/bin/python linker.py --deduplicated

# LLM reranker only; prints report-style stats to the terminal and updates plots
.venv/bin/python linker.py --llm-only

# re-run LLM calls to measure and store latency for existing cache entries
.venv/bin/python linker.py --llm-only --remeasure-llm-latency

# supply other methods' metrics/risk-coverage data instead of reading results/report.md
.venv/bin/python linker.py --llm-only --other-results '{"methods": [{"name": "bi-encoder", "latency_mean_ms": 14.1, "in_kb_accuracy": 32.6}]}'

# generate only the Pareto plot from results/report.md, using another target metric
.venv/bin/python linker.py --plot-pareto --pareto-metric recall_at_3

# choose another Ollama model, cache path, or dataset file
.venv/bin/python linker.py --llm-only --model qwen3.6:latest --cache cache/llm/qwen.jsonl
.venv/bin/python linker.py --dataset data/el_dataset_large.jsonl
```

Inspect individual dataset rows with `python scripts/el_example.py show data/el_dataset.jsonl --n 3`. Dependencies are pinned in `requirements.txt`.
