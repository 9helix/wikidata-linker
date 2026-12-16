from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
DEFAULT_DATASET = DATA_DIR / "el_dataset.jsonl"
RESULTS_DIR = ROOT_DIR / "results"
PLOTS_DIR = RESULTS_DIR / "plots"
REPORT_PATH = RESULTS_DIR / "report.md"
LLM_CACHE_DIR = ROOT_DIR / "cache" / "llm"

THRESHOLDS = np.arange(0.05, 1.001, 0.01)
GLINKER_MODEL = "knowledgator/gliner-linker-base-v1.0"
BI_ENCODER_MODEL = "BAAI/bge-large-en-v1.5"
CROSS_ENCODER_MODEL = "Alibaba-NLP/gte-reranker-modernbert-base"
LLM_MODEL = "ifm/k2-horizon:latest"
LLM_METHOD_NAME = "Candidate 4 - LLM reranker (JSON relevance)"
LLM_PLACEMENT_NOTE = "Ollama allocated 26% of the model to CPU and 74% to GPU."
MODEL_PARAMETERS = {
    BI_ENCODER_MODEL: "335.1M",
    CROSS_ENCODER_MODEL: "149.6M",
    GLINKER_MODEL: "306.7M",
    "ifm/k2-horizon:latest": "9.0B (Ollama metadata)",
    "qwen3.6:latest": "35.5B (Ollama metadata)",
}

# integer relevance 0-10; see LLM_RELEVANCE_SCALE for why it is divided before plotting
LLM_RELEVANCE_SCALE = 10
LLM_SCORES_SCHEMA = {
    "type": "object",
    "properties": {
        "scores": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "candidate": {"type": "integer"},
                    "relevance": {"type": "integer"},
                },
                "required": ["candidate", "relevance"],
            },
        }
    },
    "required": ["scores"],
}
