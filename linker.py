import hashlib
import json
import os
import time
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import ollama
import pandas as pd
from glinker import ProcessorFactory
from Levenshtein import ratio

from el_example import load
from embed import CandidatePair, score_pairs, score_pairs_cross_encoder
from metrics import accuracy

rows = load("el_dataset.jsonl")
df = pd.DataFrame(rows)
df = df[~df["status"].isin(["unlinkable", "skipped"])]

THRESHOLDS = np.arange(0.05, 1.001, 0.01)
GLINKER_MODEL = "knowledgator/gliner-linker-base-v1.0"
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


def rank_candidates(row):
    scored = []
    for candidate in row.candidates:
        names = [candidate["label"]] + list(candidate["aliases"] or [])
        score = max(
            (ratio(row.mention.lower(), name.lower()) for name in names if name),
            default=0.0,
        )
        scored.append((score, candidate["qid"]))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return scored


def best_candidate(row):
    ranked = rank_candidates(row)
    return (ranked[0][1], ranked[0][0]) if ranked else ("NIL", 0.0)


def build_candidate_pairs(df):
    return [
        CandidatePair(
            mention_id=row.id,
            mention=row.mention,
            gliner_type=row.ner_type,
            sentence=row.sentence,
            qid=candidate["qid"],
            label=candidate["label"] or "",
            description=candidate["description"],
            aliases=list(candidate["aliases"] or []),
            start=row.start,
            end=row.end,
        )
        for row in df.itertuples()
        for candidate in row.candidates
    ]


def rankings_from_scores(df, scored):
    rankings = []
    offset = 0
    for row in df.itertuples():
        count = len(row.candidates)
        ranked = sorted(
            ((item["score"], item["qid"]) for item in scored[offset : offset + count]),
            key=lambda pair: pair[0],
            reverse=True,
        )
        rankings.append(ranked)
        offset += count
    return rankings


def embedding_rankings(df, model_name="BAAI/bge-large-en-v1.5", batch_size=128):
    start = time.perf_counter()
    scored = score_pairs(
        build_candidate_pairs(df),
        model_name=model_name,
        batch_size=batch_size,
    )
    elapsed_ms = (time.perf_counter() - start) * 1000
    return rankings_from_scores(df, scored), elapsed_ms


def cross_encoder_rankings(
    df, model_name="Alibaba-NLP/gte-reranker-modernbert-base", batch_size=32
):
    start = time.perf_counter()
    scored = score_pairs_cross_encoder(
        build_candidate_pairs(df),
        model_name=model_name,
        batch_size=batch_size,
    )
    elapsed_ms = (time.perf_counter() - start) * 1000
    return rankings_from_scores(df, scored), elapsed_ms


def glinker_entities(row):
    entities = []
    for candidate in row.candidates:
        label = (candidate["label"] or "").strip()
        aliases = list(candidate["aliases"] or [])
        if not label:
            label = aliases[0] if aliases else candidate["qid"]
        entities.append(
            {
                "entity_id": candidate["qid"],
                "label": label,
                "aliases": aliases,
                "description": (candidate["description"] or "").strip(),
                "popularity": 11 - candidate["rank"],
            }
        )
    return entities


def glinker_prompt(entity):
    if entity["description"]:
        return f"{entity['label']}: {entity['description']}"
    return entity["label"]


def glinker_model_rankings(df, model_name=GLINKER_MODEL, threshold=0.0):
    start = time.perf_counter()
    executor = ProcessorFactory.create_simple(
        model_name=model_name, threshold=threshold
    )
    model = executor.processors["l3"].component.model
    rankings = []
    for row in df.itertuples():
        entities = glinker_entities(row)
        if not entities:
            rankings.append([])
            continue
        prompts = [glinker_prompt(entity) for entity in entities]
        counts = Counter(prompts)
        prompts = [
            f"{prompt} [{entity['entity_id']}]" if counts[prompt] > 1 else prompt
            for prompt, entity in zip(prompts, entities)
        ]
        predictions = model.predict_entities(
            row.sentence,
            prompts,
            flat_ner=True,
            threshold=threshold,
            multi_label=True,
            input_spans=[[{"start": row.start, "end": row.end}]],
        )
        scores = {}
        for prediction in predictions:
            scores[prediction["label"]] = max(
                scores.get(prediction["label"], 0.0), prediction["score"]
            )
        ranked = sorted(
            zip(entities, prompts),
            key=lambda pair: (-scores.get(pair[1], 0.0), -pair[0]["popularity"]),
        )
        rankings.append(
            [
                (scores.get(prompt, 0.0), entity["entity_id"])
                for entity, prompt in ranked
            ]
        )
    elapsed_ms = (time.perf_counter() - start) * 1000
    return rankings, elapsed_ms


def mention_tagged_sentence(row):
    return f"{row.sentence[: row.start]}[[{row.sentence[row.start : row.end]}]]{row.sentence[row.end :]}"


def llm_candidate_line(index, candidate):
    aliases = "; ".join(candidate["aliases"] or []) or "-"
    description = (candidate["description"] or "").strip() or "-"
    return (
        f"Candidate {index}: {candidate['label']} | aliases: {aliases} | {description}"
    )


def llm_rerank_prompt(row):
    # Asking for the relevance of each candidate (not just a yes/no) keeps the near misses apart and
    # still allows every candidate to score 0, so a mention with no match stays unlinked.
    lines = [
        f"Text: {mention_tagged_sentence(row)}",
        "",
        *[llm_candidate_line(i, c) for i, c in enumerate(row.candidates, start=1)],
        "",
        (
            f"Rate how strongly each candidate matches the concept meant by [[{row.mention}]] in "
            f"this text, from 0 (no match) to {LLM_RELEVANCE_SCALE} (exact match)."
        ),
        (
            'Reply as JSON: {"scores": [{"candidate": 1, "relevance": 0}, ...]} with one entry '
            "per candidate."
        ),
    ]
    return "\n".join(lines)


def llm_relevance_scores(content, n_candidates):
    # Unscored or unknown candidates get 0: the model was asked about every one of them, and a
    # guessed score would rank an entity the model never spoke about above one it scored in words.
    scores = {index: 0.0 for index in range(1, n_candidates + 1)}
    try:
        entries = json.loads(content)["scores"]
    except (KeyError, TypeError, json.JSONDecodeError):
        return scores
    for entry in entries:
        try:
            index, relevance = int(entry["candidate"]), float(entry["relevance"])
        except (KeyError, TypeError, ValueError):
            continue
        if index in scores:
            scores[index] = min(1.0, max(0.0, relevance / LLM_RELEVANCE_SCALE))
    return scores


def llm_cache_path(model_name, cache_dir="llm_cache"):
    safe_name = model_name.replace("/", "_").replace(":", "_")
    return os.path.join(cache_dir, f"{safe_name}.jsonl")


def llm_cache_key(model_name, prompt):
    # include everything that changes what the cached reply means, so prompt or scale edits miss old entries
    payload = json.dumps(
        {
            "model": model_name,
            "prompt": prompt,
            "schema": LLM_SCORES_SCHEMA,
            "scale": LLM_RELEVANCE_SCALE,
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_llm_cache(path):
    cache = {}
    if not os.path.exists(path):
        return cache
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            try:
                entry = json.loads(line)
                cache[entry["key"]] = entry["content"]
            except (json.JSONDecodeError, KeyError, TypeError):
                continue
    return cache


def llm_response_is_valid(content):
    try:
        return isinstance(json.loads(content)["scores"], list)
    except (KeyError, TypeError, json.JSONDecodeError):
        return False


def llm_rerank_rankings(
    df,
    model_name="ifm/k2-horizon:latest",
    num_predict=None,
    cache_path=None,
):
    client = ollama.Client()
    options = {
        # temperature 0 keeps the integer scores as stable as the server allows; seed fixes the rest
        "temperature": 0.1,
        "seed": 0,
        "num_predict": num_predict,
    }
    cache_path = cache_path or llm_cache_path(model_name)
    cache_dir = os.path.dirname(cache_path)
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
    cache = load_llm_cache(cache_path)
    cached_count = 0
    start = time.perf_counter()
    rankings = []
    total = len(df)
    for index, row in enumerate(df.itertuples(), start=1):
        if not row.candidates:
            rankings.append([])
            continue
        prompt = llm_rerank_prompt(row)
        key = llm_cache_key(model_name, prompt)
        content = cache.get(key)
        if content is None:
            response = client.chat(
                model=model_name,
                messages=[{"role": "user", "content": prompt}],
                stream=False,
                think=False,
                format=LLM_SCORES_SCHEMA,
                options=options,
            )
            content = response.message.content
            if llm_response_is_valid(content):
                cache[key] = content
                with open(cache_path, "a", encoding="utf-8") as handle:
                    handle.write(
                        json.dumps(
                            {"key": key, "model": model_name, "content": content}
                        )
                        + "\n"
                    )
        else:
            cached_count += 1
        scores = llm_relevance_scores(content, len(row.candidates))
        rankings.append(
            sorted(
                (
                    (scores[i], candidate["qid"])
                    for i, candidate in enumerate(row.candidates, start=1)
                ),
                key=lambda item: (-item[0], item[1]),
            )
        )
        if index % 50 == 0 or index == total:
            print(
                f"llm rerank: {index}/{total} rows ({cached_count} from cache)",
                flush=True,
            )
    elapsed_ms = (time.perf_counter() - start) * 1000
    return rankings, elapsed_ms


def predict_qids(df, nil_threshold, rankings=None):
    if rankings is None:
        rankings = [rank_candidates(row) for row in df.itertuples()]
    return [
        ranked[0][1] if ranked and ranked[0][0] >= nil_threshold else "NIL"
        for ranked in rankings
    ]


def risk_coverage(df, thresholds, rankings=None):
    gold = df["gold"].apply(lambda g: g["qid"] if g else "NIL").values
    if rankings is None:
        rankings = [rank_candidates(row) for row in df.itertuples()]
    qids = np.array(
        [ranked[0][1] if ranked else "NIL" for ranked in rankings], dtype=object
    )
    scores = np.array([ranked[0][0] if ranked else 0.0 for ranked in rankings])
    coverage, risk = [], []
    for threshold in thresholds:
        predictions = np.where(scores >= threshold, qids, "NIL")
        linked = predictions != "NIL"
        if not linked.any():
            continue
        coverage.append(linked.mean())
        risk.append(1 - (predictions[linked] == gold[linked]).mean())
    return np.array(coverage), np.array(risk)


def compute_metrics(df, predictions, rankings=None, latencies=None):
    has_rankings = rankings is not None
    rankings = rankings if has_rankings else [None] * len(predictions)
    gold = df["gold"].apply(lambda g: g["qid"] if g else None)
    top1 = recall3 = recall5 = 0
    nil_tp = nil_fp = nil_fn = 0
    for gold_qid, prediction, ranked_qids in zip(gold, predictions, rankings):
        is_nil_gold = bool(pd.isna(gold_qid))
        if not is_nil_gold:
            top1 += prediction == gold_qid
            if has_rankings:
                recall3 += gold_qid in ranked_qids[:3]
                recall5 += gold_qid in ranked_qids[:5]
        if prediction == "NIL":
            nil_tp += is_nil_gold
            nil_fp += not is_nil_gold
        elif is_nil_gold:
            nil_fn += 1

    in_kb = int(gold.notna().sum())
    metrics = {
        "in_kb_accuracy": top1 / in_kb * 100 if in_kb else 0.0,
        "recall_at_3": (recall3 / in_kb * 100 if in_kb else 0.0)
        if has_rankings
        else None,
        "recall_at_5": (recall5 / in_kb * 100 if in_kb else 0.0)
        if has_rankings
        else None,
        "nil_precision": nil_tp / (nil_tp + nil_fp) * 100 if nil_tp + nil_fp else None,
        "nil_recall": nil_tp / (nil_tp + nil_fn) * 100 if nil_tp + nil_fn else 0.0,
    }
    if latencies is not None:
        latency = np.array(latencies)
        metrics.update(
            {
                "latency_ms": latency,
                "latency_mean_ms": float(latency.mean()),
                "latency_median_ms": float(np.median(latency)),
                "latency_p95_ms": float(np.percentile(latency, 95)),
            }
        )
    return metrics


def evaluate_rankings(df, rankings, nil_threshold, latencies=None):
    predictions = predict_qids(df, nil_threshold, rankings)
    ranked_qids = [[qid for _, qid in ranked] for ranked in rankings]
    return compute_metrics(df, predictions, ranked_qids, latencies)


def best_nil_threshold(df, rankings, thresholds):
    # using accuracy for determining threshold
    gold = df["gold"].apply(lambda g: g["qid"] if g else "NIL")
    size = len(df)
    best_threshold, best_accuracy = 0.0, -1.0
    for threshold in thresholds:
        predictions = predict_qids(df, threshold, rankings)
        score = accuracy(gold, predictions, size)
        if score > best_accuracy:
            best_threshold, best_accuracy = threshold, score
    return best_threshold, best_accuracy


def linker_metrics(df, nil_threshold):
    rankings, latencies = [], []
    for row in df.itertuples():
        start = time.perf_counter()
        rankings.append(rank_candidates(row))
        latencies.append((time.perf_counter() - start) * 1000)
    return evaluate_rankings(df, rankings, nil_threshold, latencies)


def baseline1_metrics(df):
    predictions, latencies = [], []
    for _ in range(len(df)):
        start = time.perf_counter()
        predictions.append("NIL")
        latencies.append((time.perf_counter() - start) * 1000)
    return compute_metrics(df, predictions, latencies=latencies)


def baseline2_metrics(df):
    predictions, rankings, latencies = [], [], []
    for row in df.itertuples():
        start = time.perf_counter()
        search = [c for c in row.candidates if not c["injected"]]
        predictions.append(search[0]["qid"] if search else "NONE")
        rankings.append([c["qid"] for c in search])
        latencies.append((time.perf_counter() - start) * 1000)
    return compute_metrics(df, predictions, rankings, latencies)


def fmt(value, suffix="", decimals=2):
    if value is None:
        return "-"
    return f"{value:.{decimals}f}{suffix}"


def dataset_stats(df):
    linked = df["status"] == "linked"
    size = len(df)
    linked_count = int(linked.sum())
    return {
        "examples": size,
        "nil": int((df["status"] == "NIL").sum()),
        "linked": linked_count,
        "gold_in_search_top_k": int(df["gold_in_search_top_k"].eq(True).sum()),
        "candidate_recall_3": df.loc[linked, "gold_search_rank"].le(3).sum()
        / linked_count
        * 100
        if linked_count
        else 0.0,
        "candidate_recall_5": df.loc[linked, "gold_search_rank"].le(5).sum()
        / linked_count
        * 100
        if linked_count
        else 0.0,
    }


def write_markdown_report(reports, path="report.md"):
    lines = ["# Entity Linking Results", ""]

    lines += ["## Dataset stats", ""]
    lines.append(
        "| Dataset | Examples | NIL values | Linked values | Gold in search top 10 | Candidate recall@3 | Candidate recall@5 |"
    )
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for name, report in reports:
        stats = report["stats"]
        lines.append(
            f"| {name} | {stats['examples']} | {stats['nil']} | {stats['linked']} | "
            f"{stats['gold_in_search_top_k']} | {fmt(stats['candidate_recall_3'], '%')} | "
            f"{fmt(stats['candidate_recall_5'], '%')} |"
        )
    lines.append("")

    lines += ["## Results", ""]
    header = [
        "Dataset",
        "Method",
        "Overall accuracy",
        "In-KB accuracy@1",
        "In-KB recall@3",
        "In-KB recall@5",
        "NIL precision",
        "NIL recall",
        "Latency mean (ms)",
        "Latency median (ms)",
        "Latency p95 (ms)",
        "NIL threshold",
    ]
    lines.append("| " + " | ".join(header) + " |")
    lines.append("| " + " | ".join(["---"] + ["---:"] * (len(header) - 1)) + " |")
    for name, report in reports:
        for method in report["methods"]:
            metrics = method["metrics"]
            row = [
                name,
                method["name"],
                fmt(method["overall_accuracy"], "%"),
                fmt(metrics.get("in_kb_accuracy"), "%"),
                fmt(metrics.get("recall_at_3"), "%"),
                fmt(metrics.get("recall_at_5"), "%"),
                fmt(metrics.get("nil_precision"), "%"),
                fmt(metrics.get("nil_recall"), "%"),
                fmt(metrics.get("latency_mean_ms"), decimals=3),
                fmt(metrics.get("latency_median_ms"), decimals=3),
                fmt(metrics.get("latency_p95_ms"), decimals=3),
                fmt(method.get("nil_threshold")),
            ]
            lines.append("| " + " | ".join(row) + " |")
    lines.append("")

    lines += ["## Plots", ""]
    plots = [
        ("Risk-coverage curve - Levenshtein baseline", "risk_coverage.png"),
        ("Risk-coverage curve - bi-encoder", "risk_coverage_embeddings.png"),
        ("Risk-coverage curve - cross-encoder", "risk_coverage_cross_encoder.png"),
        ("Risk-coverage curve - glinker", "risk_coverage_glinker.png"),
        ("Risk-coverage curve - LLM reranker", "risk_coverage_llm.png"),
    ]
    for title, plot_path in plots:
        lines += [f"### {title}", "", f"![{title}]({plot_path})", ""]

    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))
    return path


def plot_risk_coverage(
    series, path="risk_coverage.png", title="Risk-coverage curve", xlim=None, ylim=None
):
    thresholds = np.linspace(1, 0, 101)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for label, (frame, rankings) in series.items():
        coverage, risk = risk_coverage(frame, thresholds, rankings)
        ax.plot(coverage, risk, label=f"{label} (n={len(frame)})")
    ax.set_xlabel("Coverage (share of mentions linked)")
    ax.set_ylabel("Risk (error rate among linked)")
    ax.set_title(title)
    if xlim is not None:
        ax.set_xlim(*xlim)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    return path


def evaluate_dataset(
    df,
    embed_rankings=None,
    embed_latency_ms=None,
    embed_nil_threshold=None,
    cross_rankings=None,
    cross_latency_ms=None,
    cross_nil_threshold=None,
    glinker_rankings=None,
    glinker_latency_ms=None,
    glinker_nil_threshold=None,
    llm_rankings=None,
    llm_latency_ms=None,
    llm_nil_threshold=None,
    llm_model_name="ifm/k2-horizon:latest",
    llm_cache_path=None,
):
    size = len(df)
    methods = []
    gold = df["gold"].apply(lambda g: g["qid"] if g else "NIL")

    methods.append(
        {
            "name": "Baseline 1 - always NIL",
            "overall_accuracy": accuracy(df["status"], "NIL", size),
            "metrics": baseline1_metrics(df),
            "nil_threshold": None,
        }
    )

    methods.append(
        {
            "name": "Baseline 2 - first Wikidata search result",
            "overall_accuracy": accuracy(df["gold_search_rank"], 1, size),
            "metrics": baseline2_metrics(df),
            "nil_threshold": None,
        }
    )

    predictions = predict_qids(df, 0.9)
    methods.append(
        {
            "name": "Baseline 3 - string similarity (Levenshtein)",
            "overall_accuracy": accuracy(gold, predictions, size),
            "metrics": linker_metrics(df, 0.9),
            "nil_threshold": 0.9,
        }
    )

    if embed_rankings is None:
        embed_rankings, embed_latency_ms = embedding_rankings(df)
    if embed_nil_threshold is None:
        embed_nil_threshold, _ = best_nil_threshold(df, embed_rankings, THRESHOLDS)
    predictions = predict_qids(df, embed_nil_threshold, embed_rankings)
    latencies = (
        [embed_latency_ms / size] * size if embed_latency_ms is not None else None
    )
    methods.append(
        {
            "name": "Candidate 1 - bi-encoder",
            "overall_accuracy": accuracy(gold, predictions, size),
            "metrics": evaluate_rankings(
                df, embed_rankings, embed_nil_threshold, latencies
            ),
            "nil_threshold": embed_nil_threshold,
        }
    )

    if cross_rankings is None:
        cross_rankings, cross_latency_ms = cross_encoder_rankings(df)
    if cross_nil_threshold is None:
        cross_nil_threshold, _ = best_nil_threshold(df, cross_rankings, THRESHOLDS)
    predictions = predict_qids(df, cross_nil_threshold, cross_rankings)
    latencies = (
        [cross_latency_ms / size] * size if cross_latency_ms is not None else None
    )
    methods.append(
        {
            "name": "Candidate 2 - cross-encoder",
            "overall_accuracy": accuracy(gold, predictions, size),
            "metrics": evaluate_rankings(
                df, cross_rankings, cross_nil_threshold, latencies
            ),
            "nil_threshold": cross_nil_threshold,
        }
    )

    if glinker_rankings is None:
        glinker_rankings, glinker_latency_ms = glinker_model_rankings(df)
    if glinker_nil_threshold is None:
        glinker_nil_threshold, _ = best_nil_threshold(df, glinker_rankings, THRESHOLDS)
    predictions = predict_qids(df, glinker_nil_threshold, glinker_rankings)
    latencies = (
        [glinker_latency_ms / size] * size if glinker_latency_ms is not None else None
    )
    methods.append(
        {
            "name": "Candidate 3 - glinker",
            "overall_accuracy": accuracy(gold, predictions, size),
            "metrics": evaluate_rankings(
                df, glinker_rankings, glinker_nil_threshold, latencies
            ),
            "nil_threshold": glinker_nil_threshold,
        }
    )

    if llm_rankings is None:
        llm_rankings, llm_latency_ms = llm_rerank_rankings(
            df, model_name=llm_model_name, cache_path=llm_cache_path
        )
    if llm_nil_threshold is None:
        llm_nil_threshold, _ = best_nil_threshold(df, llm_rankings, THRESHOLDS)
    predictions = predict_qids(df, llm_nil_threshold, llm_rankings)
    latencies = [llm_latency_ms / size] * size if llm_latency_ms is not None else None
    methods.append(
        {
            "name": "Candidate 4 - LLM reranker (JSON relevance)",
            "overall_accuracy": accuracy(gold, predictions, size),
            "metrics": evaluate_rankings(
                df, llm_rankings, llm_nil_threshold, latencies
            ),
            "nil_threshold": llm_nil_threshold,
        }
    )

    return {
        "stats": dataset_stats(df),
        "methods": methods,
        "embed_rankings": embed_rankings,
        "embed_latency_ms": embed_latency_ms,
        "embed_nil_threshold": embed_nil_threshold,
        "cross_rankings": cross_rankings,
        "cross_latency_ms": cross_latency_ms,
        "cross_nil_threshold": cross_nil_threshold,
        "glinker_rankings": glinker_rankings,
        "glinker_latency_ms": glinker_latency_ms,
        "glinker_nil_threshold": glinker_nil_threshold,
        "llm_rankings": llm_rankings,
        "llm_latency_ms": llm_latency_ms,
        "llm_nil_threshold": llm_nil_threshold,
    }


def evaluate_full(llm_model_name="ifm/k2-horizon:latest", llm_cache_path=None):
    df_original = df
    original = evaluate_dataset(
        df, llm_model_name=llm_model_name, llm_cache_path=llm_cache_path
    )

    frame = df_original.copy()
    frame["mention_lower"] = frame["mention"].str.lower()
    frame = frame.drop_duplicates(subset=["mention_lower"]).drop(
        columns=["mention_lower"]
    )
    rankings_by_id = {
        row.id: ranked
        for row, ranked in zip(df_original.itertuples(), original["embed_rankings"])
    }
    dedup_rankings = [rankings_by_id[row.id] for row in frame.itertuples()]
    dedup_embed_ms = original["embed_latency_ms"] * len(frame) / len(df_original)
    cross_rankings_by_id = {
        row.id: ranked
        for row, ranked in zip(df_original.itertuples(), original["cross_rankings"])
    }
    dedup_cross_rankings = [cross_rankings_by_id[row.id] for row in frame.itertuples()]
    dedup_cross_ms = original["cross_latency_ms"] * len(frame) / len(df_original)
    glinker_rankings_by_id = {
        row.id: ranked
        for row, ranked in zip(df_original.itertuples(), original["glinker_rankings"])
    }
    dedup_glinker_rankings = [
        glinker_rankings_by_id[row.id] for row in frame.itertuples()
    ]
    dedup_glinker_ms = original["glinker_latency_ms"] * len(frame) / len(df_original)
    llm_rankings_by_id = {
        row.id: ranked
        for row, ranked in zip(df_original.itertuples(), original["llm_rankings"])
    }
    dedup_llm_rankings = [llm_rankings_by_id[row.id] for row in frame.itertuples()]
    dedup_llm_ms = original["llm_latency_ms"] * len(frame) / len(df_original)
    deduplicated = evaluate_dataset(
        frame,
        dedup_rankings,
        dedup_embed_ms,
        original["embed_nil_threshold"],
        dedup_cross_rankings,
        dedup_cross_ms,
        original["cross_nil_threshold"],
        dedup_glinker_rankings,
        dedup_glinker_ms,
        original["glinker_nil_threshold"],
        dedup_llm_rankings,
        dedup_llm_ms,
        original["llm_nil_threshold"],
    )

    plot_risk_coverage(
        {"Original": (df_original, None), "Deduplicated": (frame, None)},
        path="risk_coverage.png",
        title="Risk-coverage curve - Levenshtein baseline",
    )
    plot_risk_coverage(
        {
            "Original": (df_original, original["embed_rankings"]),
            "Deduplicated": (df, dedup_rankings),
        },
        path="risk_coverage_embeddings.png",
        title="Risk-coverage curve - bi-encoder",
    )
    plot_risk_coverage(
        {
            "Original": (df_original, original["cross_rankings"]),
            "Deduplicated": (frame, dedup_cross_rankings),
        },
        path="risk_coverage_cross_encoder.png",
        title="Risk-coverage curve - cross-encoder",
    )
    plot_risk_coverage(
        {
            "Original": (df_original, original["glinker_rankings"]),
            "Deduplicated": (frame, dedup_glinker_rankings),
        },
        path="risk_coverage_glinker.png",
        title="Risk-coverage curve - glinker",
    )
    plot_risk_coverage(
        {
            "Original": (df_original, original["llm_rankings"]),
            "Deduplicated": (frame, dedup_llm_rankings),
        },
        path="risk_coverage_llm.png",
        title="Risk-coverage curve - LLM reranker",
    )

    write_markdown_report([("Original", original), ("Deduplicated", deduplicated)])
    return original, deduplicated


def evaluate_llm_only(model_name="ifm/k2-horizon:latest", cache_path=None):
    rankings, latency_ms = llm_rerank_rankings(
        df, model_name=model_name, cache_path=cache_path
    )
    threshold, _ = best_nil_threshold(df, rankings, THRESHOLDS)
    predictions = predict_qids(df, threshold, rankings)
    gold = df["gold"].apply(lambda g: g["qid"] if g else "NIL")
    metrics = evaluate_rankings(
        df, rankings, threshold, [latency_ms / len(df)] * len(df)
    )
    result = {
        "model": model_name,
        "nil_threshold": threshold,
        "overall_accuracy": accuracy(gold, predictions, len(df)),
        "metrics": {
            key: round(value, 2) if isinstance(value, (float, np.floating)) else value
            for key, value in metrics.items()
            if not isinstance(value, np.ndarray)
        },
    }
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--llm-only",
        action="store_true",
        help="evaluate only the LLM reranker and print its metrics",
    )
    parser.add_argument(
        "--model",
        default="ifm/k2-horizon:latest",
        help="Ollama model name for the LLM reranker",
    )
    parser.add_argument(
        "--cache",
        default=None,
        help="path to the LLM response cache JSONL (default: llm_cache/<model>.jsonl)",
    )
    args = parser.parse_args()
    if args.llm_only:
        evaluate_llm_only(args.model, args.cache)
    else:
        evaluate_full(args.model, args.cache)
