import hashlib
import json
import os
import time

import ollama

from ..config import (
    LLM_CACHE_DIR,
    LLM_MODEL,
    LLM_RELEVANCE_SCALE,
    LLM_SCORES_SCHEMA,
)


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


def llm_cache_path(model_name, cache_dir=LLM_CACHE_DIR):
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
                cache[entry["key"]] = {
                    "content": entry["content"],
                    "latency_ms": entry.get("latency_ms"),
                }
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
    model_name=LLM_MODEL,
    num_predict=None,
    cache_path=None,
    remeasure_latency=False,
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
    latencies_ms = []
    missing_latency = 0
    candidate_rows = 0
    rankings = []
    total = len(df)
    for index, row in enumerate(df.itertuples(), start=1):
        if not row.candidates:
            rankings.append([])
            continue
        candidate_rows += 1
        prompt = llm_rerank_prompt(row)
        key = llm_cache_key(model_name, prompt)
        entry = cache.get(key)
        if (
            entry is not None
            and not remeasure_latency
            and llm_response_is_valid(entry["content"])
        ):
            content = entry["content"]
            cached_count += 1
            if entry.get("latency_ms") is None:
                missing_latency += 1
            else:
                latencies_ms.append(float(entry["latency_ms"]))
        else:
            call_start = time.perf_counter()
            response = client.chat(
                model=model_name,
                messages=[{"role": "user", "content": prompt}],
                stream=False,
                think=False,
                format=LLM_SCORES_SCHEMA,
                options=options,
            )
            call_ms = (time.perf_counter() - call_start) * 1000
            content = response.message.content
            latencies_ms.append(call_ms)
            if llm_response_is_valid(content):
                cache[key] = {"content": content, "latency_ms": call_ms}
                with open(cache_path, "a", encoding="utf-8") as handle:
                    handle.write(
                        json.dumps(
                            {
                                "key": key,
                                "model": model_name,
                                "content": content,
                                "latency_ms": call_ms,
                            }
                        )
                        + "\n"
                    )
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
    if missing_latency:
        print(
            f"llm rerank: latency not recorded for {missing_latency} cached rows; "
            "rerun with --remeasure-llm-latency to measure it",
            flush=True,
        )
    if missing_latency == 0:
        total_latency_ms = sum(latencies_ms)
    elif latencies_ms and candidate_rows:
        # legacy cache entries have no stored latency: use the mean of measured rows as an estimate
        total_latency_ms = sum(latencies_ms) / len(latencies_ms) * candidate_rows
    else:
        total_latency_ms = None
    return rankings, total_latency_ms
