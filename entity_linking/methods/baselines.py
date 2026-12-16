import time

from Levenshtein import ratio

from ..evaluation import compute_metrics, evaluate_rankings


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
