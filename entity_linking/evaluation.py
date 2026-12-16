import numpy as np
import pandas as pd


def accuracy(true_y, pred_y, dataset_size):
    return round((true_y == pred_y).sum() / dataset_size * 100, 2)


def predict_qids(df, nil_threshold, rankings=None):
    if rankings is None:
        from .methods.baselines import rank_candidates

        rankings = [rank_candidates(row) for row in df.itertuples()]
    return [
        ranked[0][1] if ranked and ranked[0][0] >= nil_threshold else "NIL"
        for ranked in rankings
    ]


def risk_coverage(df, thresholds, rankings=None):
    gold = df["gold"].apply(lambda g: g["qid"] if g else "NIL").values
    if rankings is None:
        from .methods.baselines import rank_candidates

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
