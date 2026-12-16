import json
import os
import sys
from pathlib import Path

import numpy as np

from . import config, data, plots, report
from .evaluation import (
    accuracy,
    best_nil_threshold,
    evaluate_rankings,
    predict_qids,
    risk_coverage,
)
from .methods.baselines import baseline1_metrics, baseline2_metrics, linker_metrics
from .methods.bi_encoder import embedding_rankings
from .methods.cross_encoder import cross_encoder_rankings
from .methods.glinker import glinker_model_rankings
from .methods.llm import llm_rerank_rankings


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
    llm_model_name=config.LLM_MODEL,
    llm_cache_path=None,
    llm_remeasure_latency=False,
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
        embed_nil_threshold, _ = best_nil_threshold(
            df, embed_rankings, config.THRESHOLDS
        )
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
        cross_nil_threshold, _ = best_nil_threshold(
            df, cross_rankings, config.THRESHOLDS
        )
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
        glinker_nil_threshold, _ = best_nil_threshold(
            df, glinker_rankings, config.THRESHOLDS
        )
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
            df,
            model_name=llm_model_name,
            cache_path=llm_cache_path,
            remeasure_latency=llm_remeasure_latency,
        )
    if llm_nil_threshold is None:
        llm_nil_threshold, _ = best_nil_threshold(df, llm_rankings, config.THRESHOLDS)
    predictions = predict_qids(df, llm_nil_threshold, llm_rankings)
    latencies = [llm_latency_ms / size] * size if llm_latency_ms is not None else None
    methods.append(
        {
            "name": config.LLM_METHOD_NAME,
            "overall_accuracy": accuracy(gold, predictions, size),
            "metrics": evaluate_rankings(
                df, llm_rankings, llm_nil_threshold, latencies
            ),
            "nil_threshold": llm_nil_threshold,
        }
    )

    return {
        "stats": data.dataset_stats(df),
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


def _map_rankings(df_original, frame, rankings):
    by_id = {row.id: ranked for row, ranked in zip(df_original.itertuples(), rankings)}
    return [by_id[row.id] for row in frame.itertuples()]


def evaluate_full(
    dataset_path=config.DEFAULT_DATASET,
    include_deduplicated=False,
    llm_model_name=config.LLM_MODEL,
    llm_cache_path=None,
    llm_remeasure_latency=False,
    results_dir=config.RESULTS_DIR,
):
    results_dir = Path(results_dir)
    plots_dir = results_dir / "plots"
    df_original = data.load_dataframe(dataset_path)
    original = evaluate_dataset(
        df_original,
        llm_model_name=llm_model_name,
        llm_cache_path=llm_cache_path,
        llm_remeasure_latency=llm_remeasure_latency,
    )
    reports = [("Original", original)]

    dedup = None
    frame = None
    if include_deduplicated:
        frame = data.deduplicate(df_original)
        dedup = {
            "embed_rankings": _map_rankings(
                df_original, frame, original["embed_rankings"]
            ),
            "cross_rankings": _map_rankings(
                df_original, frame, original["cross_rankings"]
            ),
            "glinker_rankings": _map_rankings(
                df_original, frame, original["glinker_rankings"]
            ),
            "llm_rankings": _map_rankings(df_original, frame, original["llm_rankings"]),
        }
        deduplicated = evaluate_dataset(
            frame,
            embed_rankings=dedup["embed_rankings"],
            embed_latency_ms=original["embed_latency_ms"]
            * len(frame)
            / len(df_original),
            embed_nil_threshold=original["embed_nil_threshold"],
            cross_rankings=dedup["cross_rankings"],
            cross_latency_ms=original["cross_latency_ms"]
            * len(frame)
            / len(df_original),
            cross_nil_threshold=original["cross_nil_threshold"],
            glinker_rankings=dedup["glinker_rankings"],
            glinker_latency_ms=original["glinker_latency_ms"]
            * len(frame)
            / len(df_original),
            glinker_nil_threshold=original["glinker_nil_threshold"],
            llm_rankings=dedup["llm_rankings"],
            llm_latency_ms=(
                original["llm_latency_ms"] * len(frame) / len(df_original)
                if original["llm_latency_ms"] is not None
                else None
            ),
            llm_nil_threshold=original["llm_nil_threshold"],
        )
        reports.append(("Deduplicated", deduplicated))

    plot_entries = []

    def add_risk_plot(filename, title, original_rankings, dedup_rankings):
        series = {"Original": (df_original, original_rankings)}
        if include_deduplicated:
            series["Deduplicated"] = (frame, dedup_rankings)
        path = plots_dir / filename
        plots.plot_risk_coverage(series, path=path, title=title)
        plot_entries.append((title, f"plots/{filename}"))

    add_risk_plot(
        "risk_coverage.png",
        "Risk-coverage curve - Levenshtein baseline",
        None,
        None,
    )
    add_risk_plot(
        "risk_coverage_embeddings.png",
        "Risk-coverage curve - bi-encoder",
        original["embed_rankings"],
        dedup["embed_rankings"] if dedup else None,
    )
    add_risk_plot(
        "risk_coverage_cross_encoder.png",
        "Risk-coverage curve - cross-encoder",
        original["cross_rankings"],
        dedup["cross_rankings"] if dedup else None,
    )
    add_risk_plot(
        "risk_coverage_glinker.png",
        "Risk-coverage curve - glinker",
        original["glinker_rankings"],
        dedup["glinker_rankings"] if dedup else None,
    )
    add_risk_plot(
        "risk_coverage_llm.png",
        "Risk-coverage curve - LLM reranker",
        original["llm_rankings"],
        dedup["llm_rankings"] if dedup else None,
    )

    for label, report_data in reports:
        filename = (
            "latency_vs_accuracy.png"
            if label == "Original"
            else f"latency_vs_accuracy_{label.lower()}.png"
        )
        title = f"Latency vs in-KB accuracy@1 - {label}"
        path = plots_dir / filename
        plots.plot_latency_accuracy(report_data["methods"], path=path, title=title)
        plot_entries.append((title, f"plots/{filename}"))

    report.write_markdown_report(
        reports,
        path=results_dir / "report.md",
        plots=plot_entries,
        llm_model_name=llm_model_name,
    )
    return reports


def _pareto_filename(target_metric, dataset_label):
    base = (
        "latency_vs_accuracy"
        if target_metric == "in_kb_accuracy"
        else f"latency_vs_{target_metric}"
    )
    if dataset_label.lower() == "original":
        return f"{base}.png"
    return f"{base}_{dataset_label.lower()}.png"


def plot_pareto_from_report(
    report_path=config.REPORT_PATH,
    target_metric="in_kb_accuracy",
    results_dir=config.RESULTS_DIR,
):
    methods = report.read_report_methods(report_path)
    by_dataset = {}
    for method in methods:
        label = method.get("dataset") or "Original"
        by_dataset.setdefault(label, []).append(method)
    if not by_dataset:
        raise ValueError(f"no results found in {report_path}")
    plots_dir = Path(results_dir) / "plots"
    paths = []
    for label, dataset_methods in by_dataset.items():
        path = plots_dir / _pareto_filename(target_metric, label)
        plots.plot_latency_accuracy(
            dataset_methods,
            path=path,
            title=f"Latency vs {plots.metric_label(target_metric)} - {label}",
            target_metric=target_metric,
        )
        paths.append(path)
    return paths


def _llm_report(df, rankings, latency_ms):
    threshold, _ = best_nil_threshold(df, rankings, config.THRESHOLDS)
    predictions = predict_qids(df, threshold, rankings)
    gold = df["gold"].apply(lambda g: g["qid"] if g else "NIL")
    latencies = [latency_ms / len(df)] * len(df) if latency_ms is not None else None
    metrics = evaluate_rankings(df, rankings, threshold, latencies)
    return {
        "stats": data.dataset_stats(df),
        "methods": [
            {
                "name": config.LLM_METHOD_NAME,
                "overall_accuracy": accuracy(gold, predictions, len(df)),
                "metrics": metrics,
                "nil_threshold": threshold,
            }
        ],
        "llm_rankings": rankings,
        "llm_latency_ms": latency_ms,
        "llm_nil_threshold": threshold,
    }


def _normalize_other_method(entry):
    if "name" not in entry:
        raise ValueError("each entry in --other-results needs a 'name'")
    metrics = dict(entry.get("metrics") or {})
    for key in (
        "in_kb_accuracy",
        "recall_at_3",
        "recall_at_5",
        "nil_precision",
        "nil_recall",
        "latency_mean_ms",
        "latency_median_ms",
        "latency_p95_ms",
    ):
        if key not in metrics and key in entry:
            metrics[key] = entry[key]
    risk = entry.get("risk_coverage")
    if risk is None and "coverage" in entry and "risk" in entry:
        risk = {"coverage": entry["coverage"], "risk": entry["risk"]}
    return {
        "name": entry["name"],
        "dataset": entry.get("dataset"),
        "overall_accuracy": entry.get("overall_accuracy"),
        "nil_threshold": entry.get("nil_threshold"),
        "metrics": metrics,
        "risk_coverage": risk,
    }


def load_other_results(spec):
    if not spec:
        return []
    if spec == "-":
        raw = sys.stdin.read()
    elif os.path.exists(spec):
        raw = Path(spec).read_text(encoding="utf-8")
    else:
        raw = spec
    payload = json.loads(raw)
    entries = payload.get("methods", []) if isinstance(payload, dict) else payload
    return [_normalize_other_method(entry) for entry in entries]


def _merge_methods(base, extra):
    merged = {method["name"]: method for method in base}
    for method in extra:
        merged[method["name"]] = method
    return list(merged.values())


def evaluate_llm_only(
    dataset_path=config.DEFAULT_DATASET,
    model_name=config.LLM_MODEL,
    cache_path=None,
    include_deduplicated=False,
    remeasure_latency=False,
    other_results=None,
    report_path=config.REPORT_PATH,
    results_dir=config.RESULTS_DIR,
):
    df = data.load_dataframe(dataset_path)
    rankings, latency_ms = llm_rerank_rankings(
        df,
        model_name=model_name,
        cache_path=cache_path,
        remeasure_latency=remeasure_latency,
    )
    original = _llm_report(df, rankings, latency_ms)
    reports = [("Original", original)]
    frames = {"Original": df}
    if include_deduplicated:
        frame = data.deduplicate(df)
        frames["Deduplicated"] = frame
        dedup_rankings = _map_rankings(df, frame, rankings)
        dedup_latency_ms = (
            latency_ms * len(frame) / len(df) if latency_ms is not None else None
        )
        reports.append(
            ("Deduplicated", _llm_report(frame, dedup_rankings, dedup_latency_ms))
        )

    results_dir = Path(results_dir)
    plots_dir = results_dir / "plots"
    extra_methods = load_other_results(other_results)

    thresholds = np.linspace(1, 0, 101)
    curves = {}
    for label, report_data in reports:
        frame = frames[label]
        coverage, risk = risk_coverage(frame, thresholds, report_data["llm_rankings"])
        curves[f"{label} (n={len(frame)})"] = (coverage, risk)
    for method in extra_methods:
        risk = method.get("risk_coverage")
        if not risk or not risk.get("coverage") or not risk.get("risk"):
            continue
        label = method["name"]
        if method.get("dataset"):
            label = f"{label} - {method['dataset']}"
        curves[label] = (risk["coverage"], risk["risk"])
    plots.plot_risk_coverage_curves(
        curves,
        path=plots_dir / "risk_coverage_llm.png",
        title="Risk-coverage curve - LLM reranker",
    )

    report_methods = {
        label: report.read_report_methods(report_path, dataset=label)
        for label, _ in reports
    }
    for label, report_data in reports:
        base = [
            method
            for method in report_methods[label]
            if method["name"] != config.LLM_METHOD_NAME
        ]
        extra = [
            method for method in extra_methods if method.get("dataset") in (None, label)
        ]
        methods = _merge_methods(base, extra)
        methods += report_data["methods"]
        filename = _pareto_filename("in_kb_accuracy", label)
        plots.plot_latency_accuracy(
            methods,
            path=plots_dir / filename,
            title=f"Latency vs in-KB accuracy@1 - {label}",
        )
    return reports
