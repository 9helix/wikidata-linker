from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .evaluation import risk_coverage

METRIC_LABELS = {
    "in_kb_accuracy": "In-KB accuracy@1 (%)",
    "overall_accuracy": "Overall accuracy (%)",
    "recall_at_3": "In-KB recall@3 (%)",
    "recall_at_5": "In-KB recall@5 (%)",
    "nil_precision": "NIL precision (%)",
    "nil_recall": "NIL recall (%)",
}


def metric_label(metric):
    return METRIC_LABELS.get(metric, metric)


def _metric_value(method, metric):
    if metric == "overall_accuracy":
        return method.get("overall_accuracy")
    return method.get("metrics", {}).get(metric)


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
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_risk_coverage_curves(
    curves, path="risk_coverage.png", title="Risk-coverage curve"
):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for label, (coverage, risk) in curves.items():
        ax.plot(coverage, risk, label=label)
    ax.set_xlabel("Coverage (share of mentions linked)")
    ax.set_ylabel("Risk (error rate among linked)")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def pareto_front(methods, target_metric="in_kb_accuracy"):
    """Methods not dominated in (lower latency, higher target metric)."""
    points = []
    for method in methods:
        metrics = method.get("metrics", {})
        latency = metrics.get("latency_mean_ms")
        accuracy = _metric_value(method, target_metric)
        if latency is None or accuracy is None:
            continue
        points.append((float(latency), float(accuracy), method))

    front = []
    for index, (latency, acc, method) in enumerate(points):
        dominated = any(
            other_latency <= latency
            and other_acc >= acc
            and (other_latency < latency or other_acc > acc)
            for other_index, (other_latency, other_acc, _) in enumerate(points)
            if other_index != index
        )
        if not dominated:
            front.append((latency, acc, method))
    front.sort(key=lambda item: item[0])
    return front


def plot_latency_accuracy(
    methods,
    path="latency_vs_accuracy.png",
    title=None,
    target_metric="in_kb_accuracy",
):
    points = []
    for method in methods:
        metrics = method.get("metrics", {})
        latency = metrics.get("latency_mean_ms")
        accuracy = _metric_value(method, target_metric)
        if latency is None or accuracy is None:
            continue
        points.append((float(latency), float(accuracy), method))

    front = pareto_front(methods, target_metric=target_metric)
    front_names = {method["name"] for _, _, method in front}

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.scatter(
        [latency for latency, _, method in points if method["name"] not in front_names],
        [acc for _, acc, method in points if method["name"] not in front_names],
        s=60,
        color="steelblue",
        edgecolors="black",
        label="Method",
        zorder=2,
    )
    ax.scatter(
        [latency for latency, _, _ in front],
        [acc for _, acc, _ in front],
        s=110,
        color="crimson",
        edgecolors="black",
        label="Pareto front",
        zorder=3,
    )
    if front:
        ax.plot(
            [latency for latency, _, _ in front],
            [acc for _, acc, _ in front],
            color="crimson",
            linestyle="--",
            alpha=0.7,
            zorder=1,
        )
    for latency, accuracy, method in points:
        ax.annotate(
            method["name"],
            (latency, accuracy),
            textcoords="offset points",
            xytext=(4, 4),
            fontsize=7,
        )
    ax.set_xlabel("Mean latency (ms)")
    ax.set_ylabel(metric_label(target_metric))
    ax.set_title(title or f"Latency vs {metric_label(target_metric)}")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
