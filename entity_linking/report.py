import platform
import subprocess
from pathlib import Path

from . import config
from .config import REPORT_PATH


def _detect_cpu():
    model = None
    cores = sockets = threads = None
    try:
        output = subprocess.run(
            ["lscpu"], capture_output=True, text=True, timeout=5, check=False
        ).stdout
        info = {}
        for line in output.splitlines():
            if ":" in line:
                key, value = line.split(":", 1)
                info[key.strip()] = value.strip()
        model = info.get("Model name")
        cores = info.get("Core(s) per socket")
        sockets = info.get("Socket(s)")
        threads = info.get("CPU(s)")
    except (OSError, subprocess.SubprocessError):
        pass
    if not model:
        cpuinfo = Path("/proc/cpuinfo")
        if cpuinfo.exists():
            for line in cpuinfo.read_text(
                encoding="utf-8", errors="ignore"
            ).splitlines():
                if line.lower().startswith("model name"):
                    model = line.split(":", 1)[1].strip()
                    break
    detail = model or platform.processor() or "unknown"
    try:
        total_cores = int(cores) * int(sockets) if cores and sockets else None
    except ValueError:
        total_cores = None
    if total_cores and threads:
        detail += f" ({total_cores} cores / {threads} threads)"
    elif threads:
        detail += f" ({threads} threads)"
    return detail


def _detect_gpu():
    try:
        output = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        ).stdout
        gpus = []
        for line in output.splitlines():
            if not line.strip():
                continue
            name, _, memory = line.partition(",")
            name = name.strip()
            memory = memory.strip()
            if name and memory:
                gpus.append(f"{name} ({memory} MiB)")
            elif name:
                gpus.append(name)
        if gpus:
            return ", ".join(gpus)
    except (OSError, subprocess.SubprocessError):
        pass
    return "unknown"


def detect_hardware():
    return {"cpu": _detect_cpu(), "gpu": _detect_gpu()}


def _models_lines(llm_model_name=config.LLM_MODEL):
    specs = [
        ("Bi-encoder", config.BI_ENCODER_MODEL),
        ("Cross-encoder", config.CROSS_ENCODER_MODEL),
        ("GLiNKER", config.GLINKER_MODEL),
        ("LLM reranker", llm_model_name),
    ]
    lines = [
        "## Models",
        "",
        "| Stage | Model | Parameters |",
        "| --- | --- | ---: |",
    ]
    for stage, model in specs:
        params = config.MODEL_PARAMETERS.get(model, "unknown")
        lines.append(f"| {stage} | `{model}` | {params} |")
    lines.append("")
    return lines


def _hardware_lines(hardware=None, llm_note=config.LLM_PLACEMENT_NOTE):
    hardware = hardware or detect_hardware()
    lines = [
        "## Hardware",
        "",
        "| Component | Details |",
        "| --- | --- |",
        f"| CPU | {hardware.get('cpu', 'unknown')} |",
        f"| GPU | {hardware.get('gpu', 'unknown')} |",
        "",
    ]
    if llm_note:
        lines += [f"LLM placement: {llm_note}", ""]
    return lines


def fmt(value, suffix="", decimals=2):
    if value is None:
        return "-"
    return f"{value:.{decimals}f}{suffix}"


def _stats_lines(reports):
    lines = ["## Dataset stats", ""]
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
    return lines


def _results_lines(reports):
    lines = ["## Results", ""]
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
    return lines


def format_report_sections(
    reports,
    hardware=None,
    llm_note=config.LLM_PLACEMENT_NOTE,
    llm_model_name=config.LLM_MODEL,
):
    lines = ["# Entity Linking Results", ""]
    lines += _hardware_lines(hardware, llm_note)
    lines += _models_lines(llm_model_name)
    lines += _stats_lines(reports)
    lines += _results_lines(reports)
    return "\n".join(lines)


def write_markdown_report(
    reports,
    path=REPORT_PATH,
    plots=None,
    hardware=None,
    llm_note=config.LLM_PLACEMENT_NOTE,
    llm_model_name=config.LLM_MODEL,
):
    lines = ["# Entity Linking Results", ""]
    lines += _hardware_lines(hardware, llm_note)
    lines += _models_lines(llm_model_name)
    lines += _stats_lines(reports)
    lines += _results_lines(reports)
    lines += ["## Plots", ""]
    for title, plot_path in plots or []:
        lines += [f"### {title}", "", f"![{title}]({plot_path})", ""]

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))
    return path


def _parse_cell(value):
    value = value.strip()
    if not value or value == "-":
        return None
    if value.endswith("%"):
        value = value.removesuffix("%")
    try:
        return float(value)
    except ValueError:
        return None


def read_report_methods(path, dataset=None):
    """Read method metrics back from the results table of an existing report.md."""
    path = Path(path)
    if not path.exists():
        return []
    header = None
    in_results = False
    methods = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped == "## Results":
            in_results = True
            continue
        if in_results and stripped.startswith("## "):
            break
        if not in_results or not stripped.startswith("|"):
            continue
        cells = [cell.strip() for cell in stripped.strip("|").split("|")]
        if not cells:
            continue
        if cells[0] == "Dataset":
            header = cells
            continue
        if header is None or len(cells) != len(header):
            continue
        if all(set(cell) <= {"-", ":"} for cell in cells):
            continue
        row = dict(zip(header, cells))
        if dataset is not None and row.get("Dataset") != dataset:
            continue
        methods.append(
            {
                "name": row.get("Method"),
                "dataset": row.get("Dataset"),
                "overall_accuracy": _parse_cell(row.get("Overall accuracy", "")),
                "nil_threshold": _parse_cell(row.get("NIL threshold", "")),
                "metrics": {
                    "in_kb_accuracy": _parse_cell(row.get("In-KB accuracy@1", "")),
                    "recall_at_3": _parse_cell(row.get("In-KB recall@3", "")),
                    "recall_at_5": _parse_cell(row.get("In-KB recall@5", "")),
                    "nil_precision": _parse_cell(row.get("NIL precision", "")),
                    "nil_recall": _parse_cell(row.get("NIL recall", "")),
                    "latency_mean_ms": _parse_cell(row.get("Latency mean (ms)", "")),
                    "latency_median_ms": _parse_cell(
                        row.get("Latency median (ms)", "")
                    ),
                    "latency_p95_ms": _parse_cell(row.get("Latency p95 (ms)", "")),
                },
            }
        )
    return methods
