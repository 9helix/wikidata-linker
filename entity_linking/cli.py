import argparse

from . import config, experiment, plots, report


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Evaluate entity-linking methods on the dataset."
    )
    parser.add_argument(
        "--llm-only",
        action="store_true",
        help="run only the LLM reranker, print report-style stats, and update its plots",
    )
    parser.add_argument(
        "--deduplicated",
        action="store_true",
        help="also evaluate on the deduplicated dataset (default: original only)",
    )
    parser.add_argument(
        "--remeasure-llm-latency",
        action="store_true",
        help="re-run LLM calls to measure and cache their latency (useful for old cache entries)",
    )
    parser.add_argument(
        "--model",
        default=config.LLM_MODEL,
        help="Ollama model name for the LLM reranker",
    )
    parser.add_argument(
        "--cache",
        default=None,
        help="path to the LLM response cache JSONL (default: cache/llm/<model>.jsonl)",
    )
    parser.add_argument(
        "--dataset",
        default=str(config.DEFAULT_DATASET),
        help="path to the dataset JSONL",
    )
    parser.add_argument(
        "--report",
        default=str(config.REPORT_PATH),
        help="existing report.md used to load other methods' metrics for --llm-only plots",
    )
    parser.add_argument(
        "--other-results",
        default=None,
        help="JSON file, inline JSON, or '-' for stdin with other methods' metrics/risk-coverage data",
    )
    parser.add_argument(
        "--plot-pareto",
        "--pareto-plot",
        dest="plot_pareto",
        action="store_true",
        help="plot latency vs target metric Pareto plot from an existing report and exit",
    )
    parser.add_argument(
        "--pareto-metric",
        default="in_kb_accuracy",
        choices=sorted(plots.METRIC_LABELS),
        help="target metric for --plot-pareto (default: in_kb_accuracy)",
    )
    args = parser.parse_args(argv)

    if args.plot_pareto:
        paths = experiment.plot_pareto_from_report(
            report_path=args.report,
            target_metric=args.pareto_metric,
        )
        for path in paths:
            print(f"Saved plot to {path}")
    elif args.llm_only:
        reports = experiment.evaluate_llm_only(
            dataset_path=args.dataset,
            model_name=args.model,
            cache_path=args.cache,
            include_deduplicated=args.deduplicated,
            remeasure_latency=args.remeasure_llm_latency,
            other_results=args.other_results,
            report_path=args.report,
        )
        print(report.format_report_sections(reports, llm_model_name=args.model))
        print(f"\nSaved plots to {config.PLOTS_DIR}")
    else:
        experiment.evaluate_full(
            dataset_path=args.dataset,
            include_deduplicated=args.deduplicated,
            llm_model_name=args.model,
            llm_cache_path=args.cache,
            llm_remeasure_latency=args.remeasure_llm_latency,
        )
