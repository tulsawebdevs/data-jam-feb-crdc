from __future__ import annotations

import argparse
from pathlib import Path

from analysis.config import (
    DATA_EXPORT_DIR,
    DOCS_DIR,
    FIGURES_INTERACTIVE_DIR,
    FIGURES_STATIC_DIR,
)
from analysis.db import connect, query_df
from analysis.etl.curate import materialize_curated_tables
from analysis.metrics.compute import materialize_metrics
from analysis.metrics.explore import materialize_exploration
from analysis.models.predictive import run_predictive_models
from analysis.reporting.generate_report import generate_markdown_report
from analysis.reporting.io import export_analysis_tables
from analysis.stats.inferential import run_inferential_analysis
from analysis.utils import ensure_dirs
from analysis.viz.charts import generate_interactive_figures, generate_static_figures


ALL_STAGES = ["curate", "metrics", "explore", "stats", "models", "viz", "report", "export"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run CRDC deep analysis pipeline")
    parser.add_argument(
        "--database-url",
        default=None,
        help="Postgres URL (falls back to DATABASE_URL / POSTGRES_* env vars).",
    )
    parser.add_argument(
        "--stages",
        nargs="+",
        choices=ALL_STAGES,
        default=ALL_STAGES,
        help="Subset of pipeline stages to run.",
    )
    parser.add_argument(
        "--skip-interactive",
        action="store_true",
        help="Skip interactive chart generation in viz stage.",
    )
    return parser.parse_args()


def _load_metrics(conn):
    school = query_df(conn, "SELECT * FROM analysis.metrics_school")
    lea = query_df(conn, "SELECT * FROM analysis.metrics_lea")
    return school, lea


def main() -> None:
    args = parse_args()
    stages = set(args.stages)

    ensure_dirs([FIGURES_STATIC_DIR, FIGURES_INTERACTIVE_DIR, DATA_EXPORT_DIR, DOCS_DIR])

    with connect(args.database_url) as conn:
        if "curate" in stages:
            curated_counts = materialize_curated_tables(conn)
            print("Curated tables materialized:")
            for name, count in curated_counts.items():
                print(f"  - {name}: {count:,} rows")

        if "metrics" in stages:
            school_metrics, lea_metrics = materialize_metrics(conn)
            print(
                f"Metrics materialized: school={len(school_metrics):,} rows, lea={len(lea_metrics):,} rows"
            )
        else:
            school_metrics, lea_metrics = _load_metrics(conn)

        if "explore" in stages:
            exploration = materialize_exploration(conn, school_metrics, lea_metrics)
            print(
                "Exploration aggregates materialized: "
                f"state_profiles={len(exploration.state_profiles):,}, "
                f"quadrants_state={len(exploration.quadrants_state):,}, "
                f"archetypes={len(exploration.archetypes_summary):,}, "
                f"lea_peer_benchmarks={len(exploration.lea_peer_benchmarks):,}"
            )
        else:
            exploration = None

        if "stats" in stages:
            inferential = run_inferential_analysis(conn, school_metrics)
            print(
                "Inferential outputs: "
                f"group_tests={len(inferential.group_tests):,}, "
                f"correlations={len(inferential.correlations):,}, "
                f"regression_terms={len(inferential.regression_coefficients):,}"
            )
        else:
            inferential = None

        if "models" in stages:
            model_results = run_predictive_models(conn, school_metrics)
            print(
                "Model outputs: "
                f"performance={len(model_results.performance):,}, "
                f"feature_importance={len(model_results.feature_importance):,}, "
                f"predictions={len(model_results.predictions):,}"
            )
        else:
            model_results = None

        static_figures: list[Path] = []
        interactive_figures: list[Path] = []
        if "viz" in stages:
            static_figures = generate_static_figures(school_metrics, lea_metrics)
            if not args.skip_interactive:
                interactive_figures = generate_interactive_figures(school_metrics, lea_metrics)
            print(
                f"Figures generated: static={len(static_figures)}, interactive={len(interactive_figures)}"
            )

        if "export" in stages:
            exported = export_analysis_tables(conn, DATA_EXPORT_DIR)
            print(f"Exported CSV tables: {len(exported)}")

        if "report" in stages:
            if inferential is None:
                group_tests = query_df(conn, "SELECT * FROM analysis.inferential_group_tests")
                correlations = query_df(conn, "SELECT * FROM analysis.inferential_correlations")
            else:
                group_tests = inferential.group_tests
                correlations = inferential.correlations

            if model_results is None:
                performance = query_df(conn, "SELECT * FROM analysis.model_performance")
            else:
                performance = model_results.performance

            report_path = generate_markdown_report(
                school_metrics=school_metrics,
                lea_metrics=lea_metrics,
                tests=group_tests,
                correlations=correlations,
                performance=performance,
                static_figures=static_figures,
                interactive_figures=interactive_figures,
                state_profiles=(exploration.state_profiles if exploration is not None else None),
                archetypes_summary=(
                    exploration.archetypes_summary if exploration is not None else None
                ),
            )
            print(f"Report generated: {report_path}")


if __name__ == "__main__":
    main()
