from __future__ import annotations

from pathlib import Path

import pandas as pd
import psycopg

from analysis.db import query_df


def export_table_to_csv(conn: psycopg.Connection, schema: str, table: str, output_dir: Path) -> Path | None:
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        df = query_df(conn, f"SELECT * FROM {schema}.{table}")
    except Exception:
        return None

    output_path = output_dir / f"{table}.csv"
    df.to_csv(output_path, index=False)
    return output_path


def export_analysis_tables(conn: psycopg.Connection, output_dir: Path) -> dict[str, Path]:
    tables = [
        "dim_school",
        "dim_lea",
        "fact_courses",
        "fact_discipline",
        "fact_digital_access",
        "fact_supports",
        "fact_representation",
        "metric_catalog",
        "metrics_school",
        "metrics_lea",
        "inferential_group_tests",
        "inferential_correlations",
        "inferential_regression",
        "model_performance",
        "model_feature_importance",
        "model_predictions",
        "explore_state_profiles",
        "explore_quadrants_state",
        "explore_quadrants_school",
        "explore_archetypes_school",
        "explore_archetypes_summary",
        "explore_lea_peer_benchmarks",
        "explore_consumer_state_scorecard",
        "explore_consumer_lea_spotlight",
    ]

    exported: dict[str, Path] = {}
    for table in tables:
        path = export_table_to_csv(conn, "analysis", table, output_dir)
        if path is not None:
            exported[table] = path
    return exported
