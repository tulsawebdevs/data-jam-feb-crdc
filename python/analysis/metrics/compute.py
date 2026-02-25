from __future__ import annotations

import numpy as np
import pandas as pd
import psycopg

from analysis.db import query_df, replace_table
from analysis.utils import safe_divide, zscore

KEYS = ["combokey", "leaid", "schid", "lea_state", "lea_state_name", "lea_name", "sch_name"]


def _bool_to_float(series: pd.Series) -> pd.Series:
    return series.astype("float")


def _as_numeric(df: pd.DataFrame, ignore: set[str]) -> pd.DataFrame:
    out = df.copy()
    for col in out.columns:
        if col in ignore:
            continue
        out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def _tier_from_rank(series: pd.Series) -> pd.Series:
    percentile = series.rank(method="average", pct=True)
    return pd.cut(
        percentile,
        bins=[0, 1 / 3, 2 / 3, 1],
        labels=["low", "mid", "high"],
        include_lowest=True,
    )


def load_curated_tables(conn: psycopg.Connection) -> dict[str, pd.DataFrame]:
    tables = [
        "dim_school",
        "fact_courses",
        "fact_discipline",
        "fact_digital_access",
        "fact_supports",
        "fact_representation",
    ]
    return {table: query_df(conn, f"SELECT * FROM analysis.{table}") for table in tables}


def derive_school_metrics(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    out["ap_enrollment_rate"] = safe_divide(out["ap_students"], out["total_enrollment"], 100)
    out["calculus_enrollment_rate"] = safe_divide(
        out["calculus_students"], out["total_enrollment"], 100
    )
    out["cs_enrollment_rate"] = safe_divide(out["cs_students"], out["total_enrollment"], 100)
    out["data_science_enrollment_rate"] = safe_divide(
        out["data_science_students"], out["total_enrollment"], 100
    )

    out["stem_access_score"] = out[
        [
            "ap_enrollment_rate",
            "calculus_enrollment_rate",
            "cs_enrollment_rate",
            "data_science_enrollment_rate",
        ]
    ].mean(axis=1)
    out["stem_access_index"] = zscore(out["stem_access_score"])

    out["discipline_events"] = out[
        [
            "suspension_single_oos",
            "suspension_multi_oos",
            "suspension_iss",
            "expulsion_with_services",
            "expulsion_without_services",
            "referrals",
            "arrests",
        ]
    ].sum(axis=1, min_count=1)

    out["discipline_event_rate"] = safe_divide(
        out["discipline_events"], out["total_enrollment"], 100
    )
    out["days_missed_per_student"] = safe_divide(
        out["days_missed"], out["total_enrollment"], 1.0
    )

    out["teachers_per_100"] = safe_divide(out["teachers_fte"], out["total_enrollment"], 100)
    out["counselors_per_100"] = safe_divide(
        out["counselors_fte"], out["total_enrollment"], 100
    )
    out["nurses_per_100"] = safe_divide(out["nurses_fte"], out["total_enrollment"], 100)
    out["psychologists_per_100"] = safe_divide(
        out["psychologists_fte"], out["total_enrollment"], 100
    )
    out["social_workers_per_100"] = safe_divide(
        out["social_workers_fte"], out["total_enrollment"], 100
    )

    support_components = [
        "teachers_per_100",
        "counselors_per_100",
        "nurses_per_100",
        "psychologists_per_100",
        "social_workers_per_100",
    ]
    out["support_staffing_score"] = out[support_components].mean(axis=1)
    out["support_index"] = zscore(out["support_staffing_score"])

    out["digital_access_index"] = out[
        ["has_fiber", "has_wifi", "school_devices_provided", "student_devices_provided"]
    ].apply(_bool_to_float).mean(axis=1)

    out["gifted_enrollment_rate"] = safe_divide(
        out["gifted_students"], out["total_enrollment"], 100
    )
    out["idea_share"] = safe_divide(out["idea_enrollment"], out["total_enrollment"], 1.0)
    out["gifted_idea_share"] = safe_divide(
        out["gifted_idea_students"], out["gifted_students"], 1.0
    )
    out["representation_gap_idea"] = (out["gifted_idea_share"] - out["idea_share"]) * 100

    out["ell_share"] = safe_divide(out["ell_enrollment"], out["total_enrollment"], 1.0)
    out["gifted_ell_share"] = safe_divide(
        out["gifted_ell_students"], out["gifted_students"], 1.0
    )
    out["representation_gap_ell"] = (out["gifted_ell_share"] - out["ell_share"]) * 100

    out["discipline_burden_index"] = zscore(out["discipline_event_rate"]) + zscore(
        out["days_missed_per_student"]
    )
    out["opportunity_index"] = (
        zscore(out["stem_access_score"]) + zscore(out["gifted_enrollment_rate"])
    ) - zscore(out["discipline_event_rate"])

    return out


def build_school_metrics(conn: psycopg.Connection) -> pd.DataFrame:
    tables = load_curated_tables(conn)

    dim = tables["dim_school"][
        KEYS
        + [
            "total_enrollment",
            "idea_enrollment",
            "ell_enrollment",
            "sch_virt_ind",
            "sch_status_charter",
            "sch_status_magnet",
            "sch_status_alt",
            "school_level",
        ]
    ].copy()

    frame = dim
    for table, cols in {
        "fact_courses": [
            "ap_offered",
            "ap_courses",
            "ap_students",
            "calculus_classes",
            "calculus_students",
            "cs_classes",
            "cs_students",
            "data_science_students",
        ],
        "fact_discipline": [
            "suspension_single_oos",
            "suspension_multi_oos",
            "suspension_iss",
            "days_missed",
            "expulsion_with_services",
            "expulsion_without_services",
            "referrals",
            "arrests",
        ],
        "fact_digital_access": [
            "has_fiber",
            "has_wifi",
            "school_devices_provided",
            "student_devices_provided",
            "wifi_enabled_devices",
        ],
        "fact_supports": [
            "teachers_fte",
            "teachers_certified_fte",
            "teachers_not_certified_fte",
            "counselors_fte",
            "nurses_fte",
            "psychologists_fte",
            "social_workers_fte",
            "security_law_enforcement_fte",
            "security_guard_fte",
        ],
        "fact_representation": [
            "gifted_offered",
            "gifted_students",
            "gifted_idea_students",
            "gifted_ell_students",
        ],
    }.items():
        frame = frame.merge(
            tables[table][["combokey", *cols]],
            on="combokey",
            how="left",
        )

    frame = _as_numeric(
        frame,
        ignore={
            *KEYS,
            "school_level",
            "sch_virt_ind",
            "sch_status_charter",
            "sch_status_magnet",
            "sch_status_alt",
            "ap_offered",
            "gifted_offered",
            "has_fiber",
            "has_wifi",
            "school_devices_provided",
            "student_devices_provided",
        },
    )

    metrics = derive_school_metrics(frame)

    metrics["is_virtual"] = _bool_to_float(metrics["sch_virt_ind"])
    metrics["is_charter"] = _bool_to_float(metrics["sch_status_charter"])
    metrics["is_magnet"] = _bool_to_float(metrics["sch_status_magnet"])
    metrics["is_alternative"] = _bool_to_float(metrics["sch_status_alt"])
    metrics["ap_offered_numeric"] = _bool_to_float(metrics["ap_offered"])
    metrics["gifted_offered_numeric"] = _bool_to_float(metrics["gifted_offered"])

    metrics["support_tier"] = _tier_from_rank(metrics["support_index"])
    metrics["digital_tier"] = _tier_from_rank(metrics["digital_access_index"])

    return metrics


def build_lea_metrics(school_metrics: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, float | str]] = []
    group_cols = ["leaid", "lea_state", "lea_state_name", "lea_name"]

    for keys, group in school_metrics.groupby(group_cols, dropna=False):
        leaid, lea_state, lea_state_name, lea_name = keys
        weights = group["total_enrollment"].fillna(0) + 1
        rows.append(
            {
                "leaid": leaid,
                "lea_state": lea_state,
                "lea_state_name": lea_state_name,
                "lea_name": lea_name,
                "schools": len(group),
                "total_enrollment": group["total_enrollment"].sum(min_count=1),
                "ap_offering_rate": group["ap_offered_numeric"].mean(),
                "gifted_offering_rate": group["gifted_offered_numeric"].mean(),
                "digital_access_index": group["digital_access_index"].mean(),
                "support_index": group["support_index"].mean(),
                "ap_enrollment_rate": np.average(
                    group["ap_enrollment_rate"].fillna(0),
                    weights=weights,
                ),
                "stem_access_index": np.average(
                    group["stem_access_index"].fillna(0),
                    weights=weights,
                ),
                "discipline_event_rate": np.average(
                    group["discipline_event_rate"].fillna(0),
                    weights=weights,
                ),
                "days_missed_per_student": np.average(
                    group["days_missed_per_student"].fillna(0),
                    weights=weights,
                ),
                "gifted_enrollment_rate": np.average(
                    group["gifted_enrollment_rate"].fillna(0),
                    weights=weights,
                ),
                "representation_gap_idea": np.average(
                    group["representation_gap_idea"].fillna(0),
                    weights=weights,
                ),
                "representation_gap_ell": np.average(
                    group["representation_gap_ell"].fillna(0),
                    weights=weights,
                ),
                "opportunity_index": np.average(
                    group["opportunity_index"].fillna(0),
                    weights=weights,
                ),
            }
        )

    return pd.DataFrame(rows)


def materialize_metrics(conn: psycopg.Connection) -> tuple[pd.DataFrame, pd.DataFrame]:
    school_metrics = build_school_metrics(conn)
    lea_metrics = build_lea_metrics(school_metrics)

    replace_table(conn, "analysis", "metrics_school", school_metrics)
    replace_table(conn, "analysis", "metrics_lea", lea_metrics)

    return school_metrics, lea_metrics
