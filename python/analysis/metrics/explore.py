from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import psycopg
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from analysis.db import replace_table


@dataclass(frozen=True)
class ExplorationOutputs:
    state_profiles: pd.DataFrame
    quadrants_state: pd.DataFrame
    quadrants_school: pd.DataFrame
    archetypes_school: pd.DataFrame
    archetypes_summary: pd.DataFrame
    lea_peer_benchmarks: pd.DataFrame
    consumer_state_scorecard: pd.DataFrame
    consumer_lea_spotlight: pd.DataFrame


def _weighted_average(group: pd.DataFrame, value_col: str, weight_col: str = "total_enrollment") -> float:
    values = pd.to_numeric(group[value_col], errors="coerce")
    weights = pd.to_numeric(group[weight_col], errors="coerce").fillna(0) + 1
    valid = values.notna()
    if not valid.any():
        return float("nan")
    return float(np.average(values[valid], weights=weights[valid]))


def build_state_profiles(school_metrics: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, float | str]] = []

    for state, group in school_metrics.groupby("lea_state", dropna=False):
        rows.append(
            {
                "lea_state": state,
                "schools": int(len(group)),
                "leas": int(group["leaid"].nunique(dropna=True)),
                "enrollment": float(pd.to_numeric(group["total_enrollment"], errors="coerce").sum()),
                "opportunity_index": _weighted_average(group, "opportunity_index"),
                "stem_access_index": _weighted_average(group, "stem_access_index"),
                "discipline_event_rate": _weighted_average(group, "discipline_event_rate"),
                "digital_access_index": _weighted_average(group, "digital_access_index"),
                "support_index": _weighted_average(group, "support_index"),
                "gifted_enrollment_rate": _weighted_average(group, "gifted_enrollment_rate"),
                "representation_gap_idea": _weighted_average(group, "representation_gap_idea"),
                "representation_gap_ell": _weighted_average(group, "representation_gap_ell"),
            }
        )

    out = pd.DataFrame(rows)

    for col in [
        "opportunity_index",
        "stem_access_index",
        "digital_access_index",
        "support_index",
        "gifted_enrollment_rate",
    ]:
        out[f"{col}_pctile"] = out[col].rank(method="average", pct=True)

    out["discipline_event_rate_pctile_low_to_high"] = (
        1 - out["discipline_event_rate"].rank(method="average", pct=True)
    )

    out["policy_readiness_score"] = (
        out["opportunity_index_pctile"]
        + out["stem_access_index_pctile"]
        + out["digital_access_index_pctile"]
        + out["support_index_pctile"]
        + out["discipline_event_rate_pctile_low_to_high"]
    ) / 5

    out["state_profile"] = np.select(
        [
            (out["policy_readiness_score"] >= 0.8),
            (out["policy_readiness_score"] >= 0.6),
            (out["policy_readiness_score"] >= 0.4),
            (out["policy_readiness_score"] >= 0.2),
        ],
        [
            "Opportunity Leading",
            "Strong Momentum",
            "Mixed Conditions",
            "Needs Targeted Support",
        ],
        default="High Support Need",
    )

    return out.sort_values("policy_readiness_score", ascending=False)


def build_quadrants(school_metrics: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    frame = school_metrics.copy()
    opp_median = frame["opportunity_index"].median()
    disc_median = frame["discipline_event_rate"].median()

    frame["opportunity_discipline_quadrant"] = np.select(
        [
            (frame["opportunity_index"] >= opp_median)
            & (frame["discipline_event_rate"] < disc_median),
            (frame["opportunity_index"] >= opp_median)
            & (frame["discipline_event_rate"] >= disc_median),
            (frame["opportunity_index"] < opp_median)
            & (frame["discipline_event_rate"] < disc_median),
        ],
        [
            "High Opportunity / Lower Discipline",
            "High Opportunity / Higher Discipline",
            "Lower Opportunity / Lower Discipline",
        ],
        default="Lower Opportunity / Higher Discipline",
    )

    state = (
        frame.groupby(["lea_state", "opportunity_discipline_quadrant"], dropna=False)
        .agg(
            schools=("combokey", "count"),
            enrollment=("total_enrollment", "sum"),
            avg_support_index=("support_index", "mean"),
            avg_digital_access_index=("digital_access_index", "mean"),
        )
        .reset_index()
    )

    return state, frame[
        [
            "combokey",
            "leaid",
            "schid",
            "lea_state",
            "lea_name",
            "sch_name",
            "opportunity_index",
            "discipline_event_rate",
            "opportunity_discipline_quadrant",
        ]
    ]


def _assign_archetype_labels(summary: pd.DataFrame) -> pd.DataFrame:
    med_opp = summary["opportunity_index"].median()
    med_disc = summary["discipline_event_rate"].median()
    med_support = summary["support_index"].median()
    med_digital = summary["digital_access_index"].median()

    labels: list[str] = []
    for _, row in summary.iterrows():
        if row["opportunity_index"] >= med_opp and row["discipline_event_rate"] < med_disc:
            labels.append("Opportunity-Rich / Lower Discipline")
        elif row["opportunity_index"] < med_opp and row["discipline_event_rate"] >= med_disc:
            labels.append("Opportunity-Constrained / Higher Discipline")
        elif row["support_index"] >= med_support and row["digital_access_index"] < med_digital:
            labels.append("Support-Forward / Digital Constraints")
        elif row["support_index"] < med_support and row["digital_access_index"] >= med_digital:
            labels.append("Digital-Forward / Support Constraints")
        elif row["representation_gap_idea"] > 0:
            labels.append("IDEA-Positive Representation Profile")
        else:
            labels.append("Mixed Middle Profile")

    summary = summary.copy()
    summary["archetype_label"] = labels
    return summary


def build_archetypes(school_metrics: pd.DataFrame, n_clusters: int = 6) -> tuple[pd.DataFrame, pd.DataFrame]:
    features = [
        "opportunity_index",
        "discipline_event_rate",
        "support_index",
        "digital_access_index",
        "stem_access_index",
        "gifted_enrollment_rate",
        "representation_gap_idea",
        "representation_gap_ell",
    ]

    frame = school_metrics.copy()
    X = frame[features].apply(pd.to_numeric, errors="coerce")
    X = X.fillna(X.median())

    scaler = StandardScaler()
    scaled = scaler.fit_transform(X)

    model = KMeans(n_clusters=n_clusters, random_state=42, n_init="auto")
    frame["archetype_id"] = model.fit_predict(scaled)

    summary = (
        frame.groupby("archetype_id", dropna=False)
        .agg(
            schools=("combokey", "count"),
            enrollment=("total_enrollment", "sum"),
            opportunity_index=("opportunity_index", "mean"),
            discipline_event_rate=("discipline_event_rate", "mean"),
            support_index=("support_index", "mean"),
            digital_access_index=("digital_access_index", "mean"),
            stem_access_index=("stem_access_index", "mean"),
            gifted_enrollment_rate=("gifted_enrollment_rate", "mean"),
            representation_gap_idea=("representation_gap_idea", "mean"),
            representation_gap_ell=("representation_gap_ell", "mean"),
        )
        .reset_index()
    )

    summary = _assign_archetype_labels(summary)
    frame = frame.merge(
        summary[["archetype_id", "archetype_label"]],
        on="archetype_id",
        how="left",
    )

    school = frame[
        [
            "combokey",
            "leaid",
            "schid",
            "lea_state",
            "lea_name",
            "sch_name",
            "school_level",
            "archetype_id",
            "archetype_label",
            "opportunity_index",
            "discipline_event_rate",
            "support_index",
            "digital_access_index",
            "stem_access_index",
            "gifted_enrollment_rate",
        ]
    ]

    return school, summary


def build_lea_peer_benchmarks(lea_metrics: pd.DataFrame) -> pd.DataFrame:
    frame = lea_metrics.copy()

    frame["size_band"] = pd.qcut(
        pd.to_numeric(frame["total_enrollment"], errors="coerce"),
        q=10,
        labels=False,
        duplicates="drop",
    )

    metric_cols = [
        "opportunity_index",
        "discipline_event_rate",
        "ap_enrollment_rate",
        "digital_access_index",
        "support_index",
        "gifted_enrollment_rate",
    ]

    long = frame.melt(
        id_vars=["leaid", "lea_state", "lea_name", "size_band"],
        value_vars=metric_cols,
        var_name="metric",
        value_name="value",
    )

    state_peer = (
        long.groupby(["lea_state", "size_band", "metric"], dropna=False)["value"]
        .median()
        .rename("state_size_median")
        .reset_index()
    )
    national_peer = (
        long.groupby(["size_band", "metric"], dropna=False)["value"]
        .median()
        .rename("national_size_median")
        .reset_index()
    )

    out = long.merge(state_peer, on=["lea_state", "size_band", "metric"], how="left")
    out = out.merge(national_peer, on=["size_band", "metric"], how="left")
    out["delta_vs_state_size_peer"] = out["value"] - out["state_size_median"]
    out["delta_vs_national_size_peer"] = out["value"] - out["national_size_median"]

    return out


def build_consumer_state_scorecard(state_profiles: pd.DataFrame) -> pd.DataFrame:
    frame = state_profiles.copy()

    frame["consumer_grade"] = pd.cut(
        frame["policy_readiness_score"],
        bins=[-np.inf, 0.3, 0.45, 0.6, 0.75, np.inf],
        labels=["F", "D", "C", "B", "A"],
    ).astype(str)

    frame["headline"] = np.select(
        [
            frame["consumer_grade"] == "A",
            frame["consumer_grade"] == "B",
            frame["consumer_grade"] == "C",
            frame["consumer_grade"].isin(["D", "F"]),
        ],
        [
            "Strong overall student opportunity conditions",
            "Above-average opportunity with some unevenness",
            "Mixed outcomes and uneven access",
            "High need for targeted policy support",
        ],
        default="Mixed outcomes",
    )

    frame["discipline_level"] = pd.cut(
        frame["discipline_event_rate"],
        bins=[-np.inf, 4, 8, 12, np.inf],
        labels=["Lower", "Moderate", "Elevated", "High"],
    ).astype(str)

    cols = [
        "lea_state",
        "consumer_grade",
        "headline",
        "policy_readiness_score",
        "opportunity_index",
        "discipline_event_rate",
        "discipline_level",
        "digital_access_index",
        "support_index",
    ]
    return frame[cols].sort_values("policy_readiness_score", ascending=False)


def build_consumer_lea_spotlight(lea_metrics: pd.DataFrame) -> pd.DataFrame:
    frame = lea_metrics.copy()

    opp_hi = frame["opportunity_index"].quantile(0.75)
    opp_lo = frame["opportunity_index"].quantile(0.25)
    disc_hi = frame["discipline_event_rate"].quantile(0.75)
    disc_lo = frame["discipline_event_rate"].quantile(0.25)

    frame["consumer_segment"] = np.select(
        [
            (frame["opportunity_index"] >= opp_hi)
            & (frame["discipline_event_rate"] <= disc_lo),
            (frame["opportunity_index"] <= opp_lo)
            & (frame["discipline_event_rate"] >= disc_hi),
            (frame["opportunity_index"] >= opp_hi)
            & (frame["discipline_event_rate"] >= disc_hi),
            (frame["opportunity_index"] <= opp_lo)
            & (frame["discipline_event_rate"] <= disc_lo),
        ],
        [
            "Opportunity Leaders",
            "Priority Support",
            "High Opportunity / High Discipline",
            "Developing / Lower Discipline",
        ],
        default="Middle Band",
    )

    frame["consumer_note"] = np.select(
        [
            frame["consumer_segment"] == "Opportunity Leaders",
            frame["consumer_segment"] == "Priority Support",
            frame["consumer_segment"] == "High Opportunity / High Discipline",
            frame["consumer_segment"] == "Developing / Lower Discipline",
        ],
        [
            "High student opportunity and comparatively lower discipline pressure",
            "Lower opportunity paired with higher discipline burden",
            "Strong access indicators but discipline pressures remain high",
            "Lower opportunity but relatively lower discipline burden",
        ],
        default="Broadly average profile",
    )

    cols = [
        "leaid",
        "lea_state",
        "lea_name",
        "schools",
        "total_enrollment",
        "consumer_segment",
        "consumer_note",
        "opportunity_index",
        "discipline_event_rate",
        "ap_enrollment_rate",
        "digital_access_index",
        "support_index",
    ]
    return frame[cols].sort_values(["consumer_segment", "opportunity_index"], ascending=[True, False])


def materialize_exploration(
    conn: psycopg.Connection,
    school_metrics: pd.DataFrame,
    lea_metrics: pd.DataFrame,
) -> ExplorationOutputs:
    state_profiles = build_state_profiles(school_metrics)
    quadrants_state, quadrants_school = build_quadrants(school_metrics)
    archetypes_school, archetypes_summary = build_archetypes(school_metrics)
    lea_peer_benchmarks = build_lea_peer_benchmarks(lea_metrics)
    consumer_state_scorecard = build_consumer_state_scorecard(state_profiles)
    consumer_lea_spotlight = build_consumer_lea_spotlight(lea_metrics)

    replace_table(conn, "analysis", "explore_state_profiles", state_profiles)
    replace_table(conn, "analysis", "explore_quadrants_state", quadrants_state)
    replace_table(conn, "analysis", "explore_quadrants_school", quadrants_school)
    replace_table(conn, "analysis", "explore_archetypes_school", archetypes_school)
    replace_table(conn, "analysis", "explore_archetypes_summary", archetypes_summary)
    replace_table(conn, "analysis", "explore_lea_peer_benchmarks", lea_peer_benchmarks)
    replace_table(conn, "analysis", "explore_consumer_state_scorecard", consumer_state_scorecard)
    replace_table(conn, "analysis", "explore_consumer_lea_spotlight", consumer_lea_spotlight)

    return ExplorationOutputs(
        state_profiles=state_profiles,
        quadrants_state=quadrants_state,
        quadrants_school=quadrants_school,
        archetypes_school=archetypes_school,
        archetypes_summary=archetypes_summary,
        lea_peer_benchmarks=lea_peer_benchmarks,
        consumer_state_scorecard=consumer_state_scorecard,
        consumer_lea_spotlight=consumer_lea_spotlight,
    )
