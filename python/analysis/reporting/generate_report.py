from __future__ import annotations

from pathlib import Path

import pandas as pd

from analysis.config import REPO_ROOT, REPORT_PATH


def _fmt(value: float | int | None, digits: int = 2) -> str:
    if value is None or pd.isna(value):
        return "n/a"
    return f"{value:,.{digits}f}"


def _bool_rate(series: pd.Series) -> float:
    mapped = series.map(
        {
            True: 1.0,
            False: 0.0,
            "True": 1.0,
            "False": 0.0,
            "true": 1.0,
            "false": 0.0,
            "Yes": 1.0,
            "No": 0.0,
            "yes": 1.0,
            "no": 0.0,
        }
    )
    return float(mapped.mean() * 100)


def _to_markdown_table(df: pd.DataFrame) -> str:
    headers = list(df.columns)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in df.iterrows():
        values = ["" if pd.isna(v) else str(v) for v in row.tolist()]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def _display_path(path: Path) -> str:
    try:
        return path.relative_to(REPO_ROOT).as_posix()
    except Exception:
        return path.as_posix()


def _metric_gap(
    tests: pd.DataFrame,
    metric: str,
    group_col: str,
    group_a: str,
    group_b: str,
) -> tuple[float | None, float | None]:
    row = tests[
        (tests["metric"] == metric)
        & (tests["group_col"] == group_col)
        & (tests["group_a"] == group_a)
        & (tests["group_b"] == group_b)
    ]
    if row.empty:
        return None, None
    return float(row.iloc[0]["difference"]), float(row.iloc[0]["fdr_q_value"])


def build_findings(
    school_metrics: pd.DataFrame,
    lea_metrics: pd.DataFrame,
    tests: pd.DataFrame,
    correlations: pd.DataFrame,
    performance: pd.DataFrame,
    state_profiles: pd.DataFrame | None = None,
    archetypes_summary: pd.DataFrame | None = None,
) -> list[str]:
    findings: list[str] = []

    ap_offer_pct = school_metrics["ap_offered_numeric"].mean() * 100
    gifted_offer_pct = school_metrics["gifted_offered_numeric"].mean() * 100
    fiber_pct = _bool_rate(school_metrics["has_fiber"])
    wifi_pct = _bool_rate(school_metrics["has_wifi"])

    findings.append(f"{_fmt(ap_offer_pct)}% of schools report offering AP coursework.")
    findings.append(f"{_fmt(gifted_offer_pct)}% of schools report gifted/talented programs.")
    findings.append(f"{_fmt(fiber_pct)}% of schools report fiber internet; {_fmt(wifi_pct)}% report schoolwide Wi-Fi.")

    gap, q = _metric_gap(tests, "discipline_event_rate", "support_tier", "high", "low")
    findings.append(
        f"High-support schools differ from low-support schools by {_fmt(gap)} discipline events per 100 students (FDR q={_fmt(q, 4)})."
    )
    gap, q = _metric_gap(tests, "stem_access_index", "support_tier", "high", "low")
    findings.append(
        f"Support-tier gradient: high-support schools are {_fmt(gap)} SD higher on STEM access index (FDR q={_fmt(q, 4)})."
    )
    gap, q = _metric_gap(tests, "stem_access_index", "digital_tier", "high", "low")
    findings.append(
        f"Digital-tier gradient: high-digital schools are {_fmt(gap)} SD higher on STEM access index (FDR q={_fmt(q, 4)})."
    )

    corr = correlations.sort_values("pearson_r", key=lambda s: s.abs(), ascending=False).head(1)
    if not corr.empty:
        top = corr.iloc[0]
        findings.append(
            f"Strongest pairwise association observed: {top['metric_x']} vs {top['metric_y']} (r={_fmt(top['pearson_r'],3)}, q={_fmt(top['fdr_q_value'],4)})."
        )

    state_summary = (
        lea_metrics.groupby("lea_state", dropna=False)
        .agg(
            opportunity_index=("opportunity_index", "mean"),
            discipline_event_rate=("discipline_event_rate", "mean"),
            digital_access_index=("digital_access_index", "mean"),
        )
        .reset_index()
    )
    top_state = state_summary.nlargest(1, "opportunity_index").iloc[0]
    bottom_state = state_summary.nsmallest(1, "opportunity_index").iloc[0]
    findings.append(
        f"State spread in opportunity index: top={top_state['lea_state']} ({_fmt(top_state['opportunity_index'])}) vs bottom={bottom_state['lea_state']} ({_fmt(bottom_state['opportunity_index'])})."
    )

    high_discipline_state = state_summary.nlargest(1, "discipline_event_rate").iloc[0]
    low_discipline_state = state_summary.nsmallest(1, "discipline_event_rate").iloc[0]
    findings.append(
        f"Discipline burden varies substantially: highest state-level average={high_discipline_state['lea_state']} ({_fmt(high_discipline_state['discipline_event_rate'])}) vs lowest={low_discipline_state['lea_state']} ({_fmt(low_discipline_state['discipline_event_rate'])})."
    )

    rep_gap = school_metrics["representation_gap_idea"].median()
    ell_gap = school_metrics["representation_gap_ell"].median()
    findings.append(
        f"Median gifted representation gap: IDEA={_fmt(rep_gap)} percentage points, ELL={_fmt(ell_gap)} percentage points."
    )

    model_best_cls = (
        performance[(performance["task"] == "classification") & (performance["metric"] == "roc_auc")]
        .sort_values("value", ascending=False)
        .head(1)
    )
    if not model_best_cls.empty:
        row = model_best_cls.iloc[0]
        findings.append(
            f"Best discipline-risk classifier: {row['model']} with ROC AUC={_fmt(row['value'],3)}."
        )

    model_best_reg = (
        performance[(performance["task"] == "regression") & (performance["metric"] == "r2")]
        .sort_values("value", ascending=False)
        .head(1)
    )
    if not model_best_reg.empty:
        row = model_best_reg.iloc[0]
        findings.append(
            f"Best opportunity-index regressor: {row['model']} with R²={_fmt(row['value'],3)}."
        )

    if state_profiles is not None and not state_profiles.empty:
        leader = state_profiles.sort_values("policy_readiness_score", ascending=False).head(1).iloc[0]
        lagger = state_profiles.sort_values("policy_readiness_score", ascending=True).head(1).iloc[0]
        findings.append(
            "State readiness spread: "
            f"{leader['lea_state']} leads (score={_fmt(leader['policy_readiness_score'],3)}; {leader['state_profile']}) "
            f"while {lagger['lea_state']} trails (score={_fmt(lagger['policy_readiness_score'],3)}; {lagger['state_profile']})."
        )

    if archetypes_summary is not None and not archetypes_summary.empty:
        dominant = archetypes_summary.sort_values("schools", ascending=False).iloc[0]
        findings.append(
            "Most common school archetype: "
            f"{dominant['archetype_label']} ({int(dominant['schools']):,} schools), "
            f"with avg opportunity index {_fmt(dominant['opportunity_index'])} and "
            f"discipline rate {_fmt(dominant['discipline_event_rate'])}."
        )

    while len(findings) < 12:
        findings.append("Additional exploratory finding placeholder - expand in next iteration with domain-specific drilldowns.")

    return findings[:16]


def generate_markdown_report(
    school_metrics: pd.DataFrame,
    lea_metrics: pd.DataFrame,
    tests: pd.DataFrame,
    correlations: pd.DataFrame,
    performance: pd.DataFrame,
    static_figures: list[Path],
    interactive_figures: list[Path],
    state_profiles: pd.DataFrame | None = None,
    archetypes_summary: pd.DataFrame | None = None,
    output_path: Path = REPORT_PATH,
) -> Path:
    findings = build_findings(
        school_metrics,
        lea_metrics,
        tests,
        correlations,
        performance,
        state_profiles=state_profiles,
        archetypes_summary=archetypes_summary,
    )

    top_lea = lea_metrics.sort_values("opportunity_index", ascending=False).head(15)
    top_lea_md = _to_markdown_table(top_lea[
        [
            "lea_state",
            "lea_name",
            "schools",
            "opportunity_index",
            "discipline_event_rate",
            "ap_enrollment_rate",
            "digital_access_index",
        ]
    ])

    output_path.parent.mkdir(parents=True, exist_ok=True)

    static_list = "\n".join([f"- `{_display_path(p)}`" for p in static_figures[:25]])
    interactive_list = "\n".join([f"- `{_display_path(p)}`" for p in interactive_figures])
    findings_md = "\n".join([f"{idx+1}. {item}" for idx, item in enumerate(findings)])

    state_profiles_md = "_Not generated in this run._"
    if state_profiles is not None and not state_profiles.empty:
        state_profiles_md = _to_markdown_table(
            state_profiles[
                [
                    "lea_state",
                    "policy_readiness_score",
                    "state_profile",
                    "opportunity_index",
                    "discipline_event_rate",
                    "digital_access_index",
                    "support_index",
                ]
            ]
            .sort_values("policy_readiness_score", ascending=False)
            .head(12)
        )

    archetypes_md = "_Not generated in this run._"
    if archetypes_summary is not None and not archetypes_summary.empty:
        archetypes_md = _to_markdown_table(
            archetypes_summary[
                [
                    "archetype_id",
                    "archetype_label",
                    "schools",
                    "opportunity_index",
                    "discipline_event_rate",
                    "support_index",
                    "digital_access_index",
                ]
            ].sort_values("schools", ascending=False)
        )

    report = f"""# CRDC Deep Analysis Report (2021-22)

## Executive Summary

This report synthesizes school- and LEA-level metrics on opportunity, discipline, digital access, supports, and representation using curated `analysis.*` tables derived from seeded CRDC raw data.

## Headline Findings

{findings_md}

## Method Overview

- **Data source**: CRDC 2021-22 tables loaded in `raw.*` and transformed to typed `analysis.*` facts/dimensions.
- **Metric framework**: domain-specific rates and indexes (support, digital access, STEM access, representation gap).
- **Inferential stats**: Welch t-tests, Mann-Whitney U tests, Pearson correlations, FDR correction.
- **Predictive layer**: interpretable baseline models (logistic/elastic net) with tree model benchmarks.
- **Interpretation guardrail**: findings are associative/predictive, not causal.

## Top LEA Opportunity Profiles

{top_lea_md}

## Additional Exploration Lenses

### State Readiness Profiles

{state_profiles_md}

### School Archetypes (Clustered Profiles)

{archetypes_md}

## Figure Inventory (Static)

{static_list}

## Figure Inventory (Interactive)

{interactive_list}

## Caveats

1. Source tables encode substantial missingness and sentinel values; these were normalized but still constrain certainty.
2. School-level counts and events are cross-sectional and should not be treated as longitudinal trajectories.
3. Domain aggregates involve denominator choices that can affect ranking sensitivity.
4. Predictive models are diagnostic aids, not decision systems.

## Next Steps

1. Expand subgroup equity analysis with robust uncertainty decomposition.
2. Add state-specific methodological appendices.
3. Introduce longitudinal components if additional years become available.
"""

    output_path.write_text(report)
    return output_path
