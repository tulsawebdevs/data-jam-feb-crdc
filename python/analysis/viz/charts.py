from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import seaborn as sns

from analysis.config import FIGURES_INTERACTIVE_DIR, FIGURES_STATIC_DIR
from analysis.utils import ensure_dirs


sns.set_theme(style="whitegrid")


def _save_fig(name: str) -> Path:
    path = FIGURES_STATIC_DIR / f"{name}.png"
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()
    return path


def generate_static_figures(school_metrics: pd.DataFrame, lea_metrics: pd.DataFrame) -> list[Path]:
    ensure_dirs([FIGURES_STATIC_DIR])
    outputs: list[Path] = []

    distribution_metrics = [
        "ap_enrollment_rate",
        "calculus_enrollment_rate",
        "cs_enrollment_rate",
        "data_science_enrollment_rate",
        "discipline_event_rate",
        "days_missed_per_student",
        "support_index",
        "digital_access_index",
        "gifted_enrollment_rate",
        "representation_gap_idea",
    ]
    for metric in distribution_metrics:
        plt.figure(figsize=(8, 4.8))
        sns.histplot(school_metrics[metric], kde=True, bins=40)
        plt.title(f"Distribution: {metric}")
        plt.xlabel(metric)
        outputs.append(_save_fig(f"dist_{metric}"))

    box_specs = [
        ("support_tier", "stem_access_index"),
        ("support_tier", "discipline_event_rate"),
        ("support_tier", "opportunity_index"),
        ("support_tier", "gifted_enrollment_rate"),
        ("digital_tier", "stem_access_index"),
        ("digital_tier", "discipline_event_rate"),
        ("digital_tier", "days_missed_per_student"),
        ("digital_tier", "opportunity_index"),
    ]
    for group_col, metric in box_specs:
        plt.figure(figsize=(7.5, 4.5))
        sns.boxplot(data=school_metrics, x=group_col, y=metric, order=["low", "mid", "high"])
        plt.title(f"{metric} by {group_col}")
        outputs.append(_save_fig(f"box_{group_col}_{metric}"))

    scatter_specs = [
        ("support_index", "discipline_event_rate", "digital_access_index"),
        ("support_index", "stem_access_index", "digital_access_index"),
        ("digital_access_index", "stem_access_index", "support_index"),
        ("digital_access_index", "discipline_event_rate", "support_index"),
    ]
    for x, y, hue in scatter_specs:
        plt.figure(figsize=(7.5, 5.5))
        sns.scatterplot(
            data=school_metrics.sample(min(15000, len(school_metrics)), random_state=42),
            x=x,
            y=y,
            hue=hue,
            alpha=0.45,
            linewidth=0,
            palette="viridis",
        )
        plt.title(f"{y} vs {x}")
        outputs.append(_save_fig(f"scatter_{x}_vs_{y}"))

    state_summary = (
        lea_metrics.groupby("lea_state", dropna=False)
        .agg(
            opportunity_index=("opportunity_index", "mean"),
            discipline_event_rate=("discipline_event_rate", "mean"),
            digital_access_index=("digital_access_index", "mean"),
            support_index=("support_index", "mean"),
            ap_enrollment_rate=("ap_enrollment_rate", "mean"),
            representation_gap_idea=("representation_gap_idea", "mean"),
        )
        .reset_index()
    )

    state_bar_specs = [
        "opportunity_index",
        "discipline_event_rate",
        "digital_access_index",
        "support_index",
        "ap_enrollment_rate",
        "representation_gap_idea",
    ]
    for metric in state_bar_specs:
        top = state_summary.nlargest(10, metric)
        plt.figure(figsize=(8.5, 5.2))
        sns.barplot(data=top, x=metric, y="lea_state", orient="h")
        plt.title(f"Top states by {metric}")
        outputs.append(_save_fig(f"state_top_{metric}"))

    corr_cols = [
        "stem_access_index",
        "discipline_event_rate",
        "days_missed_per_student",
        "support_index",
        "digital_access_index",
        "gifted_enrollment_rate",
        "representation_gap_idea",
        "representation_gap_ell",
        "opportunity_index",
    ]
    plt.figure(figsize=(9, 7))
    sns.heatmap(school_metrics[corr_cols].corr(), cmap="coolwarm", center=0, annot=False)
    plt.title("Metric Correlation Heatmap")
    outputs.append(_save_fig("corr_heatmap_metrics"))

    return outputs


def generate_interactive_figures(
    school_metrics: pd.DataFrame,
    lea_metrics: pd.DataFrame,
) -> list[Path]:
    ensure_dirs([FIGURES_INTERACTIVE_DIR])

    sample = school_metrics.sample(min(25000, len(school_metrics)), random_state=42)
    outputs: list[Path] = []

    fig1 = px.scatter(
        sample,
        x="support_index",
        y="discipline_event_rate",
        color="digital_access_index",
        hover_data=["lea_state", "lea_name", "sch_name"],
        title="Support vs Discipline (colored by Digital Access)",
    )
    p1 = FIGURES_INTERACTIVE_DIR / "support_vs_discipline.html"
    fig1.write_html(p1)
    outputs.append(p1)

    fig2 = px.scatter(
        sample,
        x="digital_access_index",
        y="stem_access_index",
        color="support_index",
        hover_data=["lea_state", "lea_name", "sch_name"],
        title="Digital Access vs STEM Access (colored by Support)",
    )
    p2 = FIGURES_INTERACTIVE_DIR / "digital_vs_stem.html"
    fig2.write_html(p2)
    outputs.append(p2)

    state_summary = (
        lea_metrics.groupby("lea_state", dropna=False)
        .agg(
            opportunity_index=("opportunity_index", "mean"),
            discipline_event_rate=("discipline_event_rate", "mean"),
            digital_access_index=("digital_access_index", "mean"),
        )
        .reset_index()
    )
    fig3 = px.bar(
        state_summary.sort_values("opportunity_index", ascending=False).head(20),
        x="lea_state",
        y="opportunity_index",
        color="digital_access_index",
        title="Top 20 states by Opportunity Index",
    )
    p3 = FIGURES_INTERACTIVE_DIR / "top_states_opportunity.html"
    fig3.write_html(p3)
    outputs.append(p3)

    fig4 = px.box(
        school_metrics,
        x="support_tier",
        y="discipline_event_rate",
        color="digital_tier",
        category_orders={"support_tier": ["low", "mid", "high"]},
        title="Discipline Event Rate by Support Tier and Digital Tier",
    )
    p4 = FIGURES_INTERACTIVE_DIR / "discipline_by_tiers.html"
    fig4.write_html(p4)
    outputs.append(p4)

    fig5 = px.scatter(
        lea_metrics,
        x="ap_enrollment_rate",
        y="discipline_event_rate",
        size="schools",
        color="support_index",
        hover_data=["lea_state", "lea_name"],
        title="LEA Profile: AP Enrollment vs Discipline",
    )
    p5 = FIGURES_INTERACTIVE_DIR / "lea_ap_vs_discipline.html"
    fig5.write_html(p5)
    outputs.append(p5)

    return outputs
