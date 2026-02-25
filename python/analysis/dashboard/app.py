from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

PYTHON_DIR = Path(__file__).resolve().parents[2]
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

from analysis.config import DATA_EXPORT_DIR


@st.cache_data
def load_data() -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
]:
    school = pd.read_csv(DATA_EXPORT_DIR / "metrics_school.csv", low_memory=False)
    lea = pd.read_csv(DATA_EXPORT_DIR / "metrics_lea.csv", low_memory=False)
    performance = pd.read_csv(DATA_EXPORT_DIR / "model_performance.csv", low_memory=False)
    state_profiles = pd.read_csv(DATA_EXPORT_DIR / "explore_state_profiles.csv", low_memory=False)
    archetypes = pd.read_csv(DATA_EXPORT_DIR / "explore_archetypes_summary.csv", low_memory=False)
    peer = pd.read_csv(DATA_EXPORT_DIR / "explore_lea_peer_benchmarks.csv", low_memory=False)
    consumer_state = pd.read_csv(
        DATA_EXPORT_DIR / "explore_consumer_state_scorecard.csv", low_memory=False
    )
    consumer_lea = pd.read_csv(
        DATA_EXPORT_DIR / "explore_consumer_lea_spotlight.csv", low_memory=False
    )
    return school, lea, performance, state_profiles, archetypes, peer, consumer_state, consumer_lea


def main() -> None:
    st.set_page_config(page_title="CRDC Deep Analysis", layout="wide")
    st.title("CRDC 2021-22: Deep Analysis Dashboard")

    (
        school,
        lea,
        performance,
        state_profiles,
        archetypes,
        peer,
        consumer_state,
        consumer_lea,
    ) = load_data()

    states = ["All"] + sorted(x for x in school["lea_state"].dropna().unique())
    selected_state = st.sidebar.selectbox("State", states)
    levels = ["All"] + sorted(x for x in school["school_level"].dropna().unique())
    selected_level = st.sidebar.selectbox("School level", levels)

    filt = school.copy()
    if selected_state != "All":
        filt = filt[filt["lea_state"] == selected_state]
    if selected_level != "All":
        filt = filt[filt["school_level"] == selected_level]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Schools", f"{len(filt):,}")
    c2.metric("Avg Opportunity Index", f"{filt['opportunity_index'].mean():.2f}")
    c3.metric("Avg Discipline Event Rate", f"{filt['discipline_event_rate'].mean():.2f}")
    c4.metric("Avg STEM Access Index", f"{filt['stem_access_index'].mean():.2f}")

    tab_core, tab_archetypes, tab_peer, tab_consumer = st.tabs(
        [
            "Core Relationships",
            "School Archetypes",
            "Peer Benchmarking",
            "Consumer Scorecards",
        ]
    )

    with tab_core:
        st.subheader("Support vs Discipline")
        fig = px.scatter(
            filt.sample(min(12000, len(filt)), random_state=42),
            x="support_index",
            y="discipline_event_rate",
            color="digital_access_index",
            hover_data=["lea_state", "lea_name", "sch_name"],
        )
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Digital Access vs STEM Access")
        fig2 = px.scatter(
            filt.sample(min(12000, len(filt)), random_state=42),
            x="digital_access_index",
            y="stem_access_index",
            color="support_index",
            hover_data=["lea_state", "lea_name", "sch_name"],
        )
        st.plotly_chart(fig2, use_container_width=True)

        st.subheader("Opportunity Distribution by Support Tier")
        fig3 = px.box(
            filt,
            x="support_tier",
            y="opportunity_index",
            color="digital_tier",
            category_orders={"support_tier": ["low", "mid", "high"]},
        )
        st.plotly_chart(fig3, use_container_width=True)

        st.subheader("Top LEAs by Opportunity")
        lea_view = lea.copy()
        if selected_state != "All":
            lea_view = lea_view[lea_view["lea_state"] == selected_state]
        st.dataframe(
            lea_view.sort_values("opportunity_index", ascending=False)
            .head(50)
            [[
                "lea_state",
                "lea_name",
                "schools",
                "opportunity_index",
                "discipline_event_rate",
                "ap_enrollment_rate",
                "digital_access_index",
            ]],
            use_container_width=True,
        )

        st.subheader("State Readiness Profiles")
        st.dataframe(
            state_profiles.sort_values("policy_readiness_score", ascending=False)
            [[
                "lea_state",
                "state_profile",
                "policy_readiness_score",
                "opportunity_index",
                "discipline_event_rate",
                "digital_access_index",
                "support_index",
            ]],
            use_container_width=True,
        )

    with tab_archetypes:
        st.subheader("Archetype Distribution")
        fig4 = px.bar(
            archetypes.sort_values("schools", ascending=False),
            x="archetype_label",
            y="schools",
            color="opportunity_index",
            title="School Counts by Archetype",
        )
        fig4.update_layout(xaxis_title="Archetype", yaxis_title="Schools")
        st.plotly_chart(fig4, use_container_width=True)

        st.subheader("Archetype Summary")
        st.dataframe(
            archetypes.sort_values("schools", ascending=False)
            [[
                "archetype_id",
                "archetype_label",
                "schools",
                "opportunity_index",
                "discipline_event_rate",
                "support_index",
                "digital_access_index",
                "stem_access_index",
            ]],
            use_container_width=True,
        )

    with tab_peer:
        metric = st.selectbox(
            "Peer metric",
            sorted(peer["metric"].dropna().unique()),
            index=0,
        )
        peer_view = peer[peer["metric"] == metric].copy()
        if selected_state != "All":
            peer_view = peer_view[peer_view["lea_state"] == selected_state]

        st.subheader("Top LEAs vs Size-Band State Peers")
        top_peer = peer_view.sort_values("delta_vs_state_size_peer", ascending=False).head(25)
        st.dataframe(
            top_peer[
                [
                    "lea_state",
                    "lea_name",
                    "metric",
                    "value",
                    "state_size_median",
                    "delta_vs_state_size_peer",
                    "delta_vs_national_size_peer",
                ]
            ],
            use_container_width=True,
        )

        st.subheader("Bottom LEAs vs Size-Band State Peers")
        bottom_peer = peer_view.sort_values("delta_vs_state_size_peer", ascending=True).head(25)
        st.dataframe(
            bottom_peer[
                [
                    "lea_state",
                    "lea_name",
                    "metric",
                    "value",
                    "state_size_median",
                    "delta_vs_state_size_peer",
                    "delta_vs_national_size_peer",
                ]
            ],
            use_container_width=True,
        )

    with tab_consumer:
        st.subheader("State Consumer Scorecard")
        st.dataframe(
            consumer_state[
                [
                    "lea_state",
                    "consumer_grade",
                    "headline",
                    "policy_readiness_score",
                    "discipline_level",
                ]
            ].sort_values(["consumer_grade", "policy_readiness_score"], ascending=[True, False]),
            use_container_width=True,
        )

        st.subheader("LEA Spotlight Segments")
        lea_consumer_view = consumer_lea.copy()
        if selected_state != "All":
            lea_consumer_view = lea_consumer_view[
                lea_consumer_view["lea_state"] == selected_state
            ]

        fig5 = px.bar(
            lea_consumer_view.groupby("consumer_segment", dropna=False)
            .size()
            .reset_index(name="lea_count")
            .sort_values("lea_count", ascending=False),
            x="consumer_segment",
            y="lea_count",
            title="LEA Count by Consumer Segment",
        )
        st.plotly_chart(fig5, use_container_width=True)

        st.dataframe(
            lea_consumer_view[
                [
                    "lea_state",
                    "lea_name",
                    "consumer_segment",
                    "consumer_note",
                    "opportunity_index",
                    "discipline_event_rate",
                    "ap_enrollment_rate",
                ]
            ]
            .sort_values(["consumer_segment", "opportunity_index"], ascending=[True, False])
            .head(200),
            use_container_width=True,
        )

    st.subheader("Model Performance Snapshot")
    st.dataframe(performance.sort_values(["task", "model", "metric"]))


if __name__ == "__main__":
    main()
