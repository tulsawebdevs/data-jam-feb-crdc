from __future__ import annotations

import pandas as pd

from analysis.metrics.compute import derive_school_metrics


def test_derive_school_metrics_core_outputs() -> None:
    frame = pd.DataFrame(
        {
            "ap_students": [10.0, 5.0],
            "calculus_students": [4.0, 0.0],
            "cs_students": [2.0, 1.0],
            "data_science_students": [1.0, 0.0],
            "total_enrollment": [100.0, 50.0],
            "suspension_single_oos": [5.0, 1.0],
            "suspension_multi_oos": [2.0, 0.0],
            "suspension_iss": [3.0, 0.0],
            "expulsion_with_services": [1.0, 0.0],
            "expulsion_without_services": [0.0, 0.0],
            "referrals": [4.0, 1.0],
            "arrests": [1.0, 0.0],
            "days_missed": [20.0, 3.0],
            "teachers_fte": [8.0, 4.0],
            "counselors_fte": [1.0, 0.5],
            "nurses_fte": [0.5, 0.2],
            "psychologists_fte": [0.2, 0.1],
            "social_workers_fte": [0.3, 0.1],
            "has_fiber": [True, False],
            "has_wifi": [True, True],
            "school_devices_provided": [True, False],
            "student_devices_provided": [False, False],
            "gifted_students": [10.0, 2.0],
            "idea_enrollment": [15.0, 8.0],
            "gifted_idea_students": [1.0, 0.0],
            "ell_enrollment": [12.0, 5.0],
            "gifted_ell_students": [0.0, 1.0],
        }
    )

    out = derive_school_metrics(frame)

    assert "ap_enrollment_rate" in out.columns
    assert "discipline_event_rate" in out.columns
    assert "support_index" in out.columns
    assert "digital_access_index" in out.columns
    assert "opportunity_index" in out.columns

    assert round(float(out.loc[0, "ap_enrollment_rate"]), 2) == 10.0
    assert float(out.loc[0, "discipline_events"]) == 16.0
