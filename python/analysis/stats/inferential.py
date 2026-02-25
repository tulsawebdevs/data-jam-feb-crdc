from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import psycopg
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.multitest import fdrcorrection

from analysis.db import replace_table


@dataclass(frozen=True)
class InferentialResults:
    group_tests: pd.DataFrame
    correlations: pd.DataFrame
    regression_coefficients: pd.DataFrame


def _cohens_d(a: pd.Series, b: pd.Series) -> float:
    a = a.dropna()
    b = b.dropna()
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    pooled = np.sqrt(((a.var(ddof=1) * (len(a) - 1)) + (b.var(ddof=1) * (len(b) - 1))) / (len(a) + len(b) - 2))
    if pooled == 0 or np.isnan(pooled):
        return float("nan")
    return float((a.mean() - b.mean()) / pooled)


def _group_test(df: pd.DataFrame, metric: str, group_col: str, a_label: str, b_label: str) -> dict[str, float | str | int]:
    a = pd.to_numeric(df.loc[df[group_col] == a_label, metric], errors="coerce").dropna()
    b = pd.to_numeric(df.loc[df[group_col] == b_label, metric], errors="coerce").dropna()

    if len(a) < 8 or len(b) < 8:
        return {
            "metric": metric,
            "group_col": group_col,
            "group_a": a_label,
            "group_b": b_label,
            "n_a": len(a),
            "n_b": len(b),
            "mean_a": float(a.mean()) if len(a) else float("nan"),
            "mean_b": float(b.mean()) if len(b) else float("nan"),
            "difference": float("nan"),
            "cohens_d": float("nan"),
            "ttest_stat": float("nan"),
            "ttest_p_value": float("nan"),
            "mannwhitney_stat": float("nan"),
            "mannwhitney_p_value": float("nan"),
        }

    t_stat, t_p = stats.ttest_ind(a, b, equal_var=False, nan_policy="omit")
    mw_stat, mw_p = stats.mannwhitneyu(a, b, alternative="two-sided")

    return {
        "metric": metric,
        "group_col": group_col,
        "group_a": a_label,
        "group_b": b_label,
        "n_a": len(a),
        "n_b": len(b),
        "mean_a": float(a.mean()),
        "mean_b": float(b.mean()),
        "difference": float(a.mean() - b.mean()),
        "cohens_d": _cohens_d(a, b),
        "ttest_stat": float(t_stat),
        "ttest_p_value": float(t_p),
        "mannwhitney_stat": float(mw_stat),
        "mannwhitney_p_value": float(mw_p),
    }


def run_group_tests(school_metrics: pd.DataFrame) -> pd.DataFrame:
    specs = [
        ("support_tier", "high", "low", "stem_access_index"),
        ("support_tier", "high", "low", "discipline_event_rate"),
        ("support_tier", "high", "low", "opportunity_index"),
        ("support_tier", "high", "low", "gifted_enrollment_rate"),
        ("digital_tier", "high", "low", "stem_access_index"),
        ("digital_tier", "high", "low", "discipline_event_rate"),
        ("digital_tier", "high", "low", "days_missed_per_student"),
        ("digital_tier", "high", "low", "opportunity_index"),
        ("school_level", "high_or_secondary", "elementary", "stem_access_index"),
        ("school_level", "high_or_secondary", "elementary", "discipline_event_rate"),
        ("school_level", "high_or_secondary", "elementary", "gifted_enrollment_rate"),
    ]

    tests = [_group_test(school_metrics, metric, group_col, a, b) for group_col, a, b, metric in specs]
    out = pd.DataFrame(tests)

    pvals = out["mannwhitney_p_value"].astype(float)
    valid = pvals.notna()
    q_values = pd.Series(np.nan, index=out.index)
    reject = pd.Series(False, index=out.index)
    if valid.any():
        rej, qv = fdrcorrection(pvals[valid], alpha=0.05)
        q_values.loc[valid] = qv
        reject.loc[valid] = rej

    out["fdr_q_value"] = q_values
    out["reject_fdr_0_05"] = reject
    out = out.sort_values(["fdr_q_value", "mannwhitney_p_value"], na_position="last")
    return out


def run_correlations(school_metrics: pd.DataFrame) -> pd.DataFrame:
    metrics = [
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

    rows: list[dict[str, float | str]] = []
    for i, left in enumerate(metrics):
        for right in metrics[i + 1 :]:
            pair = school_metrics[[left, right]].dropna()
            if len(pair) < 20:
                rows.append(
                    {
                        "metric_x": left,
                        "metric_y": right,
                        "n": len(pair),
                        "pearson_r": float("nan"),
                        "p_value": float("nan"),
                    }
                )
                continue
            r, p = stats.pearsonr(pair[left], pair[right])
            rows.append(
                {
                    "metric_x": left,
                    "metric_y": right,
                    "n": len(pair),
                    "pearson_r": float(r),
                    "p_value": float(p),
                }
            )

    out = pd.DataFrame(rows)
    valid = out["p_value"].notna()
    out["fdr_q_value"] = np.nan
    out["reject_fdr_0_05"] = False
    if valid.any():
        rej, qv = fdrcorrection(out.loc[valid, "p_value"], alpha=0.05)
        out.loc[valid, "fdr_q_value"] = qv
        out.loc[valid, "reject_fdr_0_05"] = rej

    return out.sort_values("fdr_q_value", na_position="last")


def run_regression(school_metrics: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "discipline_event_rate",
        "support_index",
        "digital_access_index",
        "is_charter",
        "is_virtual",
        "is_alternative",
        "ap_enrollment_rate",
        "gifted_enrollment_rate",
        "school_level",
    ]
    frame = school_metrics[columns].copy().dropna(subset=["discipline_event_rate", "support_index"])

    if frame.empty:
        return pd.DataFrame(columns=["term", "coefficient", "std_err", "t_value", "p_value"])

    numeric_predictors = [
        "support_index",
        "digital_access_index",
        "is_charter",
        "is_virtual",
        "is_alternative",
        "ap_enrollment_rate",
        "gifted_enrollment_rate",
    ]
    for col in numeric_predictors + ["discipline_event_rate"]:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    frame = frame.dropna(subset=["discipline_event_rate", "support_index"])

    dummies = pd.get_dummies(frame["school_level"], prefix="school_level", drop_first=True)
    X = pd.concat(
        [
            frame[numeric_predictors],
            dummies,
        ],
        axis=1,
    )
    X = X.apply(pd.to_numeric, errors="coerce")
    X = X.fillna(X.median(numeric_only=True)).astype(float)
    X = sm.add_constant(X, has_constant="add")
    y = frame["discipline_event_rate"].astype(float)

    model = sm.OLS(y, X).fit()
    summary = pd.DataFrame(
        {
            "term": model.params.index,
            "coefficient": model.params.values,
            "std_err": model.bse.values,
            "t_value": model.tvalues.values,
            "p_value": model.pvalues.values,
            "r_squared": model.rsquared,
            "adj_r_squared": model.rsquared_adj,
            "n_obs": int(model.nobs),
        }
    )
    return summary


def run_inferential_analysis(conn: psycopg.Connection, school_metrics: pd.DataFrame) -> InferentialResults:
    group_tests = run_group_tests(school_metrics)
    correlations = run_correlations(school_metrics)
    regression = run_regression(school_metrics)

    replace_table(conn, "analysis", "inferential_group_tests", group_tests)
    replace_table(conn, "analysis", "inferential_correlations", correlations)
    replace_table(conn, "analysis", "inferential_regression", regression)

    return InferentialResults(
        group_tests=group_tests,
        correlations=correlations,
        regression_coefficients=regression,
    )
