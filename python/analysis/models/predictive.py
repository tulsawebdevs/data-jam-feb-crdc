from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import psycopg
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from analysis.db import replace_table


@dataclass(frozen=True)
class ModelResults:
    performance: pd.DataFrame
    feature_importance: pd.DataFrame
    predictions: pd.DataFrame


def _feature_columns() -> tuple[list[str], list[str]]:
    numeric = [
        "support_index",
        "digital_access_index",
        "teachers_per_100",
        "counselors_per_100",
        "nurses_per_100",
        "psychologists_per_100",
        "social_workers_per_100",
        "security_law_enforcement_fte",
        "security_guard_fte",
        "total_enrollment",
        "idea_share",
        "ell_share",
        "wifi_enabled_devices",
        "is_virtual",
        "is_charter",
        "is_magnet",
        "is_alternative",
        "ap_offered_numeric",
        "gifted_offered_numeric",
    ]
    categorical = ["school_level"]
    return numeric, categorical


def _build_preprocessor(numeric: list[str], categorical: list[str]) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical,
            ),
        ]
    )


def _clean_metrics(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    bool_cols = [
        "is_virtual",
        "is_charter",
        "is_magnet",
        "is_alternative",
        "ap_offered_numeric",
        "gifted_offered_numeric",
    ]
    for col in bool_cols:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    numeric_cols = [
        "support_index",
        "digital_access_index",
        "teachers_per_100",
        "counselors_per_100",
        "nurses_per_100",
        "psychologists_per_100",
        "social_workers_per_100",
        "security_law_enforcement_fte",
        "security_guard_fte",
        "total_enrollment",
        "idea_share",
        "ell_share",
        "wifi_enabled_devices",
        "discipline_event_rate",
        "opportunity_index",
    ]
    for col in numeric_cols:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    return out


def _extract_feature_names(pipe: Pipeline, numeric: list[str], categorical: list[str]) -> list[str]:
    pre: ColumnTransformer = pipe.named_steps["prep"]
    cat_encoder: OneHotEncoder = pre.named_transformers_["cat"].named_steps["onehot"]
    cat_names = cat_encoder.get_feature_names_out(categorical).tolist()
    return numeric + cat_names


def _classification_models(preprocessor: ColumnTransformer) -> dict[str, Pipeline]:
    return {
        "logistic": Pipeline(
            [
                ("prep", preprocessor),
                (
                    "model",
                    LogisticRegression(
                        max_iter=2000,
                        class_weight="balanced",
                        random_state=42,
                    ),
                ),
            ]
        ),
        "random_forest_classifier": Pipeline(
            [
                ("prep", preprocessor),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=300,
                        min_samples_leaf=20,
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }


def _regression_models(preprocessor: ColumnTransformer) -> dict[str, Pipeline]:
    return {
        "elastic_net": Pipeline(
            [
                ("prep", preprocessor),
                (
                    "model",
                    ElasticNet(alpha=0.05, l1_ratio=0.5, random_state=42),
                ),
            ]
        ),
        "random_forest_regressor": Pipeline(
            [
                ("prep", preprocessor),
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=300,
                        min_samples_leaf=20,
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }


def run_predictive_models(conn: psycopg.Connection, school_metrics: pd.DataFrame) -> ModelResults:
    df = _clean_metrics(school_metrics)
    numeric, categorical = _feature_columns()

    valid = df.dropna(subset=["discipline_event_rate", "opportunity_index"]).copy()
    if valid.empty:
        empty = pd.DataFrame()
        replace_table(conn, "analysis", "model_performance", empty)
        replace_table(conn, "analysis", "model_feature_importance", empty)
        replace_table(conn, "analysis", "model_predictions", empty)
        return ModelResults(performance=empty, feature_importance=empty, predictions=empty)

    threshold = valid["discipline_event_rate"].quantile(0.75)
    valid["target_high_discipline"] = (
        valid["discipline_event_rate"] >= threshold
    ).astype(int)

    X = valid[numeric + categorical]
    y_cls = valid["target_high_discipline"]
    y_reg = valid["opportunity_index"]

    X_train, X_test, y_train_cls, y_test_cls = train_test_split(
        X,
        y_cls,
        test_size=0.25,
        random_state=42,
        stratify=y_cls,
    )
    X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(
        X,
        y_reg,
        test_size=0.25,
        random_state=42,
    )

    cls_pre = _build_preprocessor(numeric, categorical)
    reg_pre = _build_preprocessor(numeric, categorical)

    perf_rows: list[dict[str, float | str]] = []
    importance_rows: list[dict[str, float | str]] = []

    cls_models = _classification_models(cls_pre)
    for model_name, model in cls_models.items():
        model.fit(X_train, y_train_cls)
        pred_prob = model.predict_proba(X_test)[:, 1]
        pred = (pred_prob >= 0.5).astype(int)

        cv_auc = cross_val_score(
            model,
            X_train,
            y_train_cls,
            cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
            scoring="roc_auc",
            n_jobs=-1,
        ).mean()

        perf_rows.append(
            {
                "task": "classification",
                "model": model_name,
                "metric": "roc_auc",
                "value": float(roc_auc_score(y_test_cls, pred_prob)),
            }
        )
        perf_rows.append(
            {
                "task": "classification",
                "model": model_name,
                "metric": "average_precision",
                "value": float(average_precision_score(y_test_cls, pred_prob)),
            }
        )
        perf_rows.append(
            {
                "task": "classification",
                "model": model_name,
                "metric": "f1",
                "value": float(f1_score(y_test_cls, pred)),
            }
        )
        perf_rows.append(
            {
                "task": "classification",
                "model": model_name,
                "metric": "balanced_accuracy",
                "value": float(balanced_accuracy_score(y_test_cls, pred)),
            }
        )
        perf_rows.append(
            {
                "task": "classification",
                "model": model_name,
                "metric": "cv_roc_auc",
                "value": float(cv_auc),
            }
        )

        feature_names = _extract_feature_names(model, numeric, categorical)
        est = model.named_steps["model"]
        if model_name == "logistic":
            values = est.coef_[0]
        else:
            values = est.feature_importances_
        ranks = (
            pd.DataFrame({"feature": feature_names, "importance": values})
            .assign(abs_importance=lambda d: d["importance"].abs())
            .sort_values("abs_importance", ascending=False)
            .head(20)
        )
        for _, row in ranks.iterrows():
            importance_rows.append(
                {
                    "task": "classification",
                    "model": model_name,
                    "feature": row["feature"],
                    "importance": float(row["importance"]),
                }
            )

    reg_models = _regression_models(reg_pre)
    for model_name, model in reg_models.items():
        model.fit(X_train_reg, y_train_reg)
        pred = model.predict(X_test_reg)

        cv_r2 = cross_val_score(
            model,
            X_train_reg,
            y_train_reg,
            cv=KFold(n_splits=5, shuffle=True, random_state=42),
            scoring="r2",
            n_jobs=-1,
        ).mean()

        perf_rows.append(
            {
                "task": "regression",
                "model": model_name,
                "metric": "r2",
                "value": float(r2_score(y_test_reg, pred)),
            }
        )
        perf_rows.append(
            {
                "task": "regression",
                "model": model_name,
                "metric": "mae",
                "value": float(mean_absolute_error(y_test_reg, pred)),
            }
        )
        perf_rows.append(
            {
                "task": "regression",
                "model": model_name,
                "metric": "rmse",
                "value": float(np.sqrt(mean_squared_error(y_test_reg, pred))),
            }
        )
        perf_rows.append(
            {
                "task": "regression",
                "model": model_name,
                "metric": "cv_r2",
                "value": float(cv_r2),
            }
        )

        feature_names = _extract_feature_names(model, numeric, categorical)
        est = model.named_steps["model"]
        values = est.coef_ if model_name == "elastic_net" else est.feature_importances_
        ranks = (
            pd.DataFrame({"feature": feature_names, "importance": values})
            .assign(abs_importance=lambda d: d["importance"].abs())
            .sort_values("abs_importance", ascending=False)
            .head(20)
        )
        for _, row in ranks.iterrows():
            importance_rows.append(
                {
                    "task": "regression",
                    "model": model_name,
                    "feature": row["feature"],
                    "importance": float(row["importance"]),
                }
            )

    final_cls = cls_models["logistic"].fit(X, y_cls)
    final_reg = reg_models["elastic_net"].fit(X, y_reg)

    predictions = valid[["combokey", "leaid", "schid", "lea_state", "lea_name", "sch_name"]].copy()
    predictions["discipline_risk_probability"] = final_cls.predict_proba(X)[:, 1]
    predictions["predicted_opportunity_index"] = final_reg.predict(X)
    predictions["actual_discipline_event_rate"] = valid["discipline_event_rate"].values
    predictions["actual_opportunity_index"] = valid["opportunity_index"].values

    performance = pd.DataFrame(perf_rows)
    feature_importance = pd.DataFrame(importance_rows)

    replace_table(conn, "analysis", "model_performance", performance)
    replace_table(conn, "analysis", "model_feature_importance", feature_importance)
    replace_table(conn, "analysis", "model_predictions", predictions)

    return ModelResults(
        performance=performance,
        feature_importance=feature_importance,
        predictions=predictions,
    )
