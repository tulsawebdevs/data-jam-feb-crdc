from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


SENTINEL_MISSING = {-9, -8, -7, -6, -5, -4, -3, -2, -1}


def ensure_dirs(paths: list[Path]) -> None:
    for path in paths:
        path.mkdir(parents=True, exist_ok=True)


def to_numeric(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    return values.mask(values.isin(SENTINEL_MISSING), np.nan)


def yes_no_to_bool(series: pd.Series) -> pd.Series:
    values = series.astype(str).str.strip().str.lower()
    mapped = values.map({"yes": True, "no": False})
    return mapped.astype("boolean")


def sum_existing(df: pd.DataFrame, columns: list[str]) -> pd.Series:
    present = [c for c in columns if c in df.columns]
    if not present:
        return pd.Series(np.nan, index=df.index)
    return df[present].sum(axis=1, min_count=1)


def safe_divide(numerator: pd.Series, denominator: pd.Series, scale: float = 1.0) -> pd.Series:
    denom = denominator.replace({0: np.nan})
    return numerator.divide(denom) * scale


def zscore(series: pd.Series) -> pd.Series:
    valid = series.dropna()
    if valid.empty:
        return pd.Series(np.nan, index=series.index)
    std = valid.std(ddof=0)
    if std == 0 or pd.isna(std):
        return pd.Series(0.0, index=series.index)
    return (series - valid.mean()) / std
