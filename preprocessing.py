"""Shared data validation, cleaning, feature engineering, and preprocessing."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler
from sklearn.base import BaseEstimator, TransformerMixin


TARGET_COLUMN = "delivery_time_min"
ID_COLUMNS = {"order_id"}
BASE_FEATURES = [
    "area",
    "food_type",
    "time_of_day",
    "distance_km",
    "items_in_order",
    "traffic_level",
    "weather",
    "vehicle_type",
]
NUMERIC_FEATURES = [
    "distance_km",
    "items_in_order",
    "distance_log1p",
    "traffic_ordinal",
    "distance_traffic_interaction",
]
CATEGORICAL_FEATURES = [
    "area",
    "food_type",
    "time_of_day",
    "traffic_level",
    "weather",
    "vehicle_type",
    "weather_traffic_interaction",
    "distance_weather_interaction",
]
CATEGORY_ALIASES = {
    "area": {
        "jvc": "Jumeirah Village Circle",
        "downtown": "Downtown Dubai",
        "dubai marina": "Dubai Marina",
    },
    "food_type": {"burger": "Burgers"},
    "traffic_level": {"med": "Medium", "high": "High"},
    "vehicle_type": {"bike": "Bicycle", "motorcycle": "Motorbike"},
}


def infer_target_column(columns: list[str] | pd.Index) -> str:
    """Find a delivery-time target by name, requiring an unambiguous match."""
    normalized = {str(col).strip().lower(): str(col) for col in columns}
    if TARGET_COLUMN in normalized:
        return normalized[TARGET_COLUMN]
    candidates = [
        str(col)
        for col in columns
        if re.search(r"(delivery.*time|time.*delivery)", str(col), flags=re.I)
    ]
    if len(candidates) != 1:
        raise ValueError(
            "Could not uniquely identify the delivery-time target. "
            f"Candidate columns: {candidates or 'none'}. "
            "Pass a CSV with one delivery-time target column."
        )
    return candidates[0]


def normalize_categories(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    for column in BASE_FEATURES:
        if column in result and column not in {"distance_km", "items_in_order"}:
            values = result[column].astype("string").str.strip()
            values = values.replace("", pd.NA)
            result[column] = values.astype(object).where(values.notna(), np.nan)
    for column, aliases in CATEGORY_ALIASES.items():
        if column in result:
            lookup = {key.casefold(): value for key, value in aliases.items()}
            result[column] = result[column].map(
                lambda value: lookup.get(value.casefold(), value)
                if isinstance(value, str)
                else value
            )
    return result


def clean_dataset(
    frame: pd.DataFrame,
    target_column: str | None = None,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Clean observed invalid rows/values while retaining plausible outliers."""
    target = target_column or infer_target_column(frame.columns)
    if target not in frame.columns:
        raise ValueError(f"Target column {target!r} is missing from the dataset.")
    missing_features = [name for name in BASE_FEATURES if name not in frame.columns]
    if missing_features:
        raise ValueError(f"Required input columns are missing: {missing_features}")

    data = frame.replace(r"^\s*$", np.nan, regex=True).copy()
    for column in ["distance_km", "items_in_order", target]:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data = normalize_categories(data)

    before_deduplication = len(data)
    data = data.drop_duplicates().copy()
    duplicate_rows_removed = before_deduplication - len(data)

    missing_targets = int(data[target].isna().sum())
    data = data.loc[data[target].notna()].copy()
    negative_targets = int((data[target] < 0).sum())
    data = data.loc[data[target] >= 0].copy()

    # A local food order taking 12+ hours is an invalid delivery-duration label.
    implausible_long_targets = int((data[target] >= 12 * 60).sum())
    data = data.loc[data[target] < 12 * 60].copy()

    # For a local Dubai delivery, >100 km is treated as an unusable distance reading.
    invalid_distance = int((data["distance_km"] > 100).sum())
    data.loc[data["distance_km"] > 100, "distance_km"] = np.nan
    invalid_item_counts = int((data["items_in_order"] <= 0).sum())
    data.loc[data["items_in_order"] <= 0, "items_in_order"] = np.nan

    stats = {
        "input_rows": int(len(frame)),
        "duplicate_rows_removed": int(duplicate_rows_removed),
        "missing_targets_removed": missing_targets,
        "negative_targets_removed": negative_targets,
        "invalid_distances_imputed": invalid_distance,
        "invalid_item_counts_imputed": invalid_item_counts,
        "implausible_targets_12_hours_or_more_removed": implausible_long_targets,
        "usable_rows": int(len(data)),
    }
    return data, stats


def read_and_clean_csv(
    path: str | Path,
    target_column: str | None = None,
) -> tuple[pd.DataFrame, dict[str, int]]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")
    return clean_dataset(pd.read_csv(path), target_column=target_column)


class DeliveryFeatureEngineer(BaseEstimator, TransformerMixin):
    """Add conservative distance, ordinal traffic, and low-cardinality interactions."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "DeliveryFeatureEngineer":
        missing = [name for name in BASE_FEATURES if name not in X.columns]
        if missing:
            raise ValueError(f"Input data is missing feature columns: {missing}")
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        data = normalize_categories(X[BASE_FEATURES])
        data["distance_km"] = pd.to_numeric(data["distance_km"], errors="coerce")
        data["items_in_order"] = pd.to_numeric(
            data["items_in_order"], errors="coerce"
        )
        data.loc[data["distance_km"] > 100, "distance_km"] = np.nan
        data.loc[data["items_in_order"] <= 0, "items_in_order"] = np.nan

        distance = data["distance_km"]
        traffic = data["traffic_level"].astype("string").str.casefold()
        traffic_ordinal = traffic.map({"low": 0.0, "medium": 1.0, "high": 2.0})
        data["distance_log1p"] = np.log1p(distance.clip(lower=0))
        data["traffic_ordinal"] = traffic_ordinal
        data["distance_traffic_interaction"] = distance * traffic_ordinal

        weather = data["weather"].astype("string").fillna("Unknown")
        traffic_label = data["traffic_level"].astype("string").fillna("Unknown")
        data["weather_traffic_interaction"] = weather + "|" + traffic_label

        distance_band = pd.cut(
            distance,
            bins=[-np.inf, 2, 5, 10, 20, 100, np.inf],
            labels=["0-2", "2-5", "5-10", "10-20", "20-100", "100+"],
            include_lowest=True,
        ).astype("string").fillna("Unknown")
        data["distance_weather_interaction"] = distance_band + "|" + weather

        engineered = data[NUMERIC_FEATURES + CATEGORICAL_FEATURES].copy()
        for column in NUMERIC_FEATURES:
            engineered[column] = pd.to_numeric(
                engineered[column], errors="coerce"
            ).astype(float)
        for column in CATEGORICAL_FEATURES:
            engineered[column] = engineered[column].astype(object).where(
                engineered[column].notna(), np.nan
            )
        return engineered

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        return np.asarray(NUMERIC_FEATURES + CATEGORICAL_FEATURES, dtype=object)


def build_preprocessor(scale_numeric: bool = False) -> ColumnTransformer:
    numeric_steps: list[tuple[str, Any]] = [
        ("imputer", SimpleImputer(strategy="median", add_indicator=True))
    ]
    if scale_numeric:
        numeric_steps.append(("scaler", RobustScaler()))

    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore",
                    min_frequency=5,
                    sparse_output=False,
                ),
            ),
        ]
    )
    return ColumnTransformer(
        [
            ("numeric", Pipeline(numeric_steps), NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        sparse_threshold=0.0,
    )


def get_model_features(frame: pd.DataFrame) -> list[str]:
    """Return input columns, explicitly excluding identifiers and the target."""
    target = infer_target_column(frame.columns)
    features = [
        column
        for column in frame.columns
        if column != target and column not in ID_COLUMNS
    ]
    return [column for column in BASE_FEATURES if column in features]


def get_feature_options(frame: pd.DataFrame) -> dict[str, list[str]]:
    options: dict[str, list[str]] = {}
    for column in BASE_FEATURES:
        if column in {"distance_km", "items_in_order"}:
            continue
        values = frame[column].dropna().astype(str).unique().tolist()
        options[column] = sorted(values, key=str.casefold)
    return options
