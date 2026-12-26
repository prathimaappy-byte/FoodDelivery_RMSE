"""Compare regression candidates using cross-validation on the training split."""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
    VotingRegressor,
)
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.base import clone

from preprocessing import (
    BASE_FEATURES,
    TARGET_COLUMN,
    DeliveryFeatureEngineer,
    build_preprocessor,
    read_and_clean_csv,
)

RANDOM_STATE = 42


def optional_estimators() -> dict[str, object]:
    estimators: dict[str, object] = {}
    if importlib.util.find_spec("xgboost"):
        from xgboost import XGBRegressor

        estimators["XGBoost"] = XGBRegressor(
            n_estimators=250,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            objective="reg:squarederror",
            random_state=RANDOM_STATE,
            n_jobs=1,
        )
    if importlib.util.find_spec("lightgbm"):
        from lightgbm import LGBMRegressor

        estimators["LightGBM"] = LGBMRegressor(
            n_estimators=250,
            max_depth=-1,
            learning_rate=0.05,
            num_leaves=31,
            verbosity=-1,
            random_state=RANDOM_STATE,
            n_jobs=1,
        )
    if importlib.util.find_spec("catboost"):
        from catboost import CatBoostRegressor

        estimators["CatBoost"] = CatBoostRegressor(
            iterations=250,
            depth=6,
            learning_rate=0.05,
            loss_function="RMSE",
            verbose=False,
            random_seed=RANDOM_STATE,
            thread_count=1,
        )
    return estimators


def build_model_candidates() -> dict[str, Pipeline]:
    regressors: dict[str, object] = {
        "Linear Regression": LinearRegression(),
        "Ridge": Ridge(alpha=10.0),
        "Random Forest": RandomForestRegressor(
            n_estimators=250,
            max_depth=None,
            min_samples_leaf=2,
            max_features=1.0,
            n_jobs=1,
            random_state=RANDOM_STATE,
        ),
        "Extra Trees": ExtraTreesRegressor(
            n_estimators=300,
            min_samples_leaf=2,
            max_features=1.0,
            n_jobs=1,
            random_state=RANDOM_STATE,
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=180,
            learning_rate=0.05,
            max_depth=2,
            min_samples_leaf=4,
            loss="squared_error",
            random_state=RANDOM_STATE,
        ),
        "HistGradientBoosting": HistGradientBoostingRegressor(
            max_iter=220,
            learning_rate=0.06,
            max_leaf_nodes=31,
            min_samples_leaf=20,
            l2_regularization=1.0,
            random_state=RANDOM_STATE,
        ),
    }
    regressors.update(optional_estimators())

    vote_members = [
        ("rf", clone(regressors["Random Forest"])),
        ("et", clone(regressors["Extra Trees"])),
        ("hgb", clone(regressors["HistGradientBoosting"])),
    ]
    regressors["Voting Regressor"] = VotingRegressor(estimators=vote_members, n_jobs=1)

    pipelines: dict[str, Pipeline] = {}
    for name, regressor in regressors.items():
        scale_numeric = name in {"Linear Regression", "Ridge"}
        pipelines[name] = Pipeline(
            [
                ("features", DeliveryFeatureEngineer()),
                ("preprocessor", build_preprocessor(scale_numeric=scale_numeric)),
                ("model", regressor),
            ]
        )
    return pipelines


def get_split(data: pd.DataFrame, test_size: float = 0.2):
    X = data[BASE_FEATURES].copy()
    y = data[TARGET_COLUMN].copy()
    return train_test_split(
        X, y, test_size=test_size, random_state=RANDOM_STATE
    )


def train(
    data_path: str | Path,
    artifacts_dir: str | Path,
    cv_folds: int = 5,
) -> pd.DataFrame:
    data, cleaning_stats = read_and_clean_csv(data_path)
    X_train, X_test, y_train, y_test = get_split(data)
    print("Cleaning summary:", cleaning_stats)
    print(f"Training rows: {len(X_train)}; holdout rows reserved: {len(X_test)}")

    scoring = {
        "rmse": "neg_root_mean_squared_error",
        "mae": "neg_mean_absolute_error",
        "r2": "r2",
    }
    cv = KFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE)
    candidates = build_model_candidates()
    results: list[dict[str, object]] = []

    for name, pipeline in candidates.items():
        print(f"Cross-validating {name} ...", flush=True)
        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=-1,
            error_score="raise",
            return_train_score=False,
        )
        rmse = -scores["test_rmse"]
        results.append(
            {
                "model": name,
                "cv_rmse": float(rmse.mean()),
                "cv_rmse_std": float(rmse.std(ddof=1)),
                "cv_mae": float((-scores["test_mae"]).mean()),
                "cv_r2": float(scores["test_r2"].mean()),
            }
        )

    results_df = pd.DataFrame(results).sort_values("cv_rmse").reset_index(drop=True)
    output = Path(artifacts_dir)
    output.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(output / "baseline_model_comparison.csv", index=False)
    print("\nBaseline CV results (sorted by RMSE):")
    print(results_df.to_string(index=False))
    return results_df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="dubai_food_delivery_time.csv")
    parser.add_argument("--artifacts-dir", default="artifacts")
    parser.add_argument("--cv-folds", type=int, default=5)
    args = parser.parse_args()
    train(args.data, args.artifacts_dir, args.cv_folds)


if __name__ == "__main__":
    main()
