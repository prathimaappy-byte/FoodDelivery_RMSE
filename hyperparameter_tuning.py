"""Tune promising tree models using only the training partition."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import KFold, RandomizedSearchCV, cross_validate, train_test_split

from preprocessing import BASE_FEATURES, TARGET_COLUMN, read_and_clean_csv
from train_model import RANDOM_STATE, build_model_candidates


def parameter_spaces() -> dict[str, dict[str, list[object]]]:
    return {
        "Random Forest": {
            "model__n_estimators": [200, 350, 500, 650],
            "model__max_depth": [None, 12, 20, 30],
            "model__min_samples_split": [2, 4, 8, 12],
            "model__min_samples_leaf": [1, 2, 4, 8],
            "model__max_features": [0.6, 0.8, 1.0, "sqrt"],
        },
        "Extra Trees": {
            "model__n_estimators": [250, 400, 550, 700],
            "model__max_depth": [None, 12, 20, 30],
            "model__min_samples_split": [2, 4, 8, 12],
            "model__min_samples_leaf": [1, 2, 4, 8],
            "model__max_features": [0.6, 0.8, 1.0, "sqrt"],
        },
        "Gradient Boosting": {
            "model__n_estimators": [100, 160, 240, 320],
            "model__learning_rate": [0.02, 0.04, 0.06, 0.1],
            "model__max_depth": [1, 2, 3],
            "model__min_samples_split": [2, 4, 8],
            "model__min_samples_leaf": [2, 4, 8],
            "model__max_features": [None, 0.7, 1.0],
        },
        "HistGradientBoosting": {
            "model__max_iter": [120, 200, 300, 400],
            "model__learning_rate": [0.02, 0.04, 0.06, 0.1],
            "model__max_leaf_nodes": [15, 31, 63],
            "model__min_samples_leaf": [10, 20, 30, 50],
            "model__l2_regularization": [0.0, 0.1, 1.0, 5.0],
        },
        "XGBoost": {
            "model__n_estimators": [150, 250, 400, 550],
            "model__max_depth": [3, 4, 5, 7],
            "model__learning_rate": [0.02, 0.04, 0.06, 0.1],
            "model__subsample": [0.7, 0.85, 1.0],
            "model__colsample_bytree": [0.7, 0.85, 1.0],
            "model__reg_lambda": [0.5, 1.0, 3.0, 8.0],
        },
        "LightGBM": {
            "model__n_estimators": [150, 250, 400, 550],
            "model__learning_rate": [0.02, 0.04, 0.06, 0.1],
            "model__num_leaves": [15, 31, 63],
            "model__min_child_samples": [10, 20, 30, 50],
            "model__reg_lambda": [0.0, 0.5, 1.0, 5.0],
        },
        "CatBoost": {
            "model__iterations": [150, 250, 400, 550],
            "model__depth": [4, 5, 6, 8],
            "model__learning_rate": [0.02, 0.04, 0.06, 0.1],
            "model__l2_leaf_reg": [1.0, 3.0, 5.0, 8.0],
        },
    }


def tune(
    data_path: str | Path,
    artifacts_dir: str | Path,
    iterations: int = 8,
    tuning_folds: int = 3,
    cv_folds: int = 5,
    top_models: int = 2,
) -> pd.DataFrame:
    output = Path(artifacts_dir)
    baseline_path = output / "baseline_model_comparison.csv"
    if not baseline_path.is_file():
        raise FileNotFoundError(
            "Run train_model.py before hyperparameter_tuning.py; "
            f"missing {baseline_path}."
        )
    baseline = pd.read_csv(baseline_path).sort_values("cv_rmse")
    spaces = parameter_spaces()
    available = build_model_candidates()
    selected = [
        name for name in baseline["model"]
        if name in spaces and name in available
    ][:top_models]
    if not selected:
        raise RuntimeError("No tunable tree-based candidates were found.")

    data, _ = read_and_clean_csv(data_path)
    X = data[BASE_FEATURES]
    y = data[TARGET_COLUMN]
    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )
    search_cv = KFold(n_splits=tuning_folds, shuffle=True, random_state=RANDOM_STATE)
    validation_cv = KFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "rmse": "neg_root_mean_squared_error",
        "mae": "neg_mean_absolute_error",
        "r2": "r2",
    }
    tuned_models = {}
    rows = []

    for name in selected:
        print(f"Tuning {name} ({iterations} randomized configurations) ...", flush=True)
        search = RandomizedSearchCV(
            estimator=clone(available[name]),
            param_distributions=spaces[name],
            n_iter=iterations,
            scoring="neg_root_mean_squared_error",
            cv=search_cv,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            refit=True,
            error_score="raise",
            return_train_score=False,
        )
        search.fit(X_train, y_train)
        # Re-score on the same 5-fold scheme used for the baseline comparison.
        scores = cross_validate(
            clone(search.best_estimator_),
            X_train,
            y_train,
            cv=validation_cv,
            scoring=scoring,
            n_jobs=-1,
            error_score="raise",
        )
        cv_rmse = -scores["test_rmse"]
        tuned_name = f"{name} (tuned)"
        tuned_models[tuned_name] = clone(search.best_estimator_).fit(X_train, y_train)
        rows.append(
            {
                "model": tuned_name,
                "search_cv_rmse": float(-search.best_score_),
                "cv_rmse": float(cv_rmse.mean()),
                "cv_rmse_std": float(cv_rmse.std(ddof=1)),
                "cv_mae": float((-scores["test_mae"]).mean()),
                "cv_r2": float(scores["test_r2"].mean()),
                "best_params": str(search.best_params_),
            }
        )

    result = pd.DataFrame(rows).sort_values("cv_rmse").reset_index(drop=True)
    result.to_csv(output / "tuning_results.csv", index=False)
    joblib.dump(tuned_models, output / "tuned_models.joblib")
    print("\nTuned model CV results:")
    print(result.to_string(index=False))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="dubai_food_delivery_time.csv")
    parser.add_argument("--artifacts-dir", default="artifacts")
    parser.add_argument("--iterations", type=int, default=8)
    parser.add_argument("--tuning-folds", type=int, default=3)
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--top-models", type=int, default=2)
    args = parser.parse_args()
    tune(
        args.data,
        args.artifacts_dir,
        args.iterations,
        args.tuning_folds,
        args.cv_folds,
        args.top_models,
    )


if __name__ == "__main__":
    main()
