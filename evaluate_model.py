"""Select by training CV RMSE, evaluate once on holdout, and save deliverables."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from preprocessing import BASE_FEATURES, TARGET_COLUMN, get_feature_options, read_and_clean_csv
from train_model import RANDOM_STATE, build_model_candidates


def evaluate(data_path: str | Path, artifacts_dir: str | Path) -> dict[str, float]:
    output = Path(artifacts_dir)
    output.mkdir(parents=True, exist_ok=True)
    baseline_path = output / "baseline_model_comparison.csv"
    if not baseline_path.is_file():
        raise FileNotFoundError("Run train_model.py before evaluate_model.py.")

    baseline_scores = pd.read_csv(baseline_path)
    score_frames = [baseline_scores]
    all_models = build_model_candidates()
    tuned_scores_path = output / "tuning_results.csv"
    tuned_models_path = output / "tuned_models.joblib"
    if tuned_scores_path.is_file() and tuned_models_path.is_file():
        tuned_scores = pd.read_csv(tuned_scores_path)
        score_frames.append(tuned_scores[baseline_scores.columns])
        all_models.update(joblib.load(tuned_models_path))
    comparisons = pd.concat(score_frames, ignore_index=True).drop_duplicates("model")
    comparisons = comparisons.sort_values("cv_rmse").reset_index(drop=True)
    best_name = str(comparisons.iloc[0]["model"])
    if best_name not in all_models:
        raise KeyError(f"Selected model {best_name!r} was not saved.")

    data, cleaning_stats = read_and_clean_csv(data_path)
    X = data[BASE_FEATURES].copy()
    y = data[TARGET_COLUMN].copy()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )
    best_model = clone(all_models[best_name]).fit(X_train, y_train)
    predictions = np.maximum(best_model.predict(X_test), 0.0)
    metrics = {
        "test_rmse": float(np.sqrt(mean_squared_error(y_test, predictions))),
        "test_mae": float(mean_absolute_error(y_test, predictions)),
        "test_r2": float(r2_score(y_test, predictions)),
    }

    # The test set is used only after model selection, for final evaluation/diagnostics.
    best_index = comparisons.index[0]
    comparisons["test_rmse"] = np.nan
    comparisons["test_mae"] = np.nan
    comparisons["test_r2"] = np.nan
    comparisons.loc[best_index, ["test_rmse", "test_mae", "test_r2"]] = list(metrics.values())
    comparisons.to_csv(output / "model_comparison.csv", index=False)

    plot_dir = output / "evaluation"
    plot_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    fig, ax = plt.subplots(figsize=(7, 7))
    sns.scatterplot(x=y_test, y=predictions, alpha=0.45, s=25, ax=ax)
    limit = float(np.quantile(np.concatenate([y_test.to_numpy(), predictions]), 0.99))
    ax.plot([0, limit], [0, limit], "--", color="black")
    ax.set_xlim(0, limit)
    ax.set_ylim(0, limit)
    ax.set(title=f"Actual vs Predicted — {best_name} (display clipped at 99th percentile)",
           xlabel="Actual delivery time (min)", ylabel="Predicted delivery time (min)")
    fig.tight_layout()
    fig.savefig(plot_dir / "actual_vs_predicted.png", dpi=160)
    plt.close(fig)

    residuals = y_test.to_numpy() - predictions
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(residuals, bins=50, kde=True, ax=ax)
    ax.set_xscale("symlog", linthresh=10)
    ax.set(title="Residual Distribution (symmetric log x-axis)", xlabel="Actual - predicted (min)")
    fig.tight_layout()
    fig.savefig(plot_dir / "residual_distribution.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.scatterplot(x=predictions, y=residuals, alpha=0.4, s=22, ax=ax)
    ax.axhline(0, color="black", linestyle="--")
    ax.set_yscale("symlog", linthresh=10)
    ax.set(title="Residuals vs Predicted (symmetric log residual scale)",
           xlabel="Predicted delivery time (min)", ylabel="Residual (min)")
    fig.tight_layout()
    fig.savefig(plot_dir / "residuals_vs_predicted.png", dpi=160)
    plt.close(fig)

    print("Calculating held-out permutation importance ...", flush=True)
    importance = permutation_importance(
        best_model,
        X_test,
        y_test,
        scoring="neg_root_mean_squared_error",
        n_repeats=5,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    importance_df = pd.DataFrame(
        {
            "feature": BASE_FEATURES,
            "importance_mean": importance.importances_mean,
            "importance_std": importance.importances_std,
        }
    ).sort_values("importance_mean", ascending=False)
    importance_df.to_csv(output / "feature_importance.csv", index=False)
    fig, ax = plt.subplots(figsize=(9, 6))
    shown = importance_df.head(12).sort_values("importance_mean")
    ax.barh(shown["feature"], shown["importance_mean"], xerr=shown["importance_std"])
    ax.set(title="Permutation Importance on Holdout (change in negative RMSE)",
           xlabel="Importance")
    fig.tight_layout()
    fig.savefig(plot_dir / "feature_importance.png", dpi=160)
    plt.close(fig)

    bundle = {
        "model": best_model,
        "model_name": best_name,
        "target_column": TARGET_COLUMN,
        "feature_columns": BASE_FEATURES,
        "feature_options": get_feature_options(data),
        "cv_rmse": float(comparisons.iloc[0]["cv_rmse"]),
        "test_metrics": metrics,
        "cleaning_stats": cleaning_stats,
    }
    joblib.dump(bundle, output / "best_delivery_model.pkl")
    print(f"Selected by training CV RMSE: {best_name}")
    print(f"CV RMSE: {bundle['cv_rmse']:.4f}")
    print("Untouched holdout metrics:", metrics)
    print(f"Comparison table: {output / 'model_comparison.csv'}")
    print(f"Evaluation plots: {plot_dir}")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="dubai_food_delivery_time.csv")
    parser.add_argument("--artifacts-dir", default="artifacts")
    args = parser.parse_args()
    evaluate(args.data, args.artifacts_dir)


if __name__ == "__main__":
    main()
