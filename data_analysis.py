"""Dataset profiling and exploratory visualizations."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from preprocessing import TARGET_COLUMN, infer_target_column


def analyze(path: str | Path, output_dir: str | Path) -> None:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")
    data = pd.read_csv(path).replace(r"^\s*$", pd.NA, regex=True)
    target = infer_target_column(data.columns)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    print("First 10 rows:")
    print(data.head(10).to_string(index=False))
    print(f"\nShape: {data.shape}")
    print("\nColumns:", data.columns.tolist())
    print("\nDtypes:\n", data.dtypes.to_string())
    print("\nStatistical summary:\n", data.describe(include="all").to_string())
    print("\nMissing values:\n", data.isna().sum().to_string())
    print("\nExact duplicate rows:", int(data.duplicated().sum()))
    print(f"\nTarget: {target}")

    numeric = data.select_dtypes(include="number")
    if target not in numeric:
        numeric[target] = pd.to_numeric(data[target], errors="coerce")
    print("\nTarget correlations (Pearson):\n", numeric.corr()[target].sort_values().to_string())
    for column in ["distance_km", "items_in_order", target]:
        if column not in numeric:
            continue
        values = numeric[column].dropna()
        q1, q3 = values.quantile([0.25, 0.75])
        iqr = q3 - q1
        count = int(((values < q1 - 1.5 * iqr) | (values > q3 + 1.5 * iqr)).sum())
        print(f"IQR outliers in {column}: {count}")

    # Correlation heatmap for numeric predictors and target.
    correlation_cols = [
        column
        for column in ["distance_km", "items_in_order", target]
        if column in numeric
    ]
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(numeric[correlation_cols].corr(), annot=True, cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Numeric Feature Correlations")
    fig.tight_layout()
    fig.savefig(output / "correlation_heatmap.png", dpi=150)
    plt.close(fig)

    # Target plots are clipped only for readability; reported statistics use all rows.
    y = pd.to_numeric(data[target], errors="coerce").dropna()
    y_cap = float(y.quantile(0.99))
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(y.clip(upper=y_cap), bins=40, kde=True, ax=ax)
    ax.set(title=f"Delivery Time Distribution (clipped at 99th percentile: {y_cap:.1f} min)",
           xlabel="Delivery time (minutes)")
    fig.tight_layout()
    fig.savefig(output / "delivery_time_distribution.png", dpi=150)
    plt.close(fig)

    distance = pd.to_numeric(data["distance_km"], errors="coerce")
    plot_data = data.copy()
    plot_data[target] = pd.to_numeric(plot_data[target], errors="coerce")
    plot_data["distance_km"] = distance
    plot_data = plot_data.loc[
        plot_data["distance_km"].le(distance.quantile(0.99))
        & plot_data[target].le(plot_data[target].quantile(0.99))
    ]
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.scatterplot(data=plot_data, x="distance_km", y=target, alpha=0.35, s=20, ax=ax)
    ax.set(title="Distance vs Delivery Time (99th-percentile display limits)",
           xlabel="Distance (km)", ylabel="Delivery time (minutes)")
    fig.tight_layout()
    fig.savefig(output / "distance_vs_delivery_time.png", dpi=150)
    plt.close(fig)

    box_specs = [
        ("traffic_level", "Traffic Level vs Delivery Time"),
        ("weather", "Weather vs Delivery Time"),
        ("area", "Area vs Delivery Time"),
        ("food_type", "Food Type vs Delivery Time"),
        ("items_in_order", "Items in Order vs Delivery Time"),
    ]
    for column, title in box_specs:
        if column not in data:
            continue
        box_data = data[[column, target]].copy()
        box_data[target] = pd.to_numeric(box_data[target], errors="coerce")
        box_data = box_data.dropna(subset=[column, target])
        if column == "items_in_order":
            box_data[column] = pd.to_numeric(box_data[column], errors="coerce")
            box_data = box_data.loc[box_data[column].le(box_data[column].quantile(0.99))]
        else:
            order = (
                box_data.groupby(column, observed=False)[target]
                .median()
                .sort_values()
                .index.tolist()
            )
            box_data[column] = box_data[column].astype(str)
        fig, ax = plt.subplots(figsize=(10, 5))
        sns.boxplot(
            data=box_data,
            x=column,
            y=target,
            order=order if column != "items_in_order" else None,
            showfliers=False,
            ax=ax,
        )
        ax.set(title=title, ylabel="Delivery time (minutes)")
        if column in {"area", "food_type"}:
            ax.tick_params(axis="x", rotation=35)
        fig.tight_layout()
        fig.savefig(output / f"{column}_vs_delivery_time.png", dpi=150)
        plt.close(fig)

    print(f"\nVisualizations saved to: {output.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="dubai_food_delivery_time.csv")
    parser.add_argument("--output-dir", default="artifacts/eda")
    args = parser.parse_args()
    analyze(args.data, args.output_dir)


if __name__ == "__main__":
    main()
