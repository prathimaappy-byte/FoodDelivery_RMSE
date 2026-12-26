"""Load the saved end-to-end pipeline and predict delivery time from raw fields."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd


def load_bundle(model_path: str | Path) -> dict[str, Any]:
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Model file not found: {path}. Run evaluate_model.py first."
        )
    bundle = joblib.load(path)
    if "model" not in bundle or "feature_columns" not in bundle:
        raise ValueError(f"Invalid model bundle at {path}.")
    return bundle


def predict_delivery_time(
    input_data: dict[str, Any] | pd.DataFrame,
    model_path: str | Path = "artifacts/best_delivery_model.pkl",
) -> float | list[float]:
    bundle = load_bundle(model_path)
    frame = input_data.copy() if isinstance(input_data, pd.DataFrame) else pd.DataFrame([input_data])
    expected = bundle["feature_columns"]
    missing = [column for column in expected if column not in frame.columns]
    if missing:
        raise ValueError(f"Prediction input is missing required fields: {missing}")
    predictions = bundle["model"].predict(frame[expected])
    result = [max(0.0, float(value)) for value in predictions]
    return result[0] if len(result) == 1 else result


def main() -> None:
    parser = argparse.ArgumentParser()
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        "--input-json",
        help="JSON object with the eight raw feature fields (shell quoting may vary).",
    )
    input_group.add_argument(
        "--input-file",
        help="Path to a UTF-8 JSON file containing the eight raw feature fields.",
    )
    parser.add_argument("--model", default="artifacts/best_delivery_model.pkl")
    args = parser.parse_args()
    if args.input_file:
        input_path = Path(args.input_file)
        if not input_path.is_file():
            raise FileNotFoundError(f"Prediction input file not found: {input_path}")
        with input_path.open("r", encoding="utf-8") as handle:
            inputs = json.load(handle)
    else:
        try:
            inputs = json.loads(args.input_json)
        except json.JSONDecodeError as exc:
            raise ValueError(f"--input-json must be valid JSON: {exc}") from exc
    prediction = predict_delivery_time(inputs, args.model)
    print(f"Predicted delivery time: {prediction:.2f} minutes")


if __name__ == "__main__":
    main()
