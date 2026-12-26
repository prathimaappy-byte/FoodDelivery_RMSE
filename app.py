"""Streamlit UI for the saved delivery-time prediction pipeline."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from predict import load_bundle


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "artifacts" / "best_delivery_model.pkl"
IMPORTANCE_PATH = ROOT / "artifacts" / "feature_importance.csv"

st.set_page_config(page_title="Dubai Delivery ETA", layout="wide")
st.title("Dubai Food Delivery ETA")
st.caption("Estimate delivery time from order and dispatch conditions.")

try:
    bundle = load_bundle(MODEL_PATH)
except (FileNotFoundError, ValueError) as exc:
    st.error(str(exc))
    st.info("Run the training, tuning, and evaluation commands in the project instructions first.")
    st.stop()

metrics = bundle.get("test_metrics", {})
cv_rmse = bundle.get("cv_rmse")

left, right = st.columns([1.15, 0.85], gap="large")
with left:
    st.subheader("Delivery details")
    options = bundle["feature_options"]
    with st.form("delivery_input"):
        area = st.selectbox("Dubai Area", options["area"])
        food_type = st.selectbox("Food Type", options["food_type"])
        time_of_day = st.selectbox("Time of Day", options["time_of_day"])
        distance_km = st.number_input("Distance in KM", min_value=0.1, max_value=100.0, value=5.0, step=0.1)
        items_in_order = st.number_input("Number of Items", min_value=1, max_value=9, value=2, step=1)
        traffic_level = st.selectbox("Traffic Level", options["traffic_level"])
        weather = st.selectbox("Weather Condition", options["weather"])
        vehicle_type = st.selectbox("Vehicle Type", options["vehicle_type"])
        submitted = st.form_submit_button("Predict delivery time", type="primary")

    if submitted:
        row = pd.DataFrame(
            [
                {
                    "area": area,
                    "food_type": food_type,
                    "time_of_day": time_of_day,
                    "distance_km": distance_km,
                    "items_in_order": items_in_order,
                    "traffic_level": traffic_level,
                    "weather": weather,
                    "vehicle_type": vehicle_type,
                }
            ]
        )
        prediction = float(bundle["model"].predict(row)[0])
        st.success(f"Estimated delivery time: **{max(0.0, prediction):.1f} minutes**")
        st.caption("Estimate only; actual delivery times can vary.")

with right:
    st.subheader("Model performance")
    st.caption(f"Selected by lowest training cross-validation RMSE: {bundle['model_name']}")
    metric_cols = st.columns(3)
    metric_cols[0].metric("Holdout RMSE", f"{metrics.get('test_rmse', float('nan')):.1f} min")
    metric_cols[1].metric("Holdout MAE", f"{metrics.get('test_mae', float('nan')):.1f} min")
    metric_cols[2].metric("Holdout R²", f"{metrics.get('test_r2', float('nan')):.3f}")
    if cv_rmse is not None:
        st.caption(f"Training CV RMSE: {cv_rmse:.1f} min")

    st.subheader("Feature importance")
    if IMPORTANCE_PATH.is_file():
        importance = pd.read_csv(IMPORTANCE_PATH).head(10).sort_values("importance_mean")
        st.bar_chart(importance.set_index("feature")["importance_mean"])
    else:
        st.info("Feature importance becomes available after model evaluation.")

st.divider()
st.caption(
    "Prediction assumes vehicle type and current traffic/weather are known at dispatch. "
    "The model excludes order_id and applies its saved preprocessing automatically."
)
