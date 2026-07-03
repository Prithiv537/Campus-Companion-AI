"""
Canteen Crowd Level Prediction Page

This module implements the canteen crowd level prediction page for the
Campus Companion AI application. It loads the trained canteen_model.pkl
and uses real ML predictions to determine how crowded the campus canteen
will be. All random predictions have been replaced with model.predict().
"""

import os
import streamlit as st
import plotly.graph_objects as go
import pandas as pd
import joblib

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_HERE        = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(_HERE)
MODEL_PATH   = os.path.join(PROJECT_ROOT, "saved_models", "canteen_model.pkl")
ENCODERS_DIR = os.path.join(PROJECT_ROOT, "saved_models", "encoders")

# ---------------------------------------------------------------------------
# UI label -> encoder value mapping for TimeSlot
# ---------------------------------------------------------------------------
TIME_SLOT_MAP = {
    "8:00 AM":  "08:00",
    "9:00 AM":  "09:00",
    "10:00 AM": "10:00",
    "11:00 AM": "11:00",
    "12:00 PM": "12:00",
    "1:00 PM":  "13:00",
    "2:00 PM":  "14:00",
    "3:00 PM":  "15:00",
    "4:00 PM":  "16:00",
    "5:00 PM":  "17:00",
    "6:00 PM":  "18:00",
    "7:00 PM":  "19:00",
    "8:00 PM":  "20:00",
}


@st.cache_resource
def load_model_and_encoders():
    """
    Load the canteen prediction model and all required LabelEncoders.
    Cached by Streamlit so disk is only read once per session.

    Returns:
        Tuple of (model, encoders_dict).

    Raises:
        FileNotFoundError: If the model or any encoder file is missing.
    """
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    model = joblib.load(MODEL_PATH)

    encoder_files = {
        "DayOfWeek":        "day_encoder.pkl",
        "TimeSlot":         "timeslot_encoder.pkl",
        "Weather":          "weather_encoder.pkl",
        "ExamWeek":         "examweek_encoder.pkl",
        "LunchBreak":       "lunchbreak_encoder.pkl",
        "ClassesJustEnded": "classes_just_ended_encoder.pkl",
        "CanteenCrowd":     "canteen_crowd_encoder.pkl",
    }

    encoders = {}
    for col, fname in encoder_files.items():
        path = os.path.join(ENCODERS_DIR, fname)
        if not os.path.exists(path):
            raise FileNotFoundError(f"Encoder not found: {path}")
        encoders[col] = joblib.load(path)

    return model, encoders


def build_feature_vector(inputs: dict, encoders: dict) -> pd.DataFrame:
    """
    Encode categorical inputs and build the feature DataFrame in the exact
    column order the trained model expects.

    Feature order (matches training):
        DayOfWeek, TimeSlot, Weather, ExamWeek, LunchBreak,
        ClassesJustEnded, StudentCountNearby, LibrarySeatsAvailable,
        AttendancePercentage, ClassesMissed, ClassesRemaining,
        PlannedLeaveDays

    Args:
        inputs:   Dict of raw user inputs.
        encoders: Dict of fitted LabelEncoders.

    Returns:
        Single-row DataFrame ready for model.predict().
    """
    row = {
        "DayOfWeek":             encoders["DayOfWeek"].transform([inputs["DayOfWeek"]])[0],
        "TimeSlot":              encoders["TimeSlot"].transform([inputs["TimeSlot"]])[0],
        "Weather":               encoders["Weather"].transform([inputs["Weather"]])[0],
        "ExamWeek":              encoders["ExamWeek"].transform([inputs["ExamWeek"]])[0],
        "LunchBreak":            encoders["LunchBreak"].transform([inputs["LunchBreak"]])[0],
        "ClassesJustEnded":      encoders["ClassesJustEnded"].transform([inputs["ClassesJustEnded"]])[0],
        "StudentCountNearby":    inputs["StudentCountNearby"],
        "LibrarySeatsAvailable": inputs["LibrarySeatsAvailable"],
        "AttendancePercentage":  inputs["AttendancePercentage"],
        "ClassesMissed":         inputs["ClassesMissed"],
        "ClassesRemaining":      inputs["ClassesRemaining"],
        "PlannedLeaveDays":      inputs["PlannedLeaveDays"],
    }
    return pd.DataFrame([row])


def show_canteen() -> None:
    """
    Render the canteen crowd level prediction page with input controls,
    real ML prediction display, and recommendation output.
    """
    st.title("🍽️ Canteen Crowd Level Prediction")
    st.markdown(
        "Predict how crowded the campus canteen will be at different "
        "times of the day. Plan your meals to avoid long queues!"
    )

    # --- Load model and encoders ---
    try:
        model, encoders = load_model_and_encoders()
    except Exception as exc:
        st.error(f"❌ Failed to load canteen model or encoders: {exc}")
        st.info(
            "Please ensure the following files exist:\n"
            "- `saved_models/canteen_model.pkl`\n"
            "- `saved_models/encoders/` (all encoder `.pkl` files)"
        )
        return

    st.success("✅ Canteen prediction model loaded successfully.", icon="🤖")

    # --- Input Section ---
    st.subheader("📥 Input Parameters")

    col1, col2 = st.columns(2)

    with col1:
        day_of_week = st.selectbox(
            "Day of the Week",
            options=["Monday", "Tuesday", "Wednesday", "Thursday",
                     "Friday", "Saturday", "Sunday"],
        )

        time_slot_label = st.select_slider(
            "Time of Day",
            options=list(TIME_SLOT_MAP.keys()),
            value="12:00 PM",
        )

        weather = st.selectbox(
            "Weather Condition",
            options=["Sunny", "Cloudy", "Rainy"],
        )

    with col2:
        is_exam_week   = st.selectbox("Exam Week?",            options=["No", "Yes"])
        is_lunch_break = st.selectbox("Lunch Break Time?",     options=["No", "Yes"])
        classes_ended  = st.selectbox("Classes Just Ended?",   options=["No", "Yes"])
        student_count  = st.number_input(
            "Students Nearby (approx.)",
            min_value=10, max_value=500, value=150, step=10,
        )

    with st.expander("📋 Additional Campus Context (optional — improves accuracy)"):
        col3, col4 = st.columns(2)
        with col3:
            library_seats = st.number_input(
                "Library Seats Available",
                min_value=0, max_value=400, value=200, step=10,
            )
            attendance_pct = st.slider(
                "Avg. Student Attendance (%)", min_value=0, max_value=100, value=78,
            )
        with col4:
            classes_missed = st.number_input(
                "Avg. Classes Missed", min_value=0, max_value=40, value=8, step=1,
            )
            classes_remaining = st.number_input(
                "Avg. Classes Remaining", min_value=0, max_value=40, value=32, step=1,
            )
            planned_leave = st.number_input(
                "Planned Leave Days", min_value=0, max_value=5, value=1, step=1,
            )

    # --- Predict Button ---
    if st.button("🔮 Predict Crowd Level", type="primary"):
        with st.spinner("Running model prediction..."):
            try:
                inputs = {
                    "DayOfWeek":             day_of_week,
                    "TimeSlot":              TIME_SLOT_MAP[time_slot_label],
                    "Weather":               weather,
                    "ExamWeek":              is_exam_week,
                    "LunchBreak":            is_lunch_break,
                    "ClassesJustEnded":      classes_ended,
                    "StudentCountNearby":    int(student_count),
                    "LibrarySeatsAvailable": int(library_seats),
                    "AttendancePercentage":  float(attendance_pct),
                    "ClassesMissed":         int(classes_missed),
                    "ClassesRemaining":      int(classes_remaining),
                    "PlannedLeaveDays":      int(planned_leave),
                }

                X            = build_feature_vector(inputs, encoders)
                pred_encoded = model.predict(X)[0]
                pred_label   = encoders["CanteenCrowd"].inverse_transform([pred_encoded])[0]

                # --- Results Section ---
                st.subheader("📊 Prediction Results")

                crowd_pct_map = {"Low": 15, "Medium": 50, "High": 85}
                crowd_pct     = crowd_pct_map.get(pred_label, 50)

                fig = go.Figure(
                    go.Indicator(
                        mode="gauge+number",
                        value=crowd_pct,
                        number={"suffix": "%", "font": {"size": 28}},
                        domain={"x": [0, 1], "y": [0, 1]},
                        title={"text": f"Predicted Crowd Level: <b>{pred_label}</b>",
                               "font": {"size": 18}},
                        gauge={
                            "axis": {"range": [0, 100]},
                            "bar": {"color": "darkorange"},
                            "steps": [
                                {"range": [0, 33],  "color": "#c8f7c5"},
                                {"range": [33, 66], "color": "#fef9e7"},
                                {"range": [66, 100], "color": "#fadbd8"},
                            ],
                            "threshold": {
                                "line": {"color": "black", "width": 3},
                                "thickness": 0.75,
                                "value": crowd_pct,
                            },
                        },
                    )
                )
                fig.update_layout(height=300)
                st.plotly_chart(fig, width='stretch')

                # Recommendation messages
                if pred_label == "Low":
                    st.success(
                        "✅ **Low Crowd** — Great time to visit! "
                        "Minimal wait time expected."
                    )
                elif pred_label == "Medium":
                    st.info(
                        "ℹ️ **Medium Crowd** — Moderate crowd expected. "
                        "Should be manageable."
                    )
                elif pred_label == "High":
                    st.warning(
                        "⚠️ **High Crowd** — Heavy crowd. Consider waiting "
                        "or visiting at a different time."
                    )
                else:
                    st.info(f"Predicted crowd level: **{pred_label}**")

                st.caption(
                    f"Model: canteen_model.pkl | "
                    f"Day: {day_of_week} | Time: {time_slot_label} | "
                    f"Weather: {weather} | Exam Week: {is_exam_week}"
                )

            except Exception as exc:
                st.error(f"❌ Prediction failed: {exc}")
                st.info("Please check that all input values are valid and try again.")

    # --- Info Section ---
    with st.expander("ℹ️ About this Prediction"):
        st.markdown(
            "The canteen crowd level model uses a trained **Random Forest Classifier** "
            "(`canteen_model.pkl`) to predict crowd levels based on:\n\n"
            "- **Day & Time**: Weekday vs weekend, peak meal hours\n"
            "- **Weather**: Sunny / Cloudy / Rainy conditions\n"
            "- **Exam Week**: Higher traffic during exams\n"
            "- **Lunch Break & Classes**: Whether students just finished class\n"
            "- **Campus Context**: Student count, library occupancy, attendance\n\n"
            "**Predictions:** `Low` | `Medium` | `High`"
        )
