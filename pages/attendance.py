"""
Attendance Risk Prediction Page

This module implements the attendance risk prediction page for the
Campus Companion AI application. It loads the trained attendance_model.pkl
and uses real ML predictions to identify students at risk of low attendance.
All random predictions have been replaced with model.predict().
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
MODEL_PATH   = os.path.join(PROJECT_ROOT, "saved_models", "attendance_model.pkl")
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

# Risk colours for the gauge
RISK_CONFIG = {
    "Safe":     {"pct": 15,  "color": "#27ae60"},
    "Warning":  {"pct": 55,  "color": "#f39c12"},
    "Critical": {"pct": 90,  "color": "#e74c3c"},
}


@st.cache_resource
def load_model_and_encoders():
    """
    Load the attendance risk model and all required LabelEncoders.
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
        "AttendanceRisk":   "attendance_risk_encoder.pkl",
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


def show_attendance() -> None:
    """
    Render the attendance risk prediction page with student input
    controls, real ML risk assessment, and intervention suggestions.
    """
    st.title("📊 Attendance Risk Prediction")
    st.markdown(
        "Predict which students may be at risk of low attendance and "
        "take proactive measures to support their academic success."
    )

    # --- Load model and encoders ---
    try:
        model, encoders = load_model_and_encoders()
    except Exception as exc:
        st.error(f"❌ Failed to load attendance model or encoders: {exc}")
        st.info(
            "Please ensure the following files exist:\n"
            "- `saved_models/attendance_model.pkl`\n"
            "- `saved_models/encoders/` (all encoder `.pkl` files)"
        )
        return

    st.success("✅ Attendance risk model loaded successfully.", icon="🤖")

    # --- Student Attendance Inputs ---
    st.subheader("📥 Student Attendance Details")

    col1, col2 = st.columns(2)

    with col1:
        student_id = st.text_input("Student ID (optional)", placeholder="e.g., S12345")

        current_attendance = st.slider(
            "Current Attendance (%)",
            min_value=0, max_value=100, value=75,
        )

        classes_missed = st.number_input(
            "Classes Missed",
            min_value=0, max_value=40, value=8, step=1,
        )

        classes_remaining = st.number_input(
            "Classes Remaining",
            min_value=0, max_value=40, value=32, step=1,
        )

    with col2:
        planned_leave = st.number_input(
            "Planned Leave Days",
            min_value=0, max_value=5, value=1, step=1,
        )

        is_exam_week = st.selectbox("Exam Week?", options=["No", "Yes"])

        year_of_study = st.selectbox(
            "Year of Study (context only)",
            options=["1st Year", "2nd Year", "3rd Year", "4th Year"],
        )

        department = st.selectbox(
            "Department (context only)",
            options=["Computer Science", "Information Technology",
                     "Electronics", "Mechanical", "Civil",
                     "Electrical", "Other"],
        )

    with st.expander("📋 Campus Context (optional — improves accuracy)"):
        col3, col4 = st.columns(2)
        with col3:
            day_of_week    = st.selectbox(
                "Day of the Week",
                options=["Monday", "Tuesday", "Wednesday", "Thursday",
                         "Friday", "Saturday", "Sunday"],
            )
            time_slot_label = st.select_slider(
                "Time of Day",
                options=list(TIME_SLOT_MAP.keys()),
                value="10:00 AM",
            )
            weather = st.selectbox("Weather Condition", options=["Sunny", "Cloudy", "Rainy"])
        with col4:
            is_lunch_break = st.selectbox("Lunch Break Time?",   options=["No", "Yes"])
            classes_ended  = st.selectbox("Classes Just Ended?", options=["No", "Yes"])
            student_count  = st.number_input(
                "Students Nearby (approx.)",
                min_value=10, max_value=500, value=150, step=10,
            )
            library_seats = st.number_input(
                "Library Seats Available",
                min_value=0, max_value=400, value=200, step=10,
            )

    # --- Predict Button ---
    if st.button("🔮 Assess Attendance Risk", type="primary"):
        with st.spinner("Analysing attendance risk..."):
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
                    "AttendancePercentage":  float(current_attendance),
                    "ClassesMissed":         int(classes_missed),
                    "ClassesRemaining":      int(classes_remaining),
                    "PlannedLeaveDays":      int(planned_leave),
                }

                X            = build_feature_vector(inputs, encoders)
                pred_encoded = model.predict(X)[0]
                pred_label   = encoders["AttendanceRisk"].inverse_transform([pred_encoded])[0]

                # --- Results Section ---
                st.subheader("📊 Risk Assessment Results")

                risk_pct   = RISK_CONFIG.get(pred_label, {"pct": 50})["pct"]
                risk_color = RISK_CONFIG.get(pred_label, {"color": "gray"})["color"]

                fig = go.Figure(
                    go.Indicator(
                        mode="gauge+number",
                        value=risk_pct,
                        number={"suffix": "%", "font": {"size": 28}},
                        domain={"x": [0, 1], "y": [0, 1]},
                        title={"text": f"Attendance Risk Level: <b>{pred_label}</b>",
                               "font": {"size": 18}},
                        gauge={
                            "axis": {"range": [0, 100]},
                            "bar": {"color": risk_color},
                            "steps": [
                                {"range": [0, 33],  "color": "#c8f7c5"},
                                {"range": [33, 66], "color": "#fef9e7"},
                                {"range": [66, 100], "color": "#fadbd8"},
                            ],
                            "threshold": {
                                "line": {"color": "black", "width": 3},
                                "thickness": 0.75,
                                "value": risk_pct,
                            },
                        },
                    )
                )
                fig.update_layout(height=300)
                st.plotly_chart(fig, width='stretch')

                # Risk level messages
                if pred_label == "Safe":
                    st.success("✅ Attendance is healthy.")
                elif pred_label == "Warning":
                    st.warning("🟡 Attendance needs attention.")
                elif pred_label == "Critical":
                    st.error("🔴 Immediate improvement recommended.")
                else:
                    st.info(f"Predicted risk level: **{pred_label}**")

                id_label = f" for **{student_id}**" if student_id.strip() else ""
                st.caption(
                    f"Model: attendance_model.pkl{id_label} | "
                    f"Attendance: {current_attendance}% | "
                    f"Missed: {classes_missed} | Exam Week: {is_exam_week}"
                )

            except Exception as exc:
                st.error(f"❌ Prediction failed: {exc}")
                st.info("Please check that all input values are valid and try again.")

    # --- Info Section ---
    with st.expander("ℹ️ About this Prediction"):
        st.markdown(
            "The attendance risk model uses a trained **Random Forest Classifier** "
            "(`attendance_model.pkl`) to identify students at risk based on:\n\n"
            "- **Attendance percentage**: Current attendance rate\n"
            "- **Classes missed & remaining**: Workload context\n"
            "- **Planned leave days**: Upcoming absences\n"
            "- **Exam week**: Higher pressure periods\n"
            "- **Campus context**: Day, time, weather, student activity\n\n"
            "**Predictions:** `Safe` | `Warning` | `Critical`"
        )
