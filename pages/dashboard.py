"""
Dashboard Page

This module implements the main dashboard page for the Campus Companion AI
application. It provides an overview of all three prediction services
(canteen, library, attendance) in a single view, displaying summary
metrics, key visualizations, and quick-access navigation cards. The
dashboard serves as the landing page for the application.
"""

import streamlit as st
import plotly.graph_objects as go
import pandas as pd
from typing import Optional


def show_dashboard() -> None:
    """
    Render the main dashboard page with summary cards and overview metrics
    for all three prediction services.
    """

    # --- Hero Section ---
    st.markdown(
        """
        <div class="dashboard-title">
            <h1>🏫 Campus Companion AI</h1>
            <p class="subtitle">AI-powered Smart Campus Prediction System</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="dashboard-description">
            Campus Companion AI is an intelligent machine learning system that helps
            students and faculty make data-driven decisions about campus life.
            Predict canteen crowd levels, check library seat availability, and
            monitor attendance risk — all in one place.
        </div>
        """,
        unsafe_allow_html=True,
    )

    # --- Key Metrics Row ---
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            label="🍽️ Canteen Crowd",
            value="Moderate",
            delta="10% vs last hour",
            help="Current predicted canteen crowd level",
        )

    with col2:
        st.metric(
            label="📚 Library Occupancy",
            value="65% Full",
            delta="-5% vs yesterday",
            help="Current predicted library seat occupancy",
        )

    with col3:
        st.metric(
            label="📊 Attendance Risk",
            value="12 Students",
            delta="2 at high risk",
            help="Students identified with attendance risk",
        )

    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

    # --- Information Cards ---
    st.subheader("🔍 Prediction Modules")

    card_col1, card_col2, card_col3 = st.columns(3)

    with card_col1:
        st.markdown(
            """
            <div class="info-card">
                <div class="card-icon">🍽️</div>
                <h3>Canteen Crowd Predictor</h3>
                <p>
                    Predict how crowded the campus canteen will be at different
                    times of the day. Plan your meals to avoid long queues and
                    find the best time to grab a bite.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with card_col2:
        st.markdown(
            """
            <div class="info-card">
                <div class="card-icon">📚</div>
                <h3>Library Seat Availability</h3>
                <p>
                    Check how many seats are likely to be available in the
                    library before you walk over. Find the perfect study spot
                    without the guesswork.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with card_col3:
        st.markdown(
            """
            <div class="info-card">
                <div class="card-icon">🎓</div>
                <h3>Attendance Risk Predictor</h3>
                <p>
                    Identify students who may be at risk of low attendance and
                    take proactive measures to support their academic success
                    with early intervention.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

    # --- Today's Overview Chart ---
    st.subheader("📈 Today's Campus Activity Overview")

    times = ["8 AM", "10 AM", "12 PM", "2 PM", "4 PM", "6 PM", "8 PM"]
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=times,
            y=[20, 45, 85, 60, 55, 70, 30],
            mode="lines+markers",
            name="Canteen Crowd %",
            line=dict(color="#e74c3c", width=3),
            marker=dict(size=8, color="#e74c3c"),
        )
    )

    fig.add_trace(
        go.Scatter(
            x=times,
            y=[90, 75, 50, 65, 70, 55, 40],
            mode="lines+markers",
            name="Library Occupancy %",
            line=dict(color="#3498db", width=3),
            marker=dict(size=8, color="#3498db"),
        )
    )

    fig.update_layout(
        title=dict(
            text="Predicted Campus Activity Throughout the Day",
            font=dict(size=18, color="#1a1a2e"),
        ),
        xaxis_title="Time of Day",
        yaxis_title="Percentage (%)",
        height=400,
        hovermode="x unified",
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Arial, sans-serif"),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
        ),
        margin=dict(l=40, r=40, t=60, b=40),
    )

    fig.update_xaxes(gridcolor="#f0f0f0", showgrid=True)
    fig.update_yaxes(gridcolor="#f0f0f0", showgrid=True, range=[0, 100])

    st.plotly_chart(fig, width='stretch')

    # --- Footer ---
    st.markdown(
        """
        <div class="app-footer">
            <p class="footer-title">Campus Companion AI</p>
            <p>Machine Learning Project</p>
            <p>Developed using Python, Scikit-Learn and Streamlit</p>
        </div>
        """,
        unsafe_allow_html=True,
    )