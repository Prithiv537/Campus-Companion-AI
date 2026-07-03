"""
Campus Companion AI - Main Application Entry Point

This is the main entry point for the Campus Companion AI Streamlit application.
It initializes the multi-page Streamlit app, configures the page settings,
and orchestrates navigation between the dashboard, canteen crowd level
prediction, library seat availability prediction, and attendance risk
prediction pages.

Usage:
    streamlit run app.py
"""

import os
import streamlit as st


# --- Page Configuration ---
st.set_page_config(
    page_title="Campus Companion AI",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# Load custom CSS
# ---------------------------------------------------------------------------
_HERE = os.path.dirname(os.path.abspath(__file__))
CSS_PATH = os.path.join(_HERE, "assets", "styles.css")

if os.path.exists(CSS_PATH):
    with open(CSS_PATH) as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)


def main() -> None:
    """
    Main entry point for the Campus Companion AI application.

    Sets up the sidebar navigation and renders the selected page.
    """
    # --- Sidebar Header ---
    st.sidebar.markdown(
        """
        <div style="text-align: center; padding: 0.5rem 0;">
            <span style="font-size: 2rem;">🎓</span>
            <h3 style="margin: 0.3rem 0 0 0; color: #1a1a2e;">
                Campus Companion AI
            </h3>
            <span class="version-badge">Version 1.0</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.sidebar.markdown("---")

    # --- Navigation ---
    page_options = {
        "🏠 Dashboard": "dashboard",
        "🍽️ Canteen Crowd Level": "canteen",
        "📚 Library Seat Availability": "library",
        "📊 Attendance Risk": "attendance",
    }

    selected_page = st.sidebar.radio("Navigate to", list(page_options.keys()))

    st.sidebar.markdown("---")

    # --- Developer Information ---
    st.sidebar.markdown(
        """
        <div class="dev-info">
            <p><strong>👨‍💻 Developer</strong></p>
            <p>Machine Learning Project</p>
            <p>Python · Scikit-Learn · Streamlit</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.sidebar.markdown(
        """
        <div style="text-align: center; font-size: 0.75rem; color: #aaa; padding-top: 1rem;">
            © 2026 Campus Companion AI
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Route to the selected page
    page_key = page_options[selected_page]

    if page_key == "dashboard":
        from pages.dashboard import show_dashboard

        show_dashboard()
    elif page_key == "canteen":
        from pages.canteen import show_canteen

        show_canteen()
    elif page_key == "library":
        from pages.library import show_library

        show_library()
    elif page_key == "attendance":
        from pages.attendance import show_attendance

        show_attendance()


if __name__ == "__main__":
    main()