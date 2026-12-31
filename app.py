import streamlit as st
from streamlit_option_menu import option_menu
from app.theme import apply_theme
from app.preprocessing import show_preprocessing
from app.home import show_home
from app.upload import upload_dataset
from app.preview import show_preview
from app.summary import show_summary
from app.column_info import show_column_info
from app.statistics import show_statistics
from app.visualization import show_visualization
from app.ml import show_ml
from app.feature_engineering import show_feature_engineering
from app.rag_chat import show_rag_chat
from app.agent_chat import show_agent_chat
from app.prediction import show_prediction
from app.team_chat import show_team_chat
from app.data_flow import sync_dataset, fe_input_df, final_df

from utils.logger import logger

# ==========================================================
# PAGE CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="DataMind AI",
    page_icon="🧠",
    layout="wide"
)

apply_theme()

# ==========================================================
# SIDEBAR — Branding + Navigation
# ==========================================================

with st.sidebar:

    st.markdown(
        '<div class="dm-brand"><div class="dm-logo">🧠</div>'
        '<div class="dm-name">DataMind AI</div>'
        '<div class="dm-version">Version 1.0</div></div>',
        unsafe_allow_html=True
    )

    selected = option_menu(

        menu_title=None,

        options=[
            "Preview", "Summary", "EDA", "Preprocessing",
            "Feature Engineering", "Machine Learning",
            "Prediction", "AI Agent", "Analyst Team", "RAG (PDF)"
        ],

        icons=[
            "eye", "clipboard-data", "bar-chart-line", "brush",
            "gear", "cpu", "bullseye", "robot", "people", "file-earmark-text"
        ],

        menu_icon="cast",

        default_index=0,

        styles={
            "container": {"padding": "4px", "background-color": "transparent"},
            "icon": {"color": "#5eead4", "font-size": "17px"},
            "nav-link": {
                "font-size": "15px",
                "text-align": "left",
                "margin": "5px 2px",
                "border-radius": "9px",
                "color": "#e5ecf8",
                "--hover-color": "#16213f"
            },
            "nav-link-selected": {
                "background": "linear-gradient(120deg, #1d4ed8, #7c3aed)",
                "color": "#ffffff",
                "font-weight": "600"
            },
        }
    )

# ==========================================================
# HOME
# ==========================================================

home_slot = st.container()

logger.info("DataMind AI Started Successfully")

# ==========================================================
# UPLOAD DATASET
# ==========================================================

df = upload_dataset()

# full feature cards before an upload, folded away once you are working
with home_slot:
    show_home(compact=df is not None)

# ==========================================================
# ROUTE TO SELECTED SECTION
# ==========================================================

if df is not None:

    st.success("✅ Dataset Loaded Successfully")

    # A new upload clears everything derived from the previous dataset
    sync_dataset(st.session_state, df)

    raw_df = df

    # ------------------------------------------------------
    # Flow:  raw -> Preprocessing -> Feature Engineering -> ML
    # ------------------------------------------------------

    if selected == "Preview":
        show_preview(raw_df)

    elif selected == "Summary":
        show_summary(raw_df)
        show_column_info(raw_df)
        show_statistics(raw_df)

    elif selected == "EDA":
        show_visualization(raw_df)

    elif selected == "Preprocessing":
        show_preprocessing(raw_df)

    elif selected == "Feature Engineering":
        show_feature_engineering(fe_input_df(st.session_state, raw_df))

    elif selected == "Machine Learning":
        show_ml(final_df(st.session_state, raw_df))

    elif selected == "Prediction":
        show_prediction()

    elif selected == "AI Agent":
        show_agent_chat(final_df(st.session_state, raw_df))

    elif selected == "Analyst Team":
        show_team_chat(final_df(st.session_state, raw_df))

    elif selected == "RAG (PDF)":
        show_rag_chat()


st.markdown("---")
