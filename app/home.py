import streamlit as st

FEATURES = [
    ("Upload CSV / Excel", "Load your dataset from a CSV or Excel file."),
    ("Dataset Preview", "Look through the rows before changing anything."),
    ("Dataset Summary", "Shape, column types and missing values at a glance."),
    ("Statistical Summary", "Averages, spread and ranges for numeric columns."),
    ("Visualizations", "Explore distributions and relationships with charts."),
    ("Data Preprocessing", "Impute, encode, convert and scale many columns at once."),
    ("Feature Engineering", "Build, select and clean features."),
    ("Machine Learning", "Train, compare and tune models."),
    ("Prediction", "Try your trained model on new values."),
    ("AI Agent", "Ask questions about your data in plain language."),
    ("Analyst Team", "Planner, explorer, modeler and reporter working together."),
    ("RAG over PDFs", "Get answers from a PDF with page citations."),
]


def feature_grid():

    cards = "".join(
        f'<div class="dm-card"><div class="dm-title">{title}</div><div class="dm-text">{text}</div></div>'
        for title, text in FEATURES
    )

    return f'<div class="dm-grid">{cards}</div>'


def show_home(compact=False):

    st.title("DataMind AI")
    st.subheader("An Agentic GenAI Platform for Automated Data Science")

    if compact:

        with st.expander("Platform Features"):
            st.markdown(feature_grid(), unsafe_allow_html=True)

    else:

        st.info("Upload a dataset to start the data science workflow.")
        st.header("Platform Features")
        st.markdown(feature_grid(), unsafe_allow_html=True)
