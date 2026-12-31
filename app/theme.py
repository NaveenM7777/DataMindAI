"""One place for the look of every page: colours, type, cards, inputs and charts."""

import matplotlib
import streamlit as st

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@500;600;700&family=Inter:wght@400;500;600&display=swap');

:root {
  --navy: #0a1020; --panel: #121a30; --line: #243152; --text: #e5ecf8; --muted: #9aa8c4;
  --cyan: #22d3ee; --teal: #2dd4bf; --blue: #3b82f6; --purple: #8b5cf6;
}
html, body, .stApp, .stMarkdown, button, input, textarea { font-family: 'Inter', sans-serif; }
.stApp { background: radial-gradient(900px 500px at 85% -10%, #1a2350 0%, var(--navy) 60%); color: var(--text); }
h1, h2, h3 { font-family: 'Sora', sans-serif !important; letter-spacing: -0.01em; }
h1 { font-size: 2.1rem !important; }
h2 { font-size: 1.5rem !important; }
h3 { font-size: 1.2rem !important; }

div[data-testid="stMetric"], div[data-testid="stExpander"] details {
  background: var(--panel); border: 1px solid var(--line); border-radius: 12px;
}
div[data-testid="stMetric"] { padding: 12px 16px; border-top: 2px solid var(--cyan); }
div[data-testid="stDataFrame"] { border: 1px solid var(--line); border-radius: 10px; overflow: hidden; }
div[data-testid="stChatMessage"] { background: var(--panel); border: 1px solid var(--line); border-radius: 12px; }

.stButton > button, .stDownloadButton > button {
  background: linear-gradient(120deg, #2563eb, #7c3aed); color: #fff; font-weight: 600;
  border: 1px solid transparent; border-radius: 9px;
}
.stButton > button:hover, .stDownloadButton > button:hover { border-color: var(--cyan); color: #fff; }
.stButton > button:focus-visible { outline: 2px solid var(--cyan); outline-offset: 2px; }
.stButton > button:disabled { background: var(--panel); color: var(--muted); }
div[data-baseweb="select"] > div, .stTextInput input, .stNumberInput input, .stTextArea textarea {
  background: var(--panel) !important; border-color: var(--line) !important;
}
span[data-baseweb="tag"] { background: #1d4ed8 !important; }

section[data-testid="stSidebar"] { background: #070b17; border-right: 1px solid var(--line); }
.dm-brand { text-align: center; padding: 4px 0 14px; border-bottom: 1px solid var(--line); margin-bottom: 8px; }
.dm-brand .dm-logo { font-size: 2.2rem; }
.dm-brand .dm-name { font: 700 1.35rem 'Sora', sans-serif;
  background: linear-gradient(90deg, var(--teal), var(--cyan), var(--purple));
  -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
.dm-brand .dm-version { display: inline-block; margin-top: 4px; padding: 1px 10px; font-size: .75rem;
  color: var(--muted); border: 1px solid var(--line); border-radius: 99px; }

.dm-grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 14px; margin: 8px 0 18px; }
.dm-card { background: linear-gradient(150deg, #151f3a, #10172b); border: 1px solid var(--line);
  border-radius: 14px; padding: 16px 18px; transition: border-color .2s, transform .2s; }
.dm-card:hover { border-color: var(--cyan); transform: translateY(-2px); }
.dm-card .dm-title { font: 600 1rem 'Sora', sans-serif; margin: 0 0 6px; }
.dm-card .dm-text { color: var(--muted); font-size: .88rem; line-height: 1.5; }
@media (max-width: 1000px) { .dm-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
@media (max-width: 640px) { .dm-grid { grid-template-columns: 1fr; } }
@media (prefers-reduced-motion: reduce) { .dm-card { transition: none; } .dm-card:hover { transform: none; } }
</style>
"""


def apply_theme():

    st.markdown(CSS, unsafe_allow_html=True)

    matplotlib.rcParams.update({
        "figure.facecolor": "#121a30", "axes.facecolor": "#121a30", "savefig.facecolor": "#121a30",
        "text.color": "#e5ecf8", "axes.labelcolor": "#e5ecf8", "axes.titlecolor": "#e5ecf8",
        "xtick.color": "#9aa8c4", "ytick.color": "#9aa8c4", "axes.edgecolor": "#243152",
        "legend.facecolor": "#121a30",
        "axes.prop_cycle": matplotlib.cycler(color=["#22d3ee", "#8b5cf6", "#2dd4bf", "#3b82f6"]),
    })
