"""Text Insights Studio — Streamlit entrypoint."""
import streamlit as st

from tis.config import APP_NAME, APP_VERSION
from ui import filters, state

st.set_page_config(page_title=APP_NAME, page_icon=":material/insights:", layout="wide",
                   initial_sidebar_state="expanded")
state.init()

P = "app_pages/"
pages = {
    "": [
        st.Page(P + "home.py", title="Home", icon=":material/home:", default=True,
                help="Purpose of the app and the guided workflow from import to export."),
    ],
    "Data": [
        st.Page(P + "data_import.py", title="Data import", icon=":material/upload_file:",
                help="Load Excel, CSV, TXT, pasted text, a Snowflake table, or a synthetic sample. "
                     "Map columns and review data quality."),
        st.Page(P + "preprocessing.py", title="Text preprocessing", icon=":material/cleaning_services:",
                help="Configure separate cleaning pipelines for sentiment and topic modeling."),
    ],
    "Analyze": [
        st.Page(P + "exploration.py", title="Exploratory text analysis", icon=":material/search_insights:",
                help="Word, bigram and trigram frequencies, word clouds, lengths and phrase search."),
        st.Page(P + "sentiment.py", title="Sentiment analysis", icon=":material/sentiment_satisfied:",
                help="Score each response with local or Snowflake Cortex engines and explore the dashboard."),
        st.Page(P + "aspects.py", title="Aspect-based sentiment", icon=":material/category:",
                help="Advanced: sentiment for specific aspects (e.g. leadership, pay) inside each response."),
        st.Page(P + "topics.py", title="Topic modeling", icon=":material/hub:",
                help="LDA, NMF, semantic clustering or Cortex LLM themes, with automatic topic optimization."),
        st.Page(P + "insights.py", title="Sentiment & topic insights", icon=":material/insights:",
                help="Integrated dashboard: sentiment by topic, priority matrix, Sankey and trends."),
    ],
    "Report": [
        st.Page(P + "summary.py", title="AI executive summary", icon=":material/summarize:",
                help="Grounded summaries built only from computed results, with number verification."),
        st.Page(P + "export.py", title="Export results", icon=":material/download:",
                help="Download Excel, CSV, JSON, HTML and PDF outputs with full analysis parameters."),
    ],
    "Configure": [
        st.Page(P + "settings.py", title="Settings & methodology", icon=":material/tune:",
                help="Privacy, thresholds, chart preferences, Snowflake connection, audit log and methods."),
    ],
}
page = st.navigation(pages, position="sidebar")

with st.sidebar:
    st.markdown(f"### :material/insights: {APP_NAME}")
    st.caption(f"v{APP_VERSION}")
    meta = st.session_state.meta
    if state.has_data():
        st.caption(f":material/dataset: **{meta.get('source', 'Data')}** · {len(st.session_state.corpus):,} rows")
    else:
        st.caption(":material/dataset: No data loaded")
    if state.secrets_configured():
        st.caption(":material/cloud_done: Snowflake connection configured")
    else:
        st.caption(":material/computer: Local analytics mode (no Snowflake)")

filters.render_sidebar()

st.title(page.title, anchor=False)
page.run()
