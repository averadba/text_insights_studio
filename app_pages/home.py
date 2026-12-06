import streamlit as st

from tis.config import DISCLAIMER, LEGAL_NOTICE
from ui import state

st.caption("Sentiment analysis, topic discovery and exploratory text analytics for open-ended feedback — "
           "no programming required.")

steps = [
    (":material/upload_file:", "Import data", "app_pages/data_import.py", "Files, text, Snowflake or samples"),
    (":material/search_insights:", "Explore", "app_pages/exploration.py", "Frequencies, n-grams, word clouds"),
    (":material/sentiment_satisfied:", "Analyze sentiment", "app_pages/sentiment.py", "Five-point scale + mixed"),
    (":material/hub:", "Discover topics", "app_pages/topics.py", "LDA, NMF, semantic, LLM themes"),
    (":material/insights:", "Generate insights", "app_pages/insights.py", "Priority matrix, AI summary"),
    (":material/download:", "Export", "app_pages/export.py", "Excel, CSV, JSON, HTML, PDF"),
]
st.subheader("Guided workflow", anchor=False)
cols = st.columns(3) + st.columns(3)
done = {
    "Import data": state.has_data(),
    "Explore": state.has_data(),
    "Analyze sentiment": st.session_state.sentiment is not None,
    "Discover topics": st.session_state.topic_assign is not None,
    "Generate insights": st.session_state.summary is not None,
    "Export": False,
}
for i, (col, (icon, title, page, desc)) in enumerate(zip(cols, steps), start=1):
    with col.container(border=True, height="stretch"):
        badge = ":green-badge[:material/check: Done]" if done[title] else f":gray-badge[Step {i}]"
        st.markdown(f"{badge} {icon} **{title}**")
        st.caption(desc)
        st.page_link(page, label="Open", icon=":material/arrow_forward:")

left, right = st.columns([3, 2])
with left:
    st.subheader("What you can do", anchor=False)
    st.markdown(
        "- **Import** Excel (with sheet selection), CSV, TXT, pasted text, an authorised Snowflake table, "
        "or seven synthetic sample datasets.\n"
        "- **Assess data quality**: missing, duplicate, language mix and potential personal information.\n"
        "- **Preprocess** with separate pipelines for sentiment (keeps negations, punctuation, emojis) and "
        "topics (normalised vocabulary).\n"
        "- **Score sentiment** per response with transparent local engines or Snowflake Cortex, including "
        "aspect-based sentiment.\n"
        "- **Discover topics** with LDA, NMF, semantic embedding clustering or Cortex LLM thematic analysis, "
        "with automatic selection of the number of topics.\n"
        "- **Prioritise** with an integrated sentiment × topic dashboard and a topic priority matrix.\n"
        "- **Report** with grounded summaries that are checked against the computed numbers.")
    if not state.has_data():
        if st.button("Try it now with a sample dataset", type="primary", icon=":material/play_arrow:"):
            from tis import ingestion, sample_data
            from tis.config import LANG_COL, TEXT_COL
            from tis.utils import detect_languages
            raw = sample_data.generate("Employee engagement survey")
            corpus = ingestion.build_corpus(raw, ["response"], "response_id", "date")
            corpus[LANG_COL] = detect_languages(corpus[TEXT_COL])
            state.set_corpus(raw, corpus, {"source": "Sample: Employee engagement survey",
                                           "text_cols": ["response"], "id_col": "response_id",
                                           "date_col": "date", "group_cols": ["Department", "Region", "Tenure"]})
            st.switch_page("app_pages/exploration.py")
with right:
    st.subheader("Analytics engines", anchor=False)
    with st.container(border=True):
        st.markdown("**Local (always available)**\n\nVADER, VADER + Spanish lexicon, TextBlob, scikit-learn "
                    "LDA / NMF / K-means / agglomerative / HDBSCAN, LSA embeddings.")
    with st.container(border=True):
        connected = state.secrets_configured()
        st.markdown("**Snowflake Cortex (optional)** " +
                    (":green-badge[configured]" if connected else ":gray-badge[not configured]") +
                    "\n\nAI_SENTIMENT, AI_CLASSIFY, AI_EMBED and AI_COMPLETE run inside your Snowflake "
                    "account. Configure in Settings & methodology.")
    st.warning(DISCLAIMER, icon=":material/gavel:")

with st.container(border=True):
    st.markdown(LEGAL_NOTICE)
    ack = st.checkbox("I understand that results are estimates that support, and do not replace, human "
                      "judgement, and I will use them responsibly.", value=st.session_state.get("legal_ack", False),
                      key="home_legal_ack")
    if ack and not st.session_state.get("legal_ack"):
        state.audit("legal_notice_acknowledged")
    st.session_state.legal_ack = ack
