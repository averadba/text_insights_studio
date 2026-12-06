import pandas as pd
import streamlit as st

from tis.config import ID_COL, LANG_COL, TEXT_COL
from tis.preprocessing import PreprocessConfig, apply_pipeline, corpus_mask, get_lemmatizer
from tis.validation import is_valid_text
from ui import components as ui
from ui import state

ss = st.session_state
ui.page_header("Two independent pipelines: one for sentiment input, one for topic modeling input.")
if not ui.require_data():
    st.stop()

with st.expander(":material/school: Why two pipelines?"):
    st.markdown(
        "Sentiment engines read **negations** (*not*, *no*, *nunca*), **intensifiers**, **punctuation** "
        "(*great!!*), **capitalisation** and **emojis** as signal, so the sentiment pipeline is light by default. "
        "Topic models count words, so the topic pipeline lowercases and removes stopwords, punctuation and "
        "numbers to keep the vocabulary about *content*. Accented characters (á, é, ñ, ü) are always preserved.")

FIELDS = [
    ("lowercase", "Lowercase"), ("remove_punctuation", "Remove punctuation"),
    ("remove_special", "Remove special characters"), ("remove_urls", "Remove URLs"),
    ("remove_html", "Remove HTML tags"), ("remove_stopwords", "Remove stopwords"),
    ("remove_numbers", "Remove numbers"), ("lemmatize", "Lemmatize (English WordNet; Spanish → stemming)"),
    ("stem", "Stem (Snowball EN/ES)"), ("mask_pii", "Mask personal information (emails, phones, IDs…)"),
]
RISKY_FOR_SENTIMENT = {"remove_punctuation", "remove_stopwords", "lowercase", "stem", "lemmatize", "remove_special"}


def editor(prefix: str, cfg: PreprocessConfig, sentiment: bool) -> PreprocessConfig:
    vals = {}
    for f, label in FIELDS:
        vals[f] = st.checkbox(label, value=getattr(cfg, f), key=f"{prefix}_{f}")
    vals["language"] = st.selectbox("Stopword language", ["en+es", "en", "es"],
                                    index=["en+es", "en", "es"].index(cfg.language), key=f"{prefix}_lang")
    vals["keep_negations"] = st.checkbox("Keep negations when removing stopwords", value=cfg.keep_negations,
                                         key=f"{prefix}_neg", disabled=not vals["remove_stopwords"])
    custom = st.text_input("Custom stopwords (comma-separated)", ", ".join(cfg.custom_stopwords),
                           key=f"{prefix}_custom")
    vals["custom_stopwords"] = [w.strip() for w in custom.split(",") if w.strip()]
    if sentiment:
        risky = [label for f, label in FIELDS if f in RISKY_FOR_SENTIMENT and vals[f]]
        if risky:
            st.warning("These options remove signals sentiment engines rely on: " + ", ".join(risky) +
                       ". Keep them only with a methodological reason.", icon=":material/warning:")
        if vals["remove_stopwords"] and not vals["keep_negations"]:
            st.error("Removing negations reverses meaning (*not good* → *good*).", icon=":material/error:")
    return PreprocessConfig(**vals, drop_duplicates=cfg.drop_duplicates, min_words=cfg.min_words)


with st.form("prep_form"):
    c1, c2 = st.columns(2)
    with c1.container(border=True):
        st.markdown("#### :material/sentiment_satisfied: Sentiment pipeline")
        sent_cfg = editor("ps", ss.sent_cfg, True)
    with c2.container(border=True):
        st.markdown("#### :material/hub: Topic modeling pipeline")
        topic_cfg = editor("pt", ss.topic_cfg, False)
    with st.container(border=True):
        st.markdown("#### :material/rule: Corpus filters (apply to both pipelines)")
        cc1, cc2 = st.columns(2)
        drop_dup = cc1.checkbox("Remove duplicate responses", value=ss.topic_cfg.drop_duplicates,
                                help="Keeps the first occurrence of identical text.")
        min_words = cc2.number_input("Minimum word count", 0, 50, ss.topic_cfg.min_words)
    submitted = st.form_submit_button("Apply preprocessing", type="primary", icon=":material/play_arrow:")

if submitted:
    for cfg in (sent_cfg, topic_cfg):
        cfg.drop_duplicates, cfg.min_words = drop_dup, int(min_words)
    if (sent_cfg.lemmatize or topic_cfg.lemmatize) and get_lemmatizer() is None:
        st.warning("WordNet lemmatizer unavailable (corpus download failed); stemming is used instead.",
                   icon=":material/warning:")
        for cfg in (sent_cfg, topic_cfg):
            if cfg.lemmatize:
                cfg.lemmatize, cfg.stem = False, True
    with st.spinner("Preprocessing…"):
        corpus = ss.corpus
        valid = is_valid_text(corpus[TEXT_COL])
        sent = apply_pipeline(corpus, TEXT_COL, sent_cfg, LANG_COL)
        top = apply_pipeline(corpus, TEXT_COL, topic_cfg, LANG_COL)
        keep = valid & corpus_mask(corpus[TEXT_COL].where(valid, ""), topic_cfg)
    ss.sent_cfg, ss.topic_cfg = sent_cfg, topic_cfg
    ss.sent_text = pd.Series(sent.values, index=corpus[ID_COL].values)
    ss.topic_text = pd.Series(top.values, index=corpus[ID_COL].values)
    ss.meta["keep_ids"] = set(corpus.loc[keep, ID_COL])
    state.reset_results("prep")
    state.audit("preprocessing_applied", sentiment_cfg=sent_cfg.to_dict(), topic_cfg=topic_cfg.to_dict(),
                kept=int(keep.sum()))
    st.toast("Preprocessing applied — previous sentiment/topic results were cleared.", icon=":material/check:")

if ss.sent_text is None:
    st.info("Apply preprocessing to continue. Defaults are sensible for most survey data.", icon=":material/info:")
    st.stop()

corpus = state.analysis_corpus()
ui.kpis([("Responses kept", f"{len(corpus):,}", "After removing empty/placeholder, duplicate and short responses."),
         ("Removed", f"{len(ss.corpus) - len(corpus):,}", None),
         ("Avg. words (topic input)", f"{ss.topic_text.loc[corpus[ID_COL]].str.split().str.len().mean():.1f}", None)])
st.subheader("Side-by-side preview", anchor=False)
n = st.slider("Rows to preview", 5, 100, 15, key="prep_preview_n")
prev = corpus[[ID_COL, TEXT_COL]].head(n).copy()
prev["Sentiment input"] = ss.sent_text.loc[prev[ID_COL]].values
prev["Topic input"] = ss.topic_text.loc[prev[ID_COL]].values
st.dataframe(prev.rename(columns={ID_COL: "ID", TEXT_COL: "Original"}), hide_index=True)
st.page_link("app_pages/exploration.py", label="Next: Exploratory text analysis", icon=":material/arrow_forward:")
