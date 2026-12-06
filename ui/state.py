"""Session-state management shared across pages."""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from tis.config import (CORTEX_EMBED_MODELS, CORTEX_LLM_MODELS, DEFAULT_THRESHOLDS, ID_COL,
                        MIN_GROUP_SIZE_DEFAULT, TEXT_COL)
from tis.preprocessing import sentiment_defaults, topic_defaults
from tis.privacy import AuditLog
from tis.viz import ChartPrefs

DEFAULTS = {
    "raw_df": None, "corpus": None, "meta": {}, "quality": None,
    "sent_cfg": None, "topic_cfg": None, "sent_text": None, "topic_text": None,
    "sentiment": None, "sentiment_meta": {},
    "topic_result": None, "topic_assign": None, "topic_meta": {}, "topic_names": {}, "topic_desc": {},
    "topic_hidden": [], "eval_df": None, "eval_meta": {},
    "absa": None, "absa_meta": {}, "aspect_map": {},
    "embeddings_cache": {},
    "summary": None, "summary_meta": {},
    "thresholds": dict(DEFAULT_THRESHOLDS), "mixed_policy": "exclude", "allow_mixed": True,
    "min_group": MIN_GROUP_SIZE_DEFAULT, "allow_verbatims": True, "mask_display_pii": True,
    "chart_prefs": None, "sf_enabled": True, "sf_caps": None, "sf_error": None,
    "consent_cortex": False, "consent_persist": False, "verbatim_unlocked": False,
}


def init() -> None:
    for k, v in DEFAULTS.items():
        if k not in st.session_state:
            st.session_state[k] = v.copy() if isinstance(v, (dict, list)) else v
    if st.session_state.sent_cfg is None:
        st.session_state.sent_cfg = sentiment_defaults()
    if st.session_state.topic_cfg is None:
        st.session_state.topic_cfg = topic_defaults()
    if st.session_state.chart_prefs is None:
        prefs = ChartPrefs()
        try:
            if st.context.theme.type == "dark":
                prefs.theme = "dark"
        except Exception:
            pass
        st.session_state.chart_prefs = prefs
    if "audit" not in st.session_state:
        st.session_state.audit = AuditLog()


def audit(action: str, **details) -> None:
    st.session_state.audit.log(action, **details)


def prefs() -> ChartPrefs:
    return st.session_state.chart_prefs


def has_data() -> bool:
    c = st.session_state.get("corpus")
    return c is not None and len(c) > 0


def reset_results(from_stage: str = "data") -> None:
    """Invalidate downstream results when upstream inputs change."""
    keys = {"data": ["sentiment", "topic_result", "topic_assign", "absa", "eval_df", "summary", "sent_text",
                     "topic_text", "quality"],
            "prep": ["sentiment", "topic_result", "topic_assign", "absa", "eval_df", "summary"]}[from_stage]
    for k in keys:
        st.session_state[k] = None
    if from_stage == "data":
        st.session_state.embeddings_cache = {}
    st.session_state.topic_names, st.session_state.topic_desc, st.session_state.topic_hidden = {}, {}, []


def set_corpus(raw: pd.DataFrame, corpus: pd.DataFrame, meta: dict) -> None:
    st.session_state.raw_df = raw
    st.session_state.corpus = corpus
    st.session_state.meta = meta
    reset_results("data")
    audit("data_loaded", source=meta.get("source"), rows=len(corpus), text_columns=meta.get("text_cols"))


def ensure_preprocessed() -> None:
    """Apply the current (default) pipelines if the user skipped preprocessing."""
    ss = st.session_state
    if ss.sent_text is not None or not has_data():
        return
    from tis.config import LANG_COL
    from tis.preprocessing import apply_pipeline, corpus_mask
    from tis.validation import is_valid_text
    corpus = ss.corpus
    valid = is_valid_text(corpus[TEXT_COL])
    ss.sent_text = pd.Series(apply_pipeline(corpus, TEXT_COL, ss.sent_cfg, LANG_COL).values, index=corpus[ID_COL].values)
    ss.topic_text = pd.Series(apply_pipeline(corpus, TEXT_COL, ss.topic_cfg, LANG_COL).values,
                              index=corpus[ID_COL].values)
    keep = valid & corpus_mask(corpus[TEXT_COL].where(valid, ""), ss.topic_cfg)
    ss.meta["keep_ids"] = set(corpus.loc[keep, ID_COL])
    audit("preprocessing_defaults_applied", kept=int(keep.sum()))


def analysis_corpus() -> pd.DataFrame:
    """Corpus rows that survived preprocessing filters (dup / min-words)."""
    c = st.session_state.corpus
    keep = st.session_state.meta.get("keep_ids")
    if keep is not None:
        c = c[c[ID_COL].isin(keep)]
    return c


# ----------------------------------------------------------- Snowflake
def secrets_configured() -> bool:
    try:
        return "connections" in st.secrets and "snowflake" in st.secrets["connections"]
    except Exception:
        return False


def sf_session():
    """Snowpark session or None. Never raises."""
    if not st.session_state.sf_enabled or not secrets_configured():
        return None
    try:
        from tis.snowflake_backend import get_session
        return get_session()
    except Exception as e:  # bad credentials, network, missing package
        st.session_state.sf_error = str(e)[:500]
        return None


def sf_caps() -> dict:
    if st.session_state.sf_caps is None:
        s = sf_session()
        if s is None:
            return {"ai_sentiment": False, "ai_classify": False, "llm": [], "embed": [], "connected": False}
        from tis.snowflake_backend import probe_capabilities, session_context
        try:
            caps = probe_capabilities(s, CORTEX_LLM_MODELS, CORTEX_EMBED_MODELS)
            caps["context"] = session_context(s)
            caps["connected"] = True
        except Exception as e:
            st.session_state.sf_error = str(e)[:500]
            caps = {"ai_sentiment": False, "ai_classify": False, "llm": [], "embed": [], "connected": False}
        st.session_state.sf_caps = caps
    return st.session_state.sf_caps


def cortex_ready() -> bool:
    return bool(sf_caps().get("connected")) and st.session_state.consent_cortex


# ----------------------------------------------------------- combined
def topic_label_series() -> pd.DataFrame | None:
    ta = st.session_state.topic_assign
    if ta is None:
        return None
    names = st.session_state.topic_names
    hidden = set(st.session_state.topic_hidden)
    out = ta[[ID_COL, "topic_adjusted", "strength"]].copy()

    def _name(t):
        if t is None or (isinstance(t, float) and np.isnan(t)) or int(t) < 0 or int(t) in hidden:
            return "Other / Unassigned"
        return names.get(int(t), f"Topic {int(t)}")
    out["topic"] = out["topic_adjusted"].map(_name)
    return out.rename(columns={"strength": "topic_strength", "topic_adjusted": "topic_id"})


def combined() -> pd.DataFrame | None:
    """Corpus + sentiment + topic columns (unfiltered)."""
    if not has_data():
        return None
    ensure_preprocessed()
    df = analysis_corpus().copy()
    s = st.session_state.sentiment
    if s is not None:
        cols = ["id", "score", "sentiment", "raw_score", "score_type", "method", "explanation", "is_mixed"]
        df = df.merge(s[[c for c in cols if c in s]].rename(columns={"id": ID_COL}), on=ID_COL, how="left")
    t = topic_label_series()
    if t is not None:
        df = df.merge(t, on=ID_COL, how="left")
        df["topic"] = df["topic"].fillna("Other / Unassigned")
    df["_tis_words"] = df[TEXT_COL].fillna("").str.split().str.len()
    return df
