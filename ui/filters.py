"""Global filters rendered in the sidebar and applied to existing results.

Filtering never retrains models; to retrain on a subset use the
"Retrain on filtered data" options on the analysis pages.
"""
from __future__ import annotations

import pandas as pd
import streamlit as st

from tis.config import ALL_SENTIMENT_LABELS, DATE_COL, LANG_COL, TEXT_COL
from tis.exploration import find_responses

from . import state

FILTER_KEYS = ["flt_date", "flt_sent", "flt_score", "flt_topic", "flt_lang", "flt_len", "flt_kw"]


def _reset():
    for k in list(st.session_state.keys()):
        if k in FILTER_KEYS or str(k).startswith("flt_grp_"):
            del st.session_state[k]


def render_sidebar() -> None:
    df = state.combined()
    if df is None:
        return
    group_cols = st.session_state.meta.get("group_cols", [])
    with st.sidebar:
        with st.expander(":material/filter_alt: Global filters", expanded=False):
            st.caption("Filters apply to existing results on every page. They do not retrain models.")
            if df[DATE_COL].notna().any():
                dmin, dmax = df[DATE_COL].min().date(), df[DATE_COL].max().date()
                st.date_input("Date range", value=(dmin, dmax), min_value=dmin, max_value=dmax, key="flt_date")
            for col in group_cols:
                opts = sorted(df[col].dropna().astype(str).unique().tolist())
                st.multiselect(str(col), opts, key=f"flt_grp_{col}", placeholder="All")
            if "sentiment" in df:
                st.multiselect("Sentiment", [l for l in ALL_SENTIMENT_LABELS if l in set(df["sentiment"])],
                               key="flt_sent", placeholder="All")
                st.slider("Sentiment score", -1.0, 1.0, (-1.0, 1.0), 0.05, key="flt_score")
            if "topic" in df:
                st.multiselect("Topic", sorted(df["topic"].dropna().unique().tolist()), key="flt_topic",
                               placeholder="All")
            if LANG_COL in df:
                st.multiselect("Language", sorted(df[LANG_COL].dropna().unique().tolist()), key="flt_lang",
                               placeholder="All")
            mx = int(max(1, df["_tis_words"].max()))
            st.slider("Response length (words)", 0, mx, (0, mx), key="flt_len")
            st.text_input("Keyword search", key="flt_kw", placeholder="e.g. salary")
            st.button("Reset all filters", icon=":material/restart_alt:", on_click=_reset, width="stretch")
        n_all, n_f = len(df), len(apply(df))
        if n_f < n_all:
            st.caption(f":material/filter_alt: Showing **{n_f:,}** of {n_all:,} responses")


def apply(df: pd.DataFrame | None) -> pd.DataFrame | None:
    if df is None:
        return None
    ss = st.session_state
    m = pd.Series(True, index=df.index)
    d = ss.get("flt_date")
    if d and isinstance(d, (tuple, list)) and len(d) == 2 and DATE_COL in df:
        dates = df[DATE_COL].dt.date
        m &= dates.isna() | ((dates >= d[0]) & (dates <= d[1]))
    for col in ss.meta.get("group_cols", []):
        sel = ss.get(f"flt_grp_{col}")
        if sel and col in df:
            m &= df[col].astype(str).isin(sel)
    if ss.get("flt_sent") and "sentiment" in df:
        m &= df["sentiment"].isin(ss.flt_sent)
    sc = ss.get("flt_score")
    if sc and "score" in df and tuple(sc) != (-1.0, 1.0):
        m &= df["score"].between(sc[0], sc[1])
    if ss.get("flt_topic") and "topic" in df:
        m &= df["topic"].isin(ss.flt_topic)
    if ss.get("flt_lang") and LANG_COL in df:
        m &= df[LANG_COL].isin(ss.flt_lang)
    ln = ss.get("flt_len")
    if ln:
        m &= df["_tis_words"].between(ln[0], ln[1])
    kw = (ss.get("flt_kw") or "").strip()
    if kw:
        m &= find_responses(df[TEXT_COL], kw)
    return df[m]


def filtered() -> pd.DataFrame | None:
    return apply(state.combined())


def active() -> bool:
    df = state.combined()
    return df is not None and len(apply(df)) < len(df)
