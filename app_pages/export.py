import json

import pandas as pd
import streamlit as st

from tis import export as ex
from tis import sentiment as se
from tis import viz
from tis.config import DATE_COL, ID_COL, LANG_COL, SOURCE_COL, TEXT_COL
from tis.exploration import default_stopwords, ngram_frequencies, token_lists
from tis.privacy import mask_pii
from ui import components as ui
from ui import filters, state
from ui import topic_state as ts

ss = st.session_state
ui.page_header("Download results with timestamps, algorithm names, model versions and parameters.")
if not ui.require_data():
    st.stop()


def _versions() -> dict:
    import importlib.metadata as md
    out = {}
    for pkg in ["streamlit", "pandas", "scikit-learn", "vaderSentiment", "textblob", "plotly", "langdetect"]:
        try:
            out[pkg] = md.version(pkg)
        except Exception:
            out[pkg] = "n/a"
    return out


c1, c2, c3 = st.columns(3)
only_filtered = c1.toggle("Only globally filtered responses", filters.active(), key="exp_filtered")
mask = c2.toggle("Mask PII in exported text", ss.mask_display_pii, key="exp_mask")
drop_text = c3.toggle("Exclude raw text (aggregates & IDs only)", False, key="exp_drop_text",
                      help="Use when exports leave the approved environment.")

df = filters.filtered() if only_filtered else state.combined()
out = df.copy()
if drop_text:
    out = out.drop(columns=[c for c in [TEXT_COL] + ss.meta.get("text_cols", []) if c in out], errors="ignore")
elif mask:
    for c in [TEXT_COL] + ss.meta.get("text_cols", []):
        if c in out:
            out[c] = out[c].map(mask_pii)
internal = [c for c in out.columns if str(c).startswith("_tis_") and c not in (ID_COL, TEXT_COL)]
out = out.drop(columns=internal + ["topic_id"], errors="ignore").rename(
    columns={ID_COL: "tis_id", TEXT_COL: "analysed_text"})

orig_cols = [c for c in out.columns if c in ss.raw_df.columns or c in ("tis_id", "analysed_text")]
sent_cols = [c for c in ["score", "sentiment", "raw_score", "score_type", "method", "explanation", "is_mixed"] if c in out]
topic_cols = [c for c in ["topic", "topic_strength"] if c in out]

tables: dict[str, pd.DataFrame] = {"Original Data": out[orig_cols]}
if sent_cols:
    tables["Sentiment Results"] = out[["tis_id"] + sent_cols]
if ss.topic_assign is not None:
    ta = ss.topic_assign.copy()
    ta["topic_model_name"] = ta["topic_model"].map(lambda t: ss.topic_names.get(t, "Other / Unassigned"))
    ta["topic_adjusted_name"] = ta["topic_adjusted"].map(lambda t: ss.topic_names.get(t, "Other / Unassigned"))
    ta["topics_multi"] = ta["topics_multi"].map(lambda l: "; ".join(ss.topic_names.get(t, str(t)) for t in l))
    tables["Topic Assignments"] = ta.rename(columns={ID_COL: "tis_id"})[ta.rename(columns={ID_COL: "tis_id"})["tis_id"]
                                                                       .isin(out["tis_id"])]
    tables["Topic Profiles"] = ts.profiles(df)
toks = token_lists(df[TEXT_COL].fillna(""), default_stopwords(), 3)
kw = pd.concat([ngram_frequencies(toks, n, 100, 2).assign(ngram=n) for n in (1, 2, 3)])
tables["Keyword Analysis"] = kw
if ss.eval_df is not None:
    tables["Model Evaluation"] = ss.eval_df
if ss.summary:
    tables["Executive Summary"] = pd.DataFrame({"summary_markdown": [ss.summary],
                                                "engine": [ss.summary_meta.get("engine")],
                                                "generated_at": [ss.summary_meta.get("generated_at")]})
if "sentiment" in df and df["sentiment"].notna().any():
    rows = [{"group": "Overall", "value": "All", **se.summary_stats(df[df["sentiment"].notna()],
                                                                   mixed_policy=ss.mixed_policy)}]
    for g in ss.meta.get("group_cols", []):
        for v, sub in df[df["sentiment"].notna()].groupby(g):
            if len(sub) >= ss.min_group:
                rows.append({"group": g, "value": v, **se.summary_stats(sub, mixed_policy=ss.mixed_policy)})
    tables["Sentiment Summary"] = pd.DataFrame(rows)
if ss.absa is not None and not ss.absa.empty:
    tables["Aspect Sentiment"] = ss.absa.drop(columns=["evidence"] if drop_text else [])

meta = {k: v for k, v in ss.meta.items() if k != "keep_ids"}
params = ex.provenance({
    "data": meta, "rows_exported": len(out), "filtered_export": only_filtered,
    "preprocessing": {"sentiment": ss.sent_cfg.to_dict(), "topics": ss.topic_cfg.to_dict()},
    "sentiment": ss.sentiment_meta, "thresholds": ss.thresholds, "mixed_policy": ss.mixed_policy,
    "topics": {**ss.topic_meta, "names": ss.topic_names, "hidden": ss.topic_hidden,
               "merges": ss.get("topic_merges", []), "manual_overrides": len(ss.get("topic_overrides", {})),
               "min_strength": ss.get("topic_min_strength")},
    "topic_optimization": ss.eval_meta, "aspects": ss.absa_meta,
    "summary": {k: v for k, v in ss.summary_meta.items() if k != "facts"},
    "privacy": {"min_group": ss.min_group, "pii_masked": mask, "raw_text_excluded": drop_text},
    "chart_preferences": state.prefs().to_dict(), "library_versions": _versions()})
tables["Analysis Parameters"] = ex.params_frame(params)

st.subheader("Datasets", anchor=False)
ui.kpis([("Rows", f"{len(out):,}", None), ("Tables", str(len(tables)), None),
         ("Sentiment", "yes" if sent_cols else "no", None), ("Topics", "yes" if topic_cols else "no", None)])
c1, c2 = st.columns(2)
with c1.container(border=True):
    st.markdown("**Excel workbook** — one worksheet per table")
    if st.button("Prepare Excel", icon=":material/table:"):
        ss.exp_xlsx = ex.to_excel(tables)
        state.audit("export", fmt="xlsx", rows=len(out))
    if ss.get("exp_xlsx"):
        st.download_button("Download Excel", ss.exp_xlsx, "text_insights_results.xlsx",
                           "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                           type="primary", icon=":material/download:")
with c2.container(border=True):
    st.markdown("**CSV** — single table")
    pick = st.selectbox("Table", list(tables), key="exp_csv_pick")
    st.download_button("Download CSV", ex.to_csv(tables[pick]), f"{pick.lower().replace(' ', '_')}.csv", "text/csv",
                       icon=":material/download:")
c1, c2, c3 = st.columns(3)
with c1.container(border=True):
    st.markdown("**JSON** — configuration, parameters & summaries")
    st.download_button("Download JSON", ex.to_json({"parameters": params, "summary": ss.summary,
                                                    "summary_facts": ss.summary_meta.get("facts")}),
                       "analysis_configuration.json", "application/json", icon=":material/download:")
with c2.container(border=True):
    st.markdown("**Interactive HTML report**")
    if st.button("Build HTML report", icon=":material/html:"):
        p = state.prefs()
        figs = []
        if "sentiment" in df and df["sentiment"].notna().any():
            figs.append(viz.sentiment_distribution(df["sentiment"].dropna(), p))
        if "topic" in df:
            cnt = df["topic"].value_counts().rename_axis("Topic").reset_index(name="Responses")
            figs.append(viz.bar(cnt, "Topic", "Responses", p, "Topic frequency"))
        ss.exp_html = ex.html_report("Text Insights Studio report", ss.summary or "", figs, params)
        state.audit("export", fmt="html")
    if ss.get("exp_html"):
        st.download_button("Download HTML", ss.exp_html, "text_insights_report.html", "text/html",
                           icon=":material/download:")
with c3.container(border=True):
    st.markdown("**PDF report** — summary + summary tables")
    if st.button("Build PDF", icon=":material/picture_as_pdf:"):
        try:
            ss.exp_pdf = ex.pdf_report("Text Insights Studio report", ss.summary or "No summary generated.",
                                       {k: tables[k] for k in ["Topic Profiles", "Sentiment Summary"] if k in tables},
                                       params)
            state.audit("export", fmt="pdf")
        except Exception as e:
            st.error(f"PDF generation failed: {e}", icon=":material/error:")
    if ss.get("exp_pdf"):
        st.download_button("Download PDF", ss.exp_pdf, "text_insights_report.pdf", "application/pdf",
                           icon=":material/download:")
st.caption(":material/image: Individual charts: use the camera icon on any chart for PNG or SVG (choose the format in "
           "Settings → Charts) and the *Interactive HTML* button below each chart.")

with st.expander(":material/preview: Preview tables"):
    pv = st.selectbox("Table", list(tables), key="exp_prev")
    st.dataframe(tables[pv].head(200), hide_index=True)

# ------------------------------------------------------------ persist
st.subheader("Save results to Snowflake", anchor=False)
if not state.secrets_configured():
    st.caption("Available when a Snowflake connection is configured. Nothing is persisted otherwise — all data "
               "lives only in this browser session.")
else:
    with st.form("persist"):
        c1, c2, c3 = st.columns(3)
        db = c1.text_input("Database")
        sch = c2.text_input("Schema")
        tbl = c3.text_input("Table name", "TIS_RESULTS")
        consent = st.checkbox("I am authorised to persist this data in Snowflake and accept that it will be stored "
                              "beyond this session (subject to our retention policy).")
        go = st.form_submit_button("Save combined results", icon=":material/cloud_upload:")
    if go:
        if not consent:
            st.error("Explicit authorisation is required.", icon=":material/error:")
        else:
            try:
                from tis.snowflake_backend import persist_dataframe
                n = persist_dataframe(state.sf_session(), out, db, sch, tbl)
                state.audit("persisted_to_snowflake", table=f"{db}.{sch}.{tbl}", rows=n)
                st.success(f"Saved {n:,} rows to {db}.{sch}.{tbl}.", icon=":material/check_circle:")
            except Exception as e:
                st.error(f"Could not save: {e}", icon=":material/error:")
