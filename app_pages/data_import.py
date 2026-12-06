import pandas as pd
import streamlit as st

from tis import ingestion, sample_data
from tis.config import DATE_COL, ID_COL, LANG_COL, TEXT_COL
from tis.utils import detect_languages
from tis.validation import quality_report
from ui import components as ui
from ui import state

ss = st.session_state
ui.page_header("Load text, map columns, filter observations and review data quality.")

source = st.segmented_control(
    "Data source", ["Sample dataset", "File upload", "Paste text", "Snowflake table"],
    default="Sample dataset", key="imp_source")

raw: pd.DataFrame | None = None
src_name = ""

if source == "Sample dataset":
    name = st.selectbox("Synthetic dataset", sample_data.list_datasets(), key="imp_sample",
                        help="Synthetic data generated in-app. Contains no real people or real feedback.")
    raw = sample_data.generate(name)
    src_name = f"Sample: {name}"
    st.caption(f"{len(raw):,} rows with dates, categories, blanks and duplicates for demonstration.")

elif source == "File upload":
    f = st.file_uploader("Upload .xlsx, .csv or .txt", type=["xlsx", "csv", "txt"], key="imp_file",
                         help="Files are processed in memory for this session only and are not stored.")
    if f is not None:
        data = f.getvalue()
        try:
            if f.name.lower().endswith(".xlsx"):
                sheets = ingestion.excel_sheets(data)
                sheet = st.selectbox("Worksheet", sheets, key="imp_sheet")
                raw = ingestion.read_excel(data, sheet)
            elif f.name.lower().endswith(".csv"):
                raw = ingestion.read_csv(data)
            else:
                mode = st.segmented_control("Each observation is a", ["line", "paragraph", "whole"],
                                            default="line", key="imp_txt_mode",
                                            format_func={"line": "Line", "paragraph": "Paragraph",
                                                         "whole": "Entire text"}.get)
                raw = ingestion.text_to_frame(ingestion.decode_text(data), mode or "line")
            src_name = f"File: {f.name}"
        except Exception as e:
            st.error(f"Could not read the file: {e}", icon=":material/error:")

elif source == "Paste text":
    mode = st.segmented_control("Each observation is a", ["line", "paragraph", "whole"], default="line",
                                key="imp_paste_mode",
                                format_func={"line": "Line", "paragraph": "Paragraph", "whole": "Entire text"}.get)
    txt = st.text_area("Paste responses", height=200, key="imp_paste",
                       placeholder="One response per line…")
    if txt.strip():
        raw = ingestion.text_to_frame(txt, mode or "line")
        src_name = "Pasted text"

else:  # Snowflake
    if not state.secrets_configured():
        ui.empty_state(":material/cloud_off: Snowflake not configured",
                       "Add a `[connections.snowflake]` section to the app's secrets to read authorised "
                       "tables. See Settings & methodology → Snowflake.", "app_pages/settings.py", "Open settings")
    else:
        sess = state.sf_session()
        if sess is None:
            st.error(f"Could not connect to Snowflake: {ss.sf_error}", icon=":material/error:")
        else:
            from tis.snowflake_backend import list_objects, read_table
            st.caption("Only objects your Snowflake role is authorised to read are listed.")
            try:
                c1, c2, c3 = st.columns(3)
                db = c1.selectbox("Database", list_objects(sess, "databases"), key="imp_db", index=None)
                sch = c2.selectbox("Schema", list_objects(sess, "schemas", db) if db else [], key="imp_sch",
                                   index=None)
                tbl = c3.selectbox("Table / view", list_objects(sess, "tables", db, sch) if sch else [],
                                   key="imp_tbl", index=None)
                lim = st.number_input("Maximum rows", 100, 100_000, 10_000, 1000, key="imp_lim")
                if tbl and st.button("Load table", icon=":material/table:"):
                    with st.spinner("Reading from Snowflake…"):
                        ss.imp_sf_df = read_table(sess, db, sch, tbl, int(lim))
                        ss.imp_sf_name = f"Snowflake: {db}.{sch}.{tbl}"
                        state.audit("snowflake_table_read", object=f"{db}.{sch}.{tbl}", rows=len(ss.imp_sf_df))
                if ss.get("imp_sf_df") is not None:
                    raw, src_name = ss.imp_sf_df, ss.imp_sf_name
            except Exception as e:
                st.error(f"Snowflake error: {e}", icon=":material/error:")

if raw is None or raw.empty:
    if state.has_data():
        st.success(f"Current dataset: **{ss.meta.get('source')}** ({len(ss.corpus):,} observations).",
                   icon=":material/check_circle:")
    st.stop()

with st.expander(f":material/table_view: Preview ({len(raw):,} rows × {raw.shape[1]} columns)", expanded=False):
    st.dataframe(raw.head(200), hide_index=True)

# ------------------------------------------------------------ column mapping
st.subheader("Column mapping", anchor=False)
cols = list(raw.columns)
guess = ingestion.guess_text_column(raw)
c1, c2 = st.columns(2)
text_cols = c1.multiselect("Open-ended text column(s)", cols, default=[guess] if guess else [],
                           key="imp_text_cols", help="The responses to analyse.")
combine = "combine"
if len(text_cols) > 1:
    combine = c1.segmented_control("Multiple text columns", ["combine", "separate"], default="combine",
                                   key="imp_combine",
                                   format_func={"combine": "Combine into one text",
                                                "separate": "Analyze separately"}.get) or "combine"
id_default = next((c for c in cols if "id" in str(c).lower()), None)
id_col = c2.selectbox("Unique identifier (optional)", cols, index=cols.index(id_default) if id_default else None,
                      key="imp_id", help="If empty, a row identifier is generated.")
date_guess = ingestion.guess_date_column(raw)
date_col = c2.selectbox("Date column (optional)", cols, index=cols.index(date_guess) if date_guess else None,
                        key="imp_date")
cat_opts = [c for c in ingestion.categorical_candidates(raw) if c not in text_cols and c != id_col and c != date_col]
group_cols = st.multiselect("Demographic / categorical variables", cat_opts, default=cat_opts[:4],
                            key="imp_groups", help="Used for breakdowns and filters. Only low-cardinality "
                                                    "columns (≤ 50 values) are offered.")

with st.expander(":material/filter_list: Filter observations before analysis"):
    fcol = st.selectbox("Filter column", [None] + group_cols, key="imp_fcol")
    fvals = []
    if fcol:
        fvals = st.multiselect("Keep values", sorted(raw[fcol].dropna().astype(str).unique()), key="imp_fvals")
    sample_n = st.number_input("Random sample size (0 = all rows)", 0, len(raw), 0, 100, key="imp_sample_n",
                               help="Analyse a sample first to keep AI costs and waiting time low.")
    detect = st.checkbox("Detect languages", True, key="imp_detect",
                         help="Takes about 2-4 seconds per 1,000 unique responses. Turn off for very large "
                              "single-language files.")

if not text_cols:
    st.info("Select at least one text column.", icon=":material/info:")
    st.stop()

if st.button("Use this dataset", type="primary", icon=":material/check:"):
    try:
        df = raw.copy()
        if fcol and fvals:
            df = df[df[fcol].astype(str).isin(fvals)]
        if sample_n:
            df = df.sample(int(sample_n), random_state=42)
        with st.spinner("Building corpus and detecting languages…"):
            corpus = ingestion.build_corpus(df, text_cols, id_col, date_col, combine)
            corpus[LANG_COL] = detect_languages(corpus[TEXT_COL]) if detect else "not detected"
        state.set_corpus(df, corpus, {"source": src_name, "text_cols": text_cols, "id_col": id_col,
                                      "date_col": date_col, "group_cols": group_cols, "combine": combine,
                                      "row_filter": {fcol: fvals} if fcol and fvals else {},
                                      "sample_n": int(sample_n)})
        st.toast("Dataset loaded", icon=":material/check_circle:")
    except Exception as e:
        st.error(str(e), icon=":material/error:")

# ------------------------------------------------------------ quality report
if state.has_data():
    corpus = ss.corpus
    if ss.quality is None:
        ss.quality = quality_report(corpus)
    q = ss.quality
    st.subheader("Data quality assessment", anchor=False)
    st.caption(f"Source: {ss.meta.get('source')}")
    ui.kpis([("Total observations", f"{q['total']:,}", None),
             ("Valid responses", f"{q['valid']:,}", "Non-empty and not a placeholder such as 'n/a'."),
             ("Missing", f"{q['missing']:,}", None),
             ("Duplicates", f"{q['duplicates']:,}", "Exact duplicates (case-insensitive) among valid responses."),
             ("Avg. words", f"{q['avg_words']:.1f}", None),
             ("Avg. characters", f"{q['avg_chars']:.0f}", None)])
    c1, c2 = st.columns(2)
    with c1.container(border=True):
        st.markdown("**Detected languages**")
        st.caption("langdetect with a heuristic fallback for short texts; 'unknown' = too short to tell.")
        st.dataframe(pd.DataFrame(list(q["languages"].items()), columns=["Language", "Responses"]),
                     hide_index=True)
    with c2.container(border=True):
        st.markdown("**Potential personally identifiable information**")
        if q["pii"].empty:
            st.success("No emails, phone numbers, IDs, card numbers or URLs detected.", icon=":material/verified_user:")
        else:
            st.dataframe(q["pii"], hide_index=True)
            st.warning("Consider enabling PII masking in Text preprocessing. Personal names are not "
                       "detected automatically.", icon=":material/shield:")
    st.page_link("app_pages/preprocessing.py", label="Next: Text preprocessing", icon=":material/arrow_forward:")
