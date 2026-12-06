import pandas as pd
import streamlit as st

from tis import aspects as ab
from tis import viz
from tis.config import ID_COL, SENTIMENT_LABELS, TEXT_COL
from tis.utils import estimate_tokens
from ui import components as ui
from ui import filters, state

ss = st.session_state
ui.page_header("Advanced: identify aspects mentioned in each response and score the sentiment toward each one.")
if not ui.require_data():
    st.stop()
state.ensure_preprocessed()
p = state.prefs()
base = state.analysis_corpus()
caps = state.sf_caps() if state.secrets_configured() else {"connected": False, "llm": []}

with st.expander(":material/menu_book: How it works"):
    st.markdown(
        "**Local engine:** each response is split into clauses at punctuation and contrast words "
        "(*but, however, pero, aunque…*). A clause that contains an aspect keyword is scored with the "
        "VADER + Spanish/domain lexicon engine. Transparent and free, but limited to the keywords you define.\n\n"
        "**Snowflake Cortex AI_SENTIMENT:** Snowflake's native aspect-level sentiment returns a category "
        "(positive / negative / neutral / mixed) per aspect name, without needing keywords. Up to 10 aspects per run; "
        "scores are mapped (+0.5 / −0.5 / 0) for charts.\n\n"
        "Example: *“My supervisor is excellent, but the workload is overwhelming and the salary could be better.”* → "
        "Leadership: Positive · Workload: Negative · Compensation: Negative.")

# ------------------------------------------------------------ aspect set
if "aspect_table" not in ss:
    texts_low = " ".join(base[TEXT_COL].head(3000).str.lower())
    rows = [{"Aspect": a, "Keywords": ", ".join(k)} for a, k in ab.DEFAULT_ASPECTS.items()
            if any(kw.lower() in texts_low for kw in k)]
    ss.aspect_table = pd.DataFrame(rows or [{"Aspect": "", "Keywords": ""}])

st.subheader("1. Define aspects", anchor=False)
c1, c2 = st.columns(2)
if c1.button("Suggest candidate keywords from data", icon=":material/lightbulb:"):
    ss.aspect_suggestions = ab.suggest_aspects_local(base[TEXT_COL].tolist(), 20)
if caps.get("connected") and caps.get("llm"):
    model = c2.selectbox("Cortex model for discovery", caps["llm"], key="ab_model")
    if c2.button("Discover aspects with Cortex AI", icon=":material/auto_awesome:",
                 disabled=not ss.consent_cortex,
                 help="Requires consent to send text to Snowflake Cortex (Sentiment page or Settings)."):
        with st.spinner("Asking Cortex to discover aspects from a sample of responses…"):
            try:
                found = ab.discover_aspects_cortex(state.sf_session(), base[TEXT_COL].sample(
                    min(80, len(base)), random_state=1).tolist(), model)
                new = pd.DataFrame([{"Aspect": a, "Keywords": a.lower()} for a in found])
                ss.aspect_table = pd.concat([ss.aspect_table, new]).drop_duplicates("Aspect").reset_index(drop=True)
                state.audit("aspects_discovered_cortex", model=model, n=len(found))
            except Exception as e:
                st.error(f"Discovery failed: {e}", icon=":material/error:")
if ss.get("aspect_suggestions"):
    st.caption("Frequent content words (add relevant ones as keywords): " + ", ".join(ss.aspect_suggestions))

edited = st.data_editor(ss.aspect_table, num_rows="dynamic", key="ab_editor", hide_index=True,
                        column_config={"Aspect": st.column_config.TextColumn(required=True),
                                       "Keywords": st.column_config.TextColumn(
                                           width="large", help="Comma-separated words or phrases (EN/ES).")})
aspects = {str(r["Aspect"]).strip(): [k.strip() for k in str(r["Keywords"] or "").split(",") if k.strip()]
           for _, r in edited.iterrows() if str(r["Aspect"]).strip() and str(r["Aspect"]) != "nan"}

st.subheader("2. Run", anchor=False)
engines = ["Local lexicon"] + (["Snowflake Cortex AI_SENTIMENT"] if caps.get("ai_sentiment") else [])
engine = st.segmented_control("Engine", engines, default="Local lexicon", key="ab_engine")
scope_n = st.number_input("Responses to analyse (sample)", 10, len(base), min(len(base), 1000), 100, key="ab_n")
target = base.sample(int(scope_n), random_state=42) if scope_n < len(base) else base
ok = bool(aspects)
if engine != "Local lexicon":
    if len(aspects) > 10:
        st.warning("AI_SENTIMENT accepts up to 10 aspects. Remove or merge aspects.", icon=":material/warning:")
        ok = False
    ss.consent_cortex = st.checkbox("I authorise sending these responses to Snowflake Cortex", ss.consent_cortex,
                                    key="ab_consent")
    ok = ok and ss.consent_cortex and ui.confirm_expensive(
        len(target), int(target[TEXT_COL].map(estimate_tokens).sum()), "absa")
if st.button("Run aspect-based sentiment", type="primary", icon=":material/play_arrow:", disabled=not ok):
    texts = ss.sent_text.loc[target[ID_COL]].tolist()
    try:
        with st.spinner("Analysing aspects…"):
            if engine == "Local lexicon":
                res = ab.local_absa(target[ID_COL], texts, aspects, ss.thresholds)
            else:
                bar = st.progress(0.0)
                res = ab.cortex_absa(state.sf_session(), list(target[ID_COL]), texts, list(aspects),
                                     progress=bar.progress)
        ss.absa = res
        ss.absa_meta = {"engine": engine, "aspects": aspects, "n_responses": len(target)}
        ss.aspect_table = edited
        ss.aspect_map = {}
        state.audit("absa_run", engine=engine, n=len(target), aspects=len(aspects))
    except Exception as e:
        st.error(f"Aspect analysis failed: {e}", icon=":material/error:")

if ss.absa is None or ss.absa.empty:
    if ss.absa is not None:
        st.info("No aspects were found in the analysed responses. Add keywords and re-run.", icon=":material/info:")
    st.stop()

# ------------------------------------------------------------ consolidate
st.subheader("3. Review and consolidate", anchor=False)
found = sorted(ss.absa["aspect"].unique())
map_df = pd.DataFrame({"Aspect": found, "Merge into": [ss.aspect_map.get(a, a) for a in found]})
map_df = st.data_editor(map_df, hide_index=True, disabled=["Aspect"], key="ab_map",
                        column_config={"Merge into": st.column_config.TextColumn(
                            help="Type another aspect name to merge, or (drop) to remove.")})
ss.aspect_map = dict(zip(map_df["Aspect"], map_df["Merge into"]))
absa = ab.apply_consolidation(ss.absa, ss.aspect_map)

flt = filters.filtered()
absa = absa[absa["id"].isin(flt[ID_COL])] if flt is not None else absa
if absa.empty:
    st.warning("No aspect results match the current filters.", icon=":material/filter_alt_off:")
    st.stop()

st.caption(f"Engine: **{ss.absa_meta['engine']}** · {absa['id'].nunique():,} responses with ≥1 aspect · "
           f"{len(absa):,} aspect mentions · avg {len(absa) / max(absa['id'].nunique(), 1):.2f} aspects per response")
mat = ab.aspect_matrix(absa)
c1, c2 = st.columns(2)
with c1:
    freq = mat.reset_index()[["aspect", "Mentions"]]
    ui.chart(viz.bar(freq, "aspect", "Mentions", p, "Aspect frequency"), "ab_freq")
with c2:
    avg = mat.reset_index()[["aspect", "Avg score"]]
    fig = viz.bar(avg, "aspect", "Avg score", p, "Average sentiment by aspect", "Mean clause/aspect score")
    ui.chart(fig, "ab_avg")

pct = mat[[c for c in SENTIMENT_LABELS + ["Mixed"] if c in mat]].div(mat["Mentions"], axis=0) * 100
ui.chart(viz.heatmap(pct, p, "Aspect-based sentiment matrix", "% of mentions per aspect", fmt=".0f",
                     colorscale="Blues", xlab="Sentiment", ylab="Aspect"), "ab_heat")
st.dataframe(mat.round(2), width="stretch")

groups = [g for g in ss.meta.get("group_cols", []) if g in flt]
if groups:
    g = st.selectbox("Aspect sentiment by group", groups, key="ab_group")
    m = absa.merge(flt[[ID_COL, g]].rename(columns={ID_COL: "id"}), on="id")
    piv = m.pivot_table(index="aspect", columns=g, values="score", aggfunc="mean")
    cnt = m.pivot_table(index="aspect", columns=g, values="score", aggfunc="count")
    ui.chart(viz.heatmap(piv.where(cnt >= ss.min_group), p, f"Average aspect sentiment by {g}",
                         f"Blank = fewer than {ss.min_group} mentions", zmid=0), "ab_group_heat")

st.subheader("Supporting source text", anchor=False)
pick = st.selectbox("Aspect", sorted(absa["aspect"].unique()), key="ab_pick")
sent_pick = st.multiselect("Sentiment", sorted(absa["sentiment"].unique()), key="ab_pick_s")
ev = absa[(absa["aspect"] == pick) & (absa["sentiment"].isin(sent_pick) if sent_pick else True)]
ev = ev.merge(flt[[ID_COL, TEXT_COL]].rename(columns={ID_COL: "id"}), on="id").rename(columns={"id": ID_COL})
ui.verbatims(ev, ["evidence", "sentiment", "score"], key="ab_ev")
ui.disclaimer()
