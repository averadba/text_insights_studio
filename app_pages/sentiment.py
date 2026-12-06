import numpy as np
import pandas as pd
import streamlit as st

from tis import sentiment as se
from tis import viz
from tis.config import DATE_COL, ID_COL, LANG_COL, SENTIMENT_LABELS
from tis.privacy import suppress_small_groups
from tis.utils import estimate_tokens
from ui import components as ui
from ui import filters, state

ss = st.session_state
ui.page_header("Response-level sentiment with transparent local engines or Snowflake Cortex.")
if not ui.require_data():
    st.stop()
state.ensure_preprocessed()
p = state.prefs()

# ------------------------------------------------------------------ engine
caps = state.sf_caps() if state.secrets_configured() else {"connected": False, "llm": []}
available = ["vader_multi", "vader", "textblob"]
if caps.get("connected"):
    if caps.get("ai_sentiment"):
        available.insert(0, "cortex_ai_sentiment")
    if caps.get("llm"):
        available.insert(1 if caps.get("ai_sentiment") else 0, "cortex_llm")

with st.container(border=True):
    st.markdown("#### :material/settings: Run sentiment analysis")
    c1, c2 = st.columns([2, 1])
    method = c1.selectbox("Engine", available, format_func=lambda k: se.METHODS[k].name, key="se_method",
                          help="Snowflake Cortex engines appear when a Snowflake connection is configured.")
    model = None
    if method == "cortex_llm":
        model = c2.selectbox("Cortex model", caps["llm"], key="se_model")
    elif method in ("vader", "vader_multi"):
        c2.slider("Mixed threshold", 0.05, 0.5, 0.2, 0.05, key="se_mixed_t",
                  help="A response is Mixed when both VADER positive and negative proportions reach this value. "
                       "Heuristic, documented in Methodology.")
    if not caps.get("connected"):
        st.caption(":material/info: Cortex engines are hidden because Snowflake is not configured. "
                   "Local engines are fully functional.")
    ui.method_card(se.METHODS[method])
    for name, note in se.UNSUPPORTED_NOTES.items():
        st.caption(f":material/block: **{name}** — {note}")

    base = state.analysis_corpus()
    scope = st.segmented_control("Responses to analyse", ["All", "Sample", "Current filter"], default="All",
                                 key="se_scope",
                                 help="'Current filter' re-runs the engine only on globally filtered responses.")
    if scope == "Sample":
        n = st.number_input("Sample size", 10, max(10, len(base)), min(200, len(base)), 50, key="se_sample")
        target = base.sample(min(int(n), len(base)), random_state=42)
    elif scope == "Current filter":
        target = base[base[ID_COL].isin(filters.filtered()[ID_COL])]
    else:
        target = base
    st.caption(f"{len(target):,} responses will be scored.")
    is_cortex = se.METHODS[method].requires_snowflake
    ok = True
    if is_cortex:
        ss.consent_cortex = st.checkbox("I authorise sending these responses to Snowflake Cortex in our "
                                        "Snowflake account for processing", value=ss.consent_cortex, key="se_consent")
        texts_tok = int(ss.sent_text.loc[target[ID_COL]].map(estimate_tokens).sum())
        ok = ss.consent_cortex and ui.confirm_expensive(len(target), texts_tok + (120 * len(target) if method == "cortex_llm" else 0),
                                                        "sentiment")
    run = st.button("Run sentiment analysis", type="primary", icon=":material/play_arrow:", disabled=not ok)

if run:
    texts = ss.sent_text.loc[target[ID_COL]].tolist()
    bar = st.progress(0.0, "Scoring responses…")
    try:
        res = se.analyze(method, target[ID_COL], texts, target[LANG_COL], ss.thresholds,
                         session=state.sf_session() if is_cortex else None, model=model,
                         mixed_threshold=ss.get("se_mixed_t", 0.2), allow_mixed=ss.allow_mixed,
                         progress=lambda f: bar.progress(f, "Scoring responses…"))
        ss.sentiment = res
        ss.sentiment_meta = {"method": se.METHODS[method].name, "method_key": method, "model": model,
                             "n": len(res), "scope": scope, "mixed_threshold": ss.get("se_mixed_t"),
                             "preprocessing": ss.sent_cfg.to_dict(), "run_at": pd.Timestamp.now('UTC').isoformat()}
        ss.summary = None
        state.audit("sentiment_run", method=method, model=model, n=len(res))
        bar.empty()
        st.toast(f"Scored {len(res):,} responses", icon=":material/check_circle:")
    except Exception as e:
        bar.empty()
        st.error(f"Sentiment analysis failed: {e}", icon=":material/error:")

if ss.sentiment is None:
    ui.empty_state(":material/sentiment_satisfied: No sentiment results yet",
                   "Choose an engine above and click **Run sentiment analysis**. The local VADER engines run "
                   "in seconds for thousands of responses.")
    st.stop()

# ------------------------------------------------------------ thresholds
meta = ss.sentiment_meta
with st.expander(":material/tune: Classification thresholds & mixed handling", expanded=False):
    if ss.sentiment["score_type"].iloc[0] == "mapped":
        st.info("AI_SENTIMENT returns categories directly, so thresholds do not apply.", icon=":material/info:")
    t = ss.thresholds
    c1, c2 = st.columns(2)
    vn, n_ = c1.slider("Negative range: Very Negative ≤ a, Negative ≤ b", -1.0, 0.0,
                       (t["very_negative"], t["negative"]), 0.01, key="se_thr_neg")
    po, vp = c2.slider("Positive range: Positive ≥ a, Very Positive ≥ b", 0.0, 1.0,
                       (t["positive"], t["very_positive"]), 0.01, key="se_thr_pos")
    allow_mixed = st.toggle("Classify Mixed separately (when the engine supports it)", ss.allow_mixed,
                            key="se_allow_mixed")
    policy = st.segmented_control("Mixed responses in percentages and NSS", ["exclude", "neutral"],
                                  default=ss.mixed_policy, key="se_policy",
                                  format_func={"exclude": "Exclude from denominator",
                                               "neutral": "Count in denominator only"}.get)
    new_t = {"very_negative": vn, "negative": n_, "positive": po, "very_positive": vp}
    if new_t != ss.thresholds or allow_mixed != ss.allow_mixed:
        ss.thresholds, ss.allow_mixed = new_t, allow_mixed
        ss.sentiment = se.relabel(ss.sentiment, new_t, allow_mixed)
    ss.mixed_policy = policy or "exclude"

df = filters.filtered()
df = df[df["sentiment"].notna()] if df is not None and "sentiment" in df else None
if df is None or df.empty:
    st.warning("No scored responses match the current filters.", icon=":material/filter_alt_off:")
    st.stop()

stats = se.summary_stats(df, mixed_policy=ss.mixed_policy)
st.caption(f"Engine: **{meta['method']}**{' · ' + meta['model'] if meta.get('model') else ''} · "
           f"score type: **{df['score_type'].iloc[0]}** · {len(df):,} responses"
           + (" (filtered)" if filters.active() else ""))
d = p.decimals
ui.kpis([("Overall sentiment score", f"{stats['avg_score']:+.{d}f}", "Mean normalised score (-1 to +1)."),
         ("Positive", f"{stats['pct_positive']:.1f}%", "Positive + Very Positive"),
         ("Neutral", f"{stats['pct_neutral']:.1f}%", None),
         ("Negative", f"{stats['pct_negative']:.1f}%", "Negative + Very Negative"),
         ("Net Sentiment Score", f"{stats['nss']:+.1f}",
          f"%Positive − %Negative on a −100..+100 scale. Mixed ({stats['pct_mixed']:.1f}%) "
          f"handled by policy '{ss.mixed_policy}'.")])

view = st.segmented_control("Dashboard view", ["Distribution", "By group", "Over time", "Heatmap", "Responses"],
                            default="Distribution", key="se_view")
group_cols = [c for c in ss.meta.get("group_cols", []) if c in df]
k = ss.min_group

if view == "Distribution":
    c1, c2 = st.columns(2)
    with c1:
        ev = ui.chart(viz.sentiment_distribution(df["sentiment"], p, subtitle="Click a bar to drill down"),
                      "se_dist", selectable=True)
    with c2:
        ui.chart(viz.histogram(df["score"].dropna(), p, "Sentiment score histogram", df["score_type"].iloc[0] +
                               " scores", "Score (-1 to +1)", 40), "se_hist")
    pts = ui.selected_points(ev)
    labs = [x for x in SENTIMENT_LABELS + ["Mixed"] if x in set(df["sentiment"])]
    pick = st.selectbox("Drill down into category", labs,
                        index=labs.index(pts[0]["x"]) if pts and pts[0].get("x") in labs else None,
                        key="se_drill", placeholder="Choose a sentiment category…")
    if pick:
        ui.verbatims(df[df["sentiment"] == pick].sort_values("score"), ["score", "explanation"] + group_cols,
                     key="se_drill_v")
elif view == "By group":
    if not group_cols:
        st.info("No categorical variables selected during import.", icon=":material/info:")
    else:
        g = st.selectbox("Group by", group_cols, key="se_group")
        sizes = df[g].value_counts()
        ok_groups = sizes[sizes >= k].index
        sub = df[df[g].isin(ok_groups)]
        if len(ok_groups) < len(sizes):
            st.caption(f":material/shield: {len(sizes) - len(ok_groups)} group(s) with fewer than {k} responses "
                       "suppressed.")
        if sub.empty:
            st.warning("All groups are below the minimum reporting size.", icon=":material/shield:")
        else:
            ui.chart(viz.stacked_sentiment(sub, g, p, f"Sentiment by {g}", "% of responses in each group"),
                     "se_group_stack")
            agg = sub.groupby(g).apply(lambda x: pd.Series(se.summary_stats(x, mixed_policy=ss.mixed_policy))) \
                .reset_index()[[g, "n", "avg_score", "pct_positive", "pct_negative", "nss"]]
            ui.chart(viz.bar(agg.rename(columns={"nss": "Net Sentiment Score"}), g, "Net Sentiment Score", p,
                             f"Net Sentiment Score by {g}"), "se_group_nss")
            st.dataframe(agg.round(d), hide_index=True)
elif view == "Over time":
    if df[DATE_COL].isna().all():
        st.info("No date column was mapped during import.", icon=":material/info:")
    else:
        freq = st.segmented_control("Period", ["W", "M", "Q"], default="M", key="se_period",
                                    format_func={"W": "Week", "M": "Month", "Q": "Quarter"}.get) or "M"
        split = st.selectbox("Split by (optional)", [None] + group_cols, key="se_trend_split")
        tmp = df.dropna(subset=[DATE_COL]).copy()
        tmp["period"] = tmp[DATE_COL].dt.to_period(freq).dt.start_time
        keys = ["period"] + ([split] if split else [])
        tr = tmp.groupby(keys).apply(lambda x: pd.Series({
            "n": len(x), "avg_score": x["score"].mean(),
            "nss": se.summary_stats(x, mixed_policy=ss.mixed_policy)["nss"]})).reset_index()
        tr = suppress_small_groups(tr, "n", k)
        metric = st.segmented_control("Metric", ["avg_score", "nss"], default="avg_score", key="se_trend_metric",
                                      format_func={"avg_score": "Average score", "nss": "Net Sentiment Score"}.get)
        ui.chart(viz.line_trend(tr, "period", metric or "avg_score", p, split, "Sentiment over time",
                                f"Periods with fewer than {k} responses are suppressed"), "se_trend")
elif view == "Heatmap":
    if len(group_cols) < 1:
        st.info("Select categorical variables during import to build heatmaps.", icon=":material/info:")
    else:
        rows = st.selectbox("Rows", group_cols, key="se_hm_r")
        cols_opt = ["Sentiment category"] + [c for c in group_cols if c != rows]
        cols = st.selectbox("Columns", cols_opt, key="se_hm_c")
        if cols == "Sentiment category":
            ct = pd.crosstab(df[rows], df["sentiment"], normalize="index") * 100
            ct = ct[[c for c in SENTIMENT_LABELS + ["Mixed"] if c in ct]]
            sizes = df[rows].value_counts()
            ct = ct.loc[[i for i in ct.index if sizes[i] >= k]]
            ui.chart(viz.heatmap(ct, p, f"Sentiment mix by {rows}", "% of responses", fmt=".0f",
                                 colorscale="Blues"), "se_hm")
        else:
            piv = df.pivot_table(index=rows, columns=cols, values="score", aggfunc="mean")
            cnt = df.pivot_table(index=rows, columns=cols, values="score", aggfunc="count")
            piv = piv.where(cnt >= k)
            ui.chart(viz.heatmap(piv, p, f"Average sentiment: {rows} × {cols}",
                                 f"Cells with fewer than {k} responses are blank", zmid=0), "se_hm")
else:
    n_show = st.slider("Responses to show", 5, 50, 10, key="se_top_n")
    c1, c2 = st.columns(2)
    with c1:
        ui.verbatims(df.nlargest(n_show, "score"), ["score", "sentiment", "explanation"], key="se_top_pos",
                     title="Most positive responses", population=len(df))
    with c2:
        ui.verbatims(df.nsmallest(n_show, "score"), ["score", "sentiment", "explanation"], key="se_top_neg",
                     title="Most negative responses", population=len(df))

ui.disclaimer()
