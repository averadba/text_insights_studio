import pandas as pd
import streamlit as st

from tis import viz
from tis.config import DATE_COL, ID_COL, NEGATIVE_LABELS, POSITIVE_LABELS
from tis.summary import classify_quadrants
from ui import components as ui
from ui import filters, state

ss = st.session_state
ui.page_header("Sentiment × topic dashboard and the topic priority matrix.")
if not ui.require_data():
    st.stop()
if ss.sentiment is None or ss.topic_assign is None:
    missing = [n for n, v in [("sentiment analysis", ss.sentiment), ("topic modeling", ss.topic_assign)] if v is None]
    ui.empty_state(":material/insights: Results needed", "Run " + " and ".join(missing) + " first.",
                   "app_pages/sentiment.py" if ss.sentiment is None else "app_pages/topics.py", "Go")
    st.stop()
p = state.prefs()
k = ss.min_group
df = filters.filtered()
df = df[df["sentiment"].notna()]
if st.toggle("Exclude Other / Unassigned", True, key="in_excl"):
    df = df[df["topic"] != "Other / Unassigned"]
if df.empty:
    st.warning("No responses with both sentiment and topic match the filters.", icon=":material/filter_alt_off:")
    st.stop()

sizes = df["topic"].value_counts()
small = sizes[sizes < k].index
if len(small):
    st.caption(f":material/shield: {len(small)} topic(s) with fewer than {k} responses are suppressed.")
df = df[~df["topic"].isin(small)]
agg = df.groupby("topic").agg(responses=("topic", "size"), avg_sentiment=("score", "mean"),
                              pct_pos=("sentiment", lambda s: 100 * s.isin(POSITIVE_LABELS).mean()),
                              pct_neu=("sentiment", lambda s: 100 * (s == "Neutral").mean()),
                              pct_neg=("sentiment", lambda s: 100 * s.isin(NEGATIVE_LABELS).mean())).reset_index()
agg["prevalence"] = 100 * agg["responses"] / len(df)

# ------------------------------------------------ priority matrix
st.subheader("Topic priority matrix", anchor=False)
c1, c2 = st.columns(2)
x_cut = c1.slider("Prevalence threshold (% of responses)", 0.0, float(max(agg["prevalence"].max(), 1.0)),
                  float(round(100 / max(len(agg), 1), 1)), 0.5, key="in_xcut",
                  help="Default = an equal share across topics (100 / number of topics).")
y_cut = c2.slider("Sentiment threshold", -1.0, 1.0, 0.0, 0.05, key="in_ycut")
quad = classify_quadrants([{"topic": r.topic, "pct_of_responses": r.prevalence, "avg_sentiment": r.avg_sentiment}
                           for r in agg.itertuples()], x_cut, y_cut)
ss.quadrants = {"cuts": {"prevalence": x_cut, "sentiment": y_cut}, "quadrants": quad}
inv = {t: q for q, ts_ in quad.items() for t in ts_}
agg["category"] = agg["topic"].map(inv)
ui.chart(viz.priority_matrix(agg, p, x_cut, y_cut), "in_matrix")
cols = st.columns(4)
for col, q in zip(cols, ["Priority Concerns", "Emerging Concerns", "Strengths", "Emerging Strengths"]):
    with col.container(border=True, height="stretch"):
        st.markdown(f"**{q}**")
        st.write(", ".join(quad[q]) or "—")
st.caption("Quadrants are descriptive prioritisation categories, not predictions of business impact.")

view = st.segmented_control("Analysis", ["Sentiment by topic", "Heatmap", "Frequency vs sentiment",
                                         "By demographic", "Trends", "Sankey"], default="Sentiment by topic",
                            key="in_view")
if view == "Sentiment by topic":
    c1, c2 = st.columns(2)
    with c1:
        ui.chart(viz.bar(agg, "topic", "avg_sentiment", p, "Average sentiment by topic", "-1 to +1",
                         xlab="Topic", ylab="Average sentiment"), "in_avg")
    with c2:
        ui.chart(viz.stacked_sentiment(df, "topic", p, "Sentiment mix by topic", "% of each topic's responses"),
                 "in_stack")
    st.dataframe(agg.round(2), hide_index=True)
elif view == "Heatmap":
    ct = pd.crosstab(df["topic"], df["sentiment"], normalize="index") * 100
    order = [c for c in ["Very Negative", "Negative", "Neutral", "Positive", "Very Positive", "Mixed"] if c in ct]
    ui.chart(viz.heatmap(ct[order], p, "Topic × sentiment", "% of each topic's responses", fmt=".0f",
                         colorscale="Blues"), "in_heat")
elif view == "Frequency vs sentiment":
    import plotly.express as px
    fig = px.scatter(agg, x="responses", y="avg_sentiment", text="topic", size="responses",
                     color="avg_sentiment", color_continuous_scale=p.continuous, color_continuous_midpoint=0)
    fig.update_traces(textposition="top center")
    ui.chart(viz.style(fig, p, "Topic frequency vs average sentiment", "", "Responses", "Average sentiment"),
             "in_scatter")
elif view == "By demographic":
    groups = [g for g in ss.meta.get("group_cols", []) if g in df]
    if not groups:
        st.info("No categorical variables were selected during import.", icon=":material/info:")
    else:
        g = st.selectbox("Group", groups, key="in_group")
        piv = df.pivot_table(index="topic", columns=g, values="score", aggfunc="mean")
        cnt = df.pivot_table(index="topic", columns=g, values="score", aggfunc="count")
        ui.chart(viz.heatmap(piv.where(cnt >= k), p, f"Average sentiment by topic and {g}",
                             f"Blank = fewer than {k} responses", zmid=0), "in_demo")
        share = pd.crosstab(df["topic"], df[g], normalize="columns") * 100
        share = share[[c for c in share.columns if (df[g] == c).sum() >= k]]
        ui.chart(viz.heatmap(share, p, f"Topic distribution within each {g}", "% of group's responses", fmt=".0f",
                             colorscale="Blues"), "in_demo_share")
elif view == "Trends":
    if df[DATE_COL].isna().all():
        st.info("No date column was mapped during import.", icon=":material/info:")
    else:
        per = st.segmented_control("Period", ["M", "Q"], default="M", key="in_per",
                                   format_func={"M": "Month", "Q": "Quarter"}.get) or "M"
        tmp = df.dropna(subset=[DATE_COL]).assign(period=lambda x: x[DATE_COL].dt.to_period(per).dt.start_time)
        tr = tmp.groupby(["period", "topic"]).agg(n=("score", "size"), avg=("score", "mean")).reset_index()
        tr = tr[tr["n"] >= k]
        ui.chart(viz.line_trend(tr, "period", "avg", p, "topic", "Average sentiment by topic over time",
                                f"Points with fewer than {k} responses suppressed", "Average sentiment"), "in_trend")
else:
    groups = [g for g in ss.meta.get("group_cols", []) if g in df]
    chain = ([st.selectbox("Demographic group", groups, key="in_sk_g")] if groups else []) + ["topic", "sentiment"]
    flows = df.groupby(chain).size().reset_index(name="n")
    flows = flows[flows["n"] >= k]
    expanded = flows.loc[flows.index.repeat(flows["n"])][chain]
    if expanded.empty:
        st.info("All flows are below the minimum reporting size.", icon=":material/shield:")
    else:
        ui.chart(viz.sankey(expanded, chain, p, "Demographic → topic → sentiment"), "in_sankey")
        st.caption(f"Flows with fewer than {k} responses are omitted.")

st.subheader("Drill down", anchor=False)
t = st.selectbox("Topic", sorted(df["topic"].unique()), key="in_drill_t", index=None, placeholder="Choose a topic…")
s = st.multiselect("Sentiment", sorted(df["sentiment"].unique()), key="in_drill_s")
if t:
    sub = df[(df["topic"] == t) & (df["sentiment"].isin(s) if s else True)]
    ui.verbatims(sub, ["sentiment", "score", "topic_strength"], key="in_drill_v")
ui.disclaimer()
