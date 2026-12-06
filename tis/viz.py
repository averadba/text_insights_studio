"""Plotly figure builders. All functions return figures; the UI layer renders them."""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from .config import ALL_SENTIMENT_LABELS, PALETTES, SENTIMENT_COLORS


@dataclass
class ChartPrefs:
    theme: str = "light"
    palette: str = "Accessible (Okabe-Ito)"
    continuous: str = "PuOr"
    font_size: int = 13
    height: int = 420
    legend: str = "right"            # right | bottom | top | hidden
    data_labels: bool = False
    decimals: int = 2
    sort: str = "descending"         # descending | ascending | alphabetical
    max_categories: int = 20
    export_format: str = "png"       # modebar download format: png | svg

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def template(self) -> str:
        return "plotly_dark" if self.theme == "dark" else "plotly_white"

    @property
    def colors(self):
        return PALETTES.get(self.palette) or px.colors.qualitative.Plotly


def style(fig: go.Figure, p: ChartPrefs, title: str = "", subtitle: str = "", x: str | None = None,
          y: str | None = None) -> go.Figure:
    t = f"<b>{title}</b>" + (f"<br><sup>{subtitle}</sup>" if subtitle else "")
    legend = {"right": dict(orientation="v", x=1.02, y=1),
              "bottom": dict(orientation="h", y=-0.2, x=0),
              "top": dict(orientation="h", y=1.12, x=0)}.get(p.legend, {})
    fig.update_layout(template=p.template, title=dict(text=t, x=0, xanchor="left"), height=p.height,
                      font=dict(size=p.font_size), legend=legend, showlegend=p.legend != "hidden",
                      margin=dict(l=10, r=10, t=70 if subtitle else 50, b=10), colorway=list(p.colors))
    if x is not None:
        fig.update_xaxes(title_text=x)
    if y is not None:
        fig.update_yaxes(title_text=y)
    return fig


def _sort(df: pd.DataFrame, value: str, label: str, p: ChartPrefs) -> pd.DataFrame:
    if p.sort == "alphabetical":
        df = df.sort_values(label)
    else:
        df = df.sort_values(value, ascending=p.sort == "ascending")
    return df.head(p.max_categories)


def bar(df: pd.DataFrame, x: str, y: str, p: ChartPrefs, title="", subtitle="", horizontal=True,
        color: str | None = None, xlab=None, ylab=None) -> go.Figure:
    d = _sort(df, y, x, p)
    if horizontal:
        fig = px.bar(d, x=y, y=x, orientation="h", color=color, color_discrete_sequence=p.colors,
                     text=y if p.data_labels else None)
        fig.update_yaxes(categoryorder="array", categoryarray=list(d[x])[::-1])
        style(fig, p, title, subtitle, ylab or y, xlab or x)
    else:
        fig = px.bar(d, x=x, y=y, color=color, color_discrete_sequence=p.colors,
                     text=y if p.data_labels else None)
        style(fig, p, title, subtitle, xlab or x, ylab or y)
    if p.data_labels:
        fig.update_traces(texttemplate=f"%{{text:.{p.decimals}f}}" if d[y].dtype.kind == "f" else "%{text}")
    return fig


def histogram(values: pd.Series, p: ChartPrefs, title="", subtitle="", xlab="", nbins=30, color=None) -> go.Figure:
    fig = px.histogram(values.to_frame("v"), x="v", nbins=nbins,
                       color_discrete_sequence=[color or p.colors[0]])
    return style(fig, p, title, subtitle, xlab, "Responses")


def sentiment_distribution(labels: pd.Series, p: ChartPrefs, title="Sentiment distribution", subtitle="") -> go.Figure:
    order = [l for l in ALL_SENTIMENT_LABELS if l in set(labels)]
    vc = labels.value_counts().reindex(order).fillna(0)
    pct = 100 * vc / max(vc.sum(), 1)
    fig = go.Figure(go.Bar(x=order, y=vc.values, marker_color=[SENTIMENT_COLORS[o] for o in order],
                           text=[f"{v:.{p.decimals}f}%" for v in pct] if p.data_labels else None,
                           customdata=pct.values, hovertemplate="%{x}: %{y} (%{customdata:.1f}%)<extra></extra>",
                           marker_pattern_shape=[_pattern(o) for o in order]))
    style(fig, p, title, subtitle, "Sentiment", "Responses")
    fig.update_layout(showlegend=False)
    return fig


def _pattern(label: str) -> str:
    # Patterns add a non-colour cue so sentiment is not conveyed by colour alone.
    return {"Very Negative": "x", "Negative": "/", "Neutral": "", "Positive": ".", "Very Positive": "+",
            "Mixed": "-"}.get(label, "")


def stacked_sentiment(df: pd.DataFrame, group: str, p: ChartPrefs, title="", subtitle="", normalize=True) -> go.Figure:
    ct = pd.crosstab(df[group], df["sentiment"], normalize="index" if normalize else False)
    if normalize:
        ct = ct * 100
    order = [l for l in ALL_SENTIMENT_LABELS if l in ct.columns]
    ct = ct[order]
    fig = go.Figure()
    for lab in order:
        fig.add_bar(y=ct.index.astype(str), x=ct[lab], name=lab, orientation="h",
                    marker_color=SENTIMENT_COLORS[lab], marker_pattern_shape=_pattern(lab),
                    text=[f"{v:.0f}" for v in ct[lab]] if p.data_labels else None)
    fig.update_layout(barmode="stack")
    return style(fig, p, title, subtitle, "% of responses" if normalize else "Responses", group)


def line_trend(df: pd.DataFrame, x: str, y: str, p: ChartPrefs, color: str | None = None, title="",
               subtitle="", ylab=None) -> go.Figure:
    fig = px.line(df, x=x, y=y, color=color, markers=True, color_discrete_sequence=p.colors)
    return style(fig, p, title, subtitle, x, ylab or y)


def heatmap(mat: pd.DataFrame, p: ChartPrefs, title="", subtitle="", zmid=None, fmt=".2f", xlab="", ylab="",
            colorscale=None) -> go.Figure:
    fig = go.Figure(go.Heatmap(z=mat.values, x=[str(c) for c in mat.columns], y=[str(i) for i in mat.index],
                               colorscale=colorscale or p.continuous, zmid=zmid,
                               text=np.vectorize(lambda v: "" if pd.isna(v) else format(v, fmt))(mat.values),
                               texttemplate="%{text}" if p.data_labels or mat.size <= 150 else None,
                               hovertemplate="%{y} / %{x}: %{z}<extra></extra>"))
    return style(fig, p, title, subtitle, xlab, ylab)


def treemap(df: pd.DataFrame, path: str, value: str, p: ChartPrefs, color: str | None = None, title="",
            subtitle="") -> go.Figure:
    fig = px.treemap(df, path=[path], values=value, color=color,
                     color_continuous_scale=p.continuous if color else None,
                     color_continuous_midpoint=0 if color else None, color_discrete_sequence=p.colors)
    return style(fig, p, title, subtitle)


def scatter_2d(df: pd.DataFrame, x: str, y: str, color: str, p: ChartPrefs, hover: list[str] | None = None,
               title="", subtitle="") -> go.Figure:
    fig = px.scatter(df, x=x, y=y, color=color, hover_data=hover, color_discrete_sequence=p.colors, opacity=0.75)
    fig.update_traces(marker=dict(size=6))
    return style(fig, p, title, subtitle, "Component 1 (approximate)", "Component 2 (approximate)")


def intertopic_map(coords: np.ndarray, sizes: np.ndarray, names: list[str], p: ChartPrefs,
                   color_values: np.ndarray | None = None) -> go.Figure:
    s = np.asarray(sizes, dtype=float)
    fig = go.Figure(go.Scatter(
        x=coords[:, 0], y=coords[:, 1], mode="markers+text", text=names, textposition="top center",
        marker=dict(size=20 + 60 * s / max(s.max(), 1), sizemode="diameter", opacity=0.7,
                    color=color_values if color_values is not None else p.colors[0],
                    colorscale=p.continuous, cmid=0 if color_values is not None else None,
                    showscale=color_values is not None, line=dict(width=1, color="#333")),
        customdata=s, hovertemplate="%{text}<br>Responses: %{customdata}<extra></extra>"))
    return style(fig, p, "Intertopic distance map",
                 "2-D PCA projection of topic vectors — distances are approximate", "PC1", "PC2")


def dendrogram(vectors: np.ndarray, names: list[str], p: ChartPrefs) -> go.Figure:
    import plotly.figure_factory as ff
    fig = ff.create_dendrogram(vectors, labels=names, orientation="left",
                               distfun=lambda X: _cos_dist(X), linkagefun=lambda d: _linkage(d))
    return style(fig, p, "Hierarchical topic dendrogram", "Average linkage on cosine distance between topics")


def _cos_dist(X):
    from scipy.spatial.distance import pdist
    return pdist(X, metric="cosine")


def _linkage(d):
    from scipy.cluster.hierarchy import linkage
    return linkage(np.nan_to_num(d, nan=1.0), method="average")


def network(cooc: np.ndarray, names: list[str], sizes: np.ndarray, p: ChartPrefs, min_edge: int = 1) -> go.Figure:
    import networkx as nx
    G = nx.Graph()
    for i, n in enumerate(names):
        G.add_node(i, label=n, size=float(sizes[i]))
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            if cooc[i, j] >= min_edge:
                G.add_edge(i, j, weight=int(cooc[i, j]))
    pos = nx.spring_layout(G, seed=42, weight="weight")
    fig = go.Figure()
    maxw = max([d["weight"] for _, _, d in G.edges(data=True)] or [1])
    for a, b, d in G.edges(data=True):
        fig.add_trace(go.Scatter(x=[pos[a][0], pos[b][0]], y=[pos[a][1], pos[b][1]], mode="lines",
                                 line=dict(width=1 + 6 * d["weight"] / maxw, color="#999"),
                                 hoverinfo="text", text=f"{names[a]} ↔ {names[b]}: {d['weight']}", showlegend=False))
    s = np.asarray(sizes, dtype=float)
    fig.add_trace(go.Scatter(x=[pos[i][0] for i in G.nodes], y=[pos[i][1] for i in G.nodes], mode="markers+text",
                             text=[names[i] for i in G.nodes], textposition="top center", showlegend=False,
                             marker=dict(size=15 + 45 * s / max(s.max(), 1), color=p.colors[0], opacity=0.8)))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return style(fig, p, "Topic co-occurrence network", "Edges = responses assigned to both topics")


def sankey(df: pd.DataFrame, cols: list[str], p: ChartPrefs, title="Flow of responses") -> go.Figure:
    labels, src, tgt, val = [], [], [], []
    index: dict[tuple, int] = {}

    def node(col, v):
        key = (col, v)
        if key not in index:
            index[key] = len(labels)
            labels.append(f"{v}")
        return index[key]

    for a, b in zip(cols[:-1], cols[1:]):
        g = df.groupby([a, b]).size().reset_index(name="n")
        for _, r in g.iterrows():
            src.append(node(a, r[a]))
            tgt.append(node(b, r[b]))
            val.append(int(r["n"]))
    colors = [SENTIMENT_COLORS.get(l, p.colors[i % len(p.colors)]) for i, l in enumerate(labels)]
    fig = go.Figure(go.Sankey(node=dict(label=labels, pad=12, color=colors),
                              link=dict(source=src, target=tgt, value=val)))
    return style(fig, p, title, " → ".join(cols))


def priority_matrix(df: pd.DataFrame, p: ChartPrefs, x_cut: float, y_cut: float) -> go.Figure:
    """df: topic, prevalence (%), avg_sentiment, responses, category."""
    fig = px.scatter(df, x="prevalence", y="avg_sentiment", size="responses", color="category",
                     text="topic", size_max=60,
                     color_discrete_map={"Strengths": "#2C5C9A", "Emerging Strengths": "#7FA9D6",
                                         "Priority Concerns": "#B35806", "Emerging Concerns": "#F1A340"},
                     symbol="category",
                     hover_data={"responses": True, "prevalence": ":.1f", "avg_sentiment": ":.2f"})
    fig.update_traces(textposition="top center")
    fig.add_vline(x=x_cut, line_dash="dash", line_color="#888")
    fig.add_hline(y=y_cut, line_dash="dash", line_color="#888")
    xmax = max(df["prevalence"].max() * 1.15, x_cut * 1.5, 1)
    for (xx, yy, txt) in [(xmax * 0.98, 0.98, "Strengths"), (0, 0.98, "Emerging Strengths"),
                          (xmax * 0.98, -0.98, "Priority Concerns"), (0, -0.98, "Emerging Concerns")]:
        fig.add_annotation(x=xx, y=yy, text=f"<i>{txt}</i>", showarrow=False, opacity=0.6,
                           xanchor="right" if xx else "left")
    fig.update_yaxes(range=[-1.05, 1.05])
    fig.update_xaxes(range=[0, xmax])
    return style(fig, p, "Topic priority matrix",
                 "Descriptive prioritisation — not a prediction of business impact",
                 "Topic prevalence (% of responses)", "Average sentiment (-1 to +1)")


def model_eval_chart(evals: pd.DataFrame, metrics: list[str], p: ChartPrefs, recommended: int | None) -> go.Figure:
    from plotly.subplots import make_subplots
    metrics = [m for m in metrics if m in evals]
    fig = make_subplots(rows=1, cols=max(1, len(metrics)), subplot_titles=metrics)
    for i, m in enumerate(metrics, start=1):
        fig.add_trace(go.Scatter(x=evals["k"], y=evals[m], mode="lines+markers", name=m,
                                 line=dict(color=p.colors[(i - 1) % len(p.colors)])), row=1, col=i)
        if recommended is not None:
            fig.add_vline(x=recommended, line_dash="dot", line_color="#888", row=1, col=i)
    style(fig, p, "Model evaluation across number of topics",
          f"Dotted line = recommended k ({recommended})" if recommended else "")
    fig.update_layout(showlegend=False)
    return fig


def wordcloud_image(freqs: dict[str, float], colormap: str = "viridis", dark: bool = False,
                    width: int = 900, height: int = 420):
    from wordcloud import WordCloud
    if not freqs:
        return None
    wc = WordCloud(width=width, height=height, background_color="#0E1117" if dark else "white",
                   colormap=colormap, prefer_horizontal=0.9, random_state=42, max_words=200)
    return wc.generate_from_frequencies(freqs).to_image()
