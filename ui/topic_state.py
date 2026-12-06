"""Topic assignment bookkeeping: original model output vs user adjustments (audit trail)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from tis.config import ID_COL
from tis.topics import UNASSIGNED, TopicResult

from . import state


def store_result(res: TopicResult, ids: list, multi_threshold: float) -> None:
    ss = st.session_state
    ss.topic_result = res
    multi = res.multi_assign(multi_threshold)
    ss.topic_assign = pd.DataFrame({ID_COL: ids, "topic_model": res.assignments.astype(int),
                                    "strength": np.round(res.strength, 4), "topic_adjusted": res.assignments.astype(int),
                                    "topics_multi": multi})
    ss.topic_names = res.names or res.default_names()
    ss.topic_desc = dict(res.descriptions)
    ss.topic_hidden = []
    ss.topic_merges = []      # list of (sources, target)
    ss.topic_overrides = {}   # id -> topic
    ss.topic_min_strength = 0.0
    ss.summary = None


def recompute() -> None:
    """adjusted = model assignment -> strength threshold -> merges -> manual overrides."""
    ss = st.session_state
    ta = ss.topic_assign
    if ta is None:
        return
    adj = ta["topic_model"].copy()
    adj[ta["strength"] < ss.get("topic_min_strength", 0.0)] = UNASSIGNED
    for sources, target in ss.get("topic_merges", []):
        adj[adj.isin(sources)] = target
    ov = ss.get("topic_overrides", {})
    if ov:
        m = ta[ID_COL].map(ov)
        adj = m.where(m.notna(), adj).astype(int)
    ta["topic_adjusted"] = adj.astype(int)
    ta["topics_multi"] = [[next((t for s, t in ss.get("topic_merges", []) if x in s), x) for x in lst]
                          for lst in ss.topic_result.multi_assign(ss.get("topic_multi_t", 0.3))]
    ss.topic_assign = ta


def merge(sources: list[int], new_name: str) -> None:
    ss = st.session_state
    target = min(sources)
    ss.topic_merges.append((list(sources), target))
    ss.topic_names[target] = new_name or ss.topic_names.get(target)
    for s in sources:
        if s != target:
            ss.topic_hidden = [h for h in ss.topic_hidden if h != s]
    recompute()
    state.audit("topics_merged", sources=sources, target=target)


def reassign(ids: list, topic: int) -> None:
    ss = st.session_state
    for i in ids:
        ss.topic_overrides[i] = int(topic)
    recompute()
    state.audit("responses_reassigned", n=len(ids), topic=int(topic))


def profiles(df: pd.DataFrame) -> pd.DataFrame:
    """Topic profile table from the combined (filtered) dataframe."""
    ss = st.session_state
    res: TopicResult = ss.topic_result
    rows = []
    n = len(df)
    for t in sorted(df["topic_id"].dropna().unique()):
        t = int(t)
        g = df[df["topic_id"] == t]
        kws = res.keywords[t] if 0 <= t < len(res.keywords) else []
        row = {"Topic ID": t, "Name": ss.topic_names.get(t, "Other / Unassigned") if t >= 0 else "Other / Unassigned",
               "Description": ss.topic_desc.get(t, ""),
               "Keywords": ", ".join(w for w, _ in kws[:10]),
               "Keyword weights": ", ".join(f"{w}:{v:.3f}" for w, v in kws[:10]) if res.method != "llm" else "n/a",
               "Responses": len(g), "% of responses": round(100 * len(g) / max(n, 1), 1),
               "Mean assignment strength": round(float(g["topic_strength"].mean()), 3),
               "Hidden": t in ss.topic_hidden}
        if "sentiment" in g and g["sentiment"].notna().any():
            row["Avg sentiment"] = round(float(g["score"].mean()), 3)
            row["% positive"] = round(100 * g["sentiment"].isin(["Positive", "Very Positive"]).mean(), 1)
            row["% neutral"] = round(100 * (g["sentiment"] == "Neutral").mean(), 1)
            row["% negative"] = round(100 * g["sentiment"].isin(["Negative", "Very Negative"]).mean(), 1)
        rows.append(row)
    return pd.DataFrame(rows)
