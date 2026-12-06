import numpy as np
import pandas as pd
import streamlit as st

from tis import evaluation as ev
from tis import topics as tm
from tis import viz
from tis.config import DATE_COL, ID_COL, TEXT_COL
from tis.exploration import ngram_frequencies
from tis.utils import estimate_tokens
from ui import components as ui
from ui import filters, state
from ui import topic_state as ts

ss = st.session_state
ui.page_header("Discover themes with statistical models, semantic clustering or LLM-based thematic analysis.")
if not ui.require_data():
    st.stop()
state.ensure_preprocessed()
p = state.prefs()
caps = state.sf_caps() if state.secrets_configured() else {"connected": False, "llm": [], "embed": []}

METHOD_LABELS = {"lda": "LDA (Latent Dirichlet Allocation)", "nmf": "NMF (TF-IDF + Non-negative Matrix Factorization)",
                 "semantic": "Semantic (embeddings + clustering)", "llm": "AI thematic analysis (Cortex LLM)"}
methods = ["lda", "nmf", "semantic"] + (["llm"] if caps.get("llm") and caps.get("ai_classify") else [])

if "tm_step" not in ss:
    ss.tm_step = "Configure & run"
if "tm_k" not in ss:
    ss.tm_k = 8
step = st.segmented_control("Step", ["Configure & run", "Optimize number of topics", "Results & editing",
                                     "Visualizations"], key="tm_step") or "Configure & run"

base = state.analysis_corpus()


def _target(scope: str) -> pd.DataFrame:
    if scope == "Current filter":
        return base[base[ID_COL].isin(filters.filtered()[ID_COL])]
    return base


def _embeddings(ids: list, texts: list, source: str):
    """Embeddings with reuse across runs (keyed by source + ids)."""
    key = (source, hash(tuple(ids)), hash(tuple(texts)) if source == "local" else 0)
    cache = ss.embeddings_cache
    if key in cache:
        return cache[key]
    if source == "local":
        emb = tm.local_embeddings(texts)
    else:
        from tis.snowflake_backend import ai_embed
        bar = st.progress(0.0, "Computing Cortex embeddings…")
        emb = ai_embed(state.sf_session(), ids, base.set_index(ID_COL).loc[ids, TEXT_COL].tolist(), source,
                       progress=bar.progress)
        state.audit("cortex_embeddings", model=source, n=len(ids))
    cache[key] = emb
    return emb


def param_controls(method: str, prefix: str, for_eval: bool = False) -> dict:
    c1, c2, c3 = st.columns(3)
    prm: dict = {}
    if method in ("lda", "nmf"):
        prm["max_iter"] = c1.number_input("Maximum iterations", 5, 2000, 20 if method == "lda" else 400,
                                          key=f"{prefix}_iter")
        prm["min_df"] = c2.number_input("Min document frequency (count)", 1, 100, 2, key=f"{prefix}_mindf",
                                        help="Ignore terms in fewer documents than this.")
        prm["max_df"] = c3.slider("Max document frequency (share)", 0.3, 1.0, 0.95, 0.05, key=f"{prefix}_maxdf",
                                  help="Ignore terms in more than this share of documents.")
        prm["max_features"] = c1.number_input("Max vocabulary size", 100, 50000, 5000, 500, key=f"{prefix}_vocab")
        ng = c2.select_slider("N-gram range", [1, 2, 3], (1, 2), key=f"{prefix}_ng")
        prm["ngram_range"] = (ng[0], ng[1])
        prm["n_keywords"] = c3.number_input("Keywords per topic", 5, 30, 10, key=f"{prefix}_nkw")
        if method == "nmf":
            prm["alpha_W"] = c1.number_input("Regularisation alpha_W", 0.0, 1.0, 0.0, 0.01, key=f"{prefix}_aw")
            aH = c2.number_input("Regularisation alpha_H (−1 = same as W)", -1.0, 1.0, -1.0, 0.01, key=f"{prefix}_ah")
            prm["alpha_H"] = "same" if aH < 0 else aH
            prm["l1_ratio"] = c3.slider("L1 ratio (0 = L2, 1 = L1)", 0.0, 1.0, 0.0, 0.05, key=f"{prefix}_l1")
    elif method == "semantic":
        srcs = ["local"] + caps.get("embed", [])
        prm["embedding_source"] = c1.selectbox(
            "Embedding model", srcs, key=f"{prefix}_emb",
            format_func=lambda s: "Local LSA (TF-IDF + SVD)" if s == "local" else f"Cortex {s}")
        algos = ["kmeans", "agglomerative", "hdbscan"] if not for_eval else ["kmeans", "agglomerative"]
        prm["algorithm"] = c2.selectbox("Clustering algorithm", algos, key=f"{prefix}_algo",
                                        format_func={"kmeans": "K-means", "agglomerative": "Agglomerative (cosine)",
                                                     "hdbscan": "HDBSCAN (density, finds k)"}.get)
        prm["reducer"] = c3.selectbox("Dimensionality reduction before clustering", ["none", "pca", "svd"],
                                      key=f"{prefix}_red", format_func={"none": "None", "pca": "PCA",
                                                                       "svd": "Truncated SVD"}.get)
        prm["n_components"] = c1.number_input("Reduced dimensions", 2, 300, 50, key=f"{prefix}_ncomp")
        if prm["algorithm"] == "hdbscan":
            prm["min_cluster_size"] = c2.number_input("Min cluster size", 2, 500, 10, key=f"{prefix}_mcs")
        prm["n_keywords"] = c3.number_input("Keywords per topic", 5, 30, 10, key=f"{prefix}_nkw")
        st.caption(":material/info: UMAP and BERTopic are not installed (heavy numba/torch dependencies exceed "
                   "Community Cloud limits). PCA/SVD + HDBSCAN with c-TF-IDF keywords is the closest reliable "
                   "equivalent.")
    prm["seed"] = c1.number_input("Random seed", 0, 99999, 42, key=f"{prefix}_seed")
    return prm


# ============================================================ RUN
if step == "Configure & run":
    method = st.selectbox("Method", methods, format_func=METHOD_LABELS.get, key="tm_method")
    if method == "llm":
        st.info("**LLM-based thematic analysis** is qualitatively different from statistical topic models: an LLM "
                "reads a sample, proposes themes, and AI_CLASSIFY assigns every response to one or more themes. "
                "Results depend on the model and prompt and have no likelihood-based metrics.", icon=":material/psychology:")
    with st.container(border=True):
        k = None
        if not (method == "semantic" and ss.get("tm_run_algo") == "hdbscan"):
            k = st.slider("Number of topics / themes", 2, 40, key="tm_k")
        if method != "llm":
            prm = param_controls(method, "tm_run")
        else:
            c1, c2 = st.columns(2)
            llm_model = c1.selectbox("Cortex model", caps["llm"], key="tm_llm_model")
            sample_size = c2.number_input("Responses sampled for theme discovery", 30, 400, 150, key="tm_llm_sample")
        c1, c2 = st.columns(2)
        scope = c1.segmented_control("Train on", ["All", "Current filter"], default="All", key="tm_scope",
                                     help="'Current filter' retrains the model on the globally filtered subset.")
        multi_t = c2.slider("Multi-topic threshold", 0.05, 0.9, 0.3, 0.05, key="tm_multi_t",
                            help="A response belongs to every topic whose normalised weight ≥ this value "
                                 "(used for co-occurrence).")
        ss.topic_multi_t = multi_t
        target = _target(scope or "All")
        texts = ss.topic_text.loc[target[ID_COL]].fillna("").tolist()
        ok = len(target) >= 10
        if not ok:
            st.warning("At least 10 responses are needed for topic modeling.", icon=":material/warning:")
        cortex = method == "llm" or (method == "semantic" and prm.get("embedding_source", "local") != "local")
        if cortex and ok:
            ss.consent_cortex = st.checkbox("I authorise sending these responses to Snowflake Cortex",
                                            ss.consent_cortex, key="tm_consent")
            toks = int(target[TEXT_COL].map(estimate_tokens).sum())
            ok = ss.consent_cortex and ui.confirm_expensive(len(target) + (1 if method == "llm" else 0), toks, "topics")
        go = st.button("Run topic model", type="primary", icon=":material/play_arrow:", disabled=not ok)
    if go:
        ids = target[ID_COL].tolist()
        try:
            with st.spinner("Fitting topic model…"):
                if method == "lda":
                    res = tm.fit_lda(texts, k, **prm)
                elif method == "nmf":
                    res = tm.fit_nmf(texts, k, **prm)
                elif method == "semantic":
                    src = prm.pop("embedding_source")
                    emb = _embeddings(ids, texts, src)
                    res = tm.fit_semantic(texts, emb, k=k or 8, embedding_source=src, **prm)
                    if src != "local":
                        res.version += f" + Snowflake Cortex AI_EMBED {src}"
                else:
                    sess = state.sf_session()
                    raw_texts = target[TEXT_COL].tolist()
                    themes = tm.discover_themes_llm(sess, raw_texts, llm_model, k, int(sample_size))
                    if not themes:
                        raise RuntimeError("The model did not return any themes. Try another model.")
                    bar = st.progress(0.0, "Assigning responses with AI_CLASSIFY…")
                    res = tm.assign_themes_llm(sess, ids, raw_texts, [t["name"] for t in themes], bar.progress)
                    res.descriptions = {i: t["description"] + (" Subthemes: " + "; ".join(t["subthemes"])
                                                               if t["subthemes"] else "") for i, t in enumerate(themes)}
                    res.params.update({"model": llm_model, "sample_size": int(sample_size)})
                    res.version = f"Snowflake Cortex AI_COMPLETE {llm_model} + AI_CLASSIFY"
            if res.n_topics == 0:
                st.error("No topics found (HDBSCAN labelled everything as noise). Lower the min cluster size.",
                         icon=":material/error:")
            else:
                ts.store_result(res, ids, multi_t)
                ss.topic_meta = {"method": METHOD_LABELS[method], "method_key": method, "params": res.params,
                                 "metrics": res.metrics, "n_docs": len(ids), "scope": scope, "version": res.version,
                                 "preprocessing": ss.topic_cfg.to_dict(), "run_at": pd.Timestamp.now('UTC').isoformat()}
                state.audit("topic_model_run", method=method, k=res.n_topics, n=len(ids))
                st.success(f"Found {res.n_topics} topics. Open **Results & editing** to review them.",
                           icon=":material/check_circle:")
        except Exception as e:
            st.error(f"Topic modeling failed: {e}", icon=":material/error:")
    if ss.topic_result is not None:
        m = ss.topic_meta
        st.caption(f"Current model: **{m['method']}** · {ss.topic_result.n_topics} topics · {m['n_docs']:,} responses")
        st.dataframe(pd.DataFrame([{"metric": k, "value": round(v, 4) if isinstance(v, float) else v}
                                   for k, v in m["metrics"].items()]), hide_index=True)

# ============================================================ OPTIMIZE
elif step == "Optimize number of topics":
    method = st.selectbox("Method", [m for m in methods if m != "llm"], format_func=METHOD_LABELS.get,
                          key="tm_eval_method")
    st.caption("Metrics computed: " + ", ".join(ev.APPLICABLE[method]) + ". Metrics that do not apply to this "
               "algorithm are not calculated.")
    with st.container(border=True):
        kr = st.slider("Range of topics to evaluate", 2, 40, (3, 12), key="tm_eval_range")
        step_k = st.number_input("Step", 1, 5, 1, key="tm_eval_step")
        n_seeds = st.number_input("Seeds per k (for stability)", 1, 5, 2, key="tm_eval_seeds",
                                  help="Each k is fit with several random seeds; stability is the mean best-match "
                                       "Jaccard overlap of topic keywords across seeds.")
        prm = param_controls(method, "tm_eval", for_eval=True)
        ks = list(range(kr[0], kr[1] + 1, int(step_k)))
        st.caption(f"{len(ks) * int(n_seeds)} model fits will be run locally.")
        go = st.button("Evaluate", type="primary", icon=":material/query_stats:")
    if go:
        texts = ss.topic_text.loc[base[ID_COL]].fillna("").tolist()
        emb = None
        if method == "semantic":
            src = prm.pop("embedding_source")
            if src != "local" and not ss.consent_cortex:
                st.error("Consent to use Snowflake Cortex is required for Cortex embeddings.", icon=":material/error:")
                st.stop()
            emb = _embeddings(base[ID_COL].tolist(), texts, src)
        bar = st.progress(0.0, "Evaluating candidate models…")
        try:
            evals = ev.evaluate_range(method, texts, ks, prm, emb, int(n_seeds), bar.progress)
            ss.eval_df = evals
            ss.eval_meta = {"method": METHOD_LABELS[method], "method_key": method, "params": prm, "ks": ks,
                            "seeds": int(n_seeds)}
            state.audit("topic_optimization", method=method, ks=ks)
        except Exception as e:
            st.error(f"Evaluation failed: {e}", icon=":material/error:")
    if ss.eval_df is not None:
        evals = ss.eval_df
        rec, comp = ev.recommend(evals)
        metrics = [m for m in ev.APPLICABLE.get(ss.eval_meta.get("method_key", ""), []) if m in evals] or \
                  [c for c in evals.columns if c not in ("k", "n_topics_found")]
        ui.chart(viz.model_eval_chart(evals, metrics, p, rec), "tm_eval_chart")
        st.success(f"Recommended number of topics: **{rec}** ({ss.eval_meta['method']})", icon=":material/recommend:")
        st.dataframe(evals.assign(composite_score=comp.round(3)).round(4), hide_index=True)
        with st.expander(":material/balance: How the recommendation works and trade-offs"):
            st.markdown(
                "The recommendation maximises a weighted z-score composite of **NPMI coherence** (40%), "
                "**topic diversity** (25%), **silhouette** (20%, semantic only) and **stability** (15%) — using only "
                "metrics that apply to the algorithm. **Perplexity** (LDA) and **reconstruction error** (NMF) are "
                "shown but excluded because they improve almost automatically as k grows. Fewer topics are easier "
                "to communicate; more topics are more specific but may be redundant. Review keywords and examples "
                "before accepting — you can override the recommendation.")
        def _use_k(k_: int) -> None:
            ss.tm_k = k_
            ss.tm_step = "Configure & run"
        if rec is not None:
            st.button(f"Use k = {rec} on the Configure & run step", icon=":material/check:", on_click=_use_k,
                      args=(int(rec),))

# ============================================================ RESULTS
elif step == "Results & editing":
    if ss.topic_result is None:
        ui.empty_state(":material/hub: No topic model yet", "Run a model in **Configure & run** first.")
        st.stop()
    res = ss.topic_result
    c1, c2 = st.columns(2)
    if res.method != "llm":
        thr = c1.slider(f"Minimum assignment strength ({res.strength_label})", 0.0, 1.0,
                        float(ss.get("topic_min_strength", 0.0)), 0.01, key="tm_thr",
                        help="Responses below this strength move to Other / Unassigned.")
        if thr != ss.get("topic_min_strength", 0.0):
            ss.topic_min_strength = thr
            ts.recompute()
    if caps.get("llm") and res.method != "llm":
        if c2.button("Generate topic names & descriptions with Cortex", icon=":material/auto_awesome:",
                     disabled=not ss.consent_cortex):
            comb = state.combined()
            ex = {t: comb[comb["topic_id"] == t].nlargest(3, "topic_strength")[TEXT_COL].tolist()
                  for t in range(res.n_topics)}
            with st.spinner("Naming topics…"):
                try:
                    labels = tm.generate_topic_labels_llm(state.sf_session(), caps["llm"][0], res, ex)
                    for t, (nm, desc) in labels.items():
                        if nm:
                            ss.topic_names[t] = nm
                        ss.topic_desc[t] = desc
                    state.audit("topic_names_generated", model=caps["llm"][0])
                except Exception as e:
                    st.error(f"Naming failed: {e}", icon=":material/error:")

    df = filters.filtered()
    prof = ts.profiles(df)
    st.caption("Edit **Name**, **Description** and **Hidden** directly in the table. Original model assignments "
               "are preserved for auditing.")
    edited = st.data_editor(
        prof, hide_index=True, key="tm_prof_editor",
        disabled=[c for c in prof.columns if c not in ("Name", "Description", "Hidden")],
        column_config={"Keywords": st.column_config.TextColumn(width="large"),
                       "% of responses": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f%%")})
    changed = False
    for _, r in edited.iterrows():
        t = int(r["Topic ID"])
        if t < 0:
            continue
        if r["Name"] != ss.topic_names.get(t):
            ss.topic_names[t] = r["Name"]; changed = True
        if r["Description"] != ss.topic_desc.get(t, ""):
            ss.topic_desc[t] = r["Description"]; changed = True
        if bool(r["Hidden"]) != (t in ss.topic_hidden):
            ss.topic_hidden = [h for h in ss.topic_hidden if h != t] + ([t] if r["Hidden"] else []); changed = True
    if changed:
        state.audit("topics_edited")
        st.rerun()

    real = [t for t in sorted(ss.topic_names) if t >= 0]
    with st.expander(":material/merge: Merge topics"):
        by_name = {ss.topic_names[t]: t for t in real}
        srcs = [by_name[n] for n in st.multiselect("Topics to merge", list(by_name), key="tm_merge_src")]
        new_name = st.text_input("Name of merged topic", key="tm_merge_name")
        if st.button("Merge", disabled=len(srcs) < 2):
            ts.merge(srcs, new_name)
            st.rerun()
    with st.expander(":material/swap_horiz: Reassign responses"):
        rid = st.multiselect("Response IDs", df[ID_COL].tolist(), key="tm_re_ids", max_selections=200)
        targets = {ss.topic_names.get(t, f"Topic {t}"): t for t in real}
        targets["Other / Unassigned"] = -1
        to_name = st.selectbox("Move to topic", list(targets), key="tm_re_to")
        if st.button("Reassign", disabled=not rid):
            ts.reassign(rid, targets[to_name])
            st.rerun()
    with st.expander(":material/history: Audit: original vs adjusted assignments"):
        ta = ss.topic_assign
        changed_n = int((ta["topic_model"] != ta["topic_adjusted"]).sum())
        st.write(f"{changed_n:,} responses differ from the original model assignment "
                 f"({len(ss.get('topic_merges', []))} merges, {len(ss.get('topic_overrides', {}))} manual overrides).")
        st.dataframe(ta[ta["topic_model"] != ta["topic_adjusted"]].head(500), hide_index=True)

    st.subheader("Review responses by topic", anchor=False)
    names = sorted(df["topic"].unique())
    pick = st.selectbox("Topic", names, key="tm_review")
    sub = df[df["topic"] == pick].sort_values("topic_strength", ascending=False)
    st.caption("Sorted by assignment strength — the first rows are the most representative responses.")
    ui.verbatims(sub, ["topic_strength"] + [c for c in ["sentiment", "score"] if c in sub], key="tm_review_v")

# ============================================================ VISUALS
else:
    if ss.topic_result is None:
        ui.empty_state(":material/hub: No topic model yet", "Run a model in **Configure & run** first.")
        st.stop()
    res = ss.topic_result
    df = filters.filtered()
    vis_df = df[df["topic"] != "Other / Unassigned"] if st.toggle("Hide Other / Unassigned", True, key="tm_hide_other") else df
    counts = vis_df["topic"].value_counts().rename_axis("Topic").reset_index(name="Responses")
    charts = ["Topic frequency", "Treemap", "Keyword importance", "Topic word cloud", "Document map",
              "Similarity heatmap", "Dendrogram", "Co-occurrence network", "Trends over time", "By category"]
    if res.method != "llm":
        charts.insert(5, "Intertopic distance map")
    ch = st.selectbox("Visualization", charts, key="tm_vis")
    real = [t for t in range(res.n_topics) if t not in ss.topic_hidden]
    names = [ss.topic_names.get(t, f"Topic {t}") for t in real]
    name_to_id = dict(zip(names, real))

    if ch == "Topic frequency":
        ev_ = ui.chart(viz.bar(counts, "Topic", "Responses", p, "Topic frequency", "Click a bar to see responses"),
                       "tm_freq", selectable=True)
        pts = ui.selected_points(ev_)
        if pts:
            ui.verbatims(df[df["topic"] == pts[0].get("y")], key="tm_freq_v")
    elif ch == "Treemap":
        if "score" in vis_df:
            agg = vis_df.groupby("topic").agg(Responses=("topic", "size"), avg=("score", "mean")).reset_index()
            fig = viz.treemap(agg, "topic", "Responses", p, "avg", "Topic prevalence", "Colour = average sentiment")
        else:
            fig = viz.treemap(counts.rename(columns={"Topic": "topic"}), "topic", "Responses", p, None, "Topic prevalence")
        ui.chart(fig, "tm_tree")
    elif ch in ("Keyword importance", "Topic word cloud"):
        t = name_to_id[st.selectbox("Topic", list(name_to_id), key="tm_kw_t")]
        kw = pd.DataFrame(res.keywords[t], columns=["Keyword", "Weight"])
        if ch == "Keyword importance":
            if res.method == "llm":
                st.info("LLM themes have no keyword weights; showing most frequent words in assigned responses.",
                        icon=":material/info:")
                toks = [x.split() for x in ss.topic_text.loc[df[df["topic_id"] == t][ID_COL]]]
                kw = ngram_frequencies(toks, 1, 15).rename(columns={"term": "Keyword", "frequency": "Weight"})
            ui.chart(viz.bar(kw, "Keyword", "Weight", p, f"Keyword importance — {ss.topic_names.get(t)}",
                             res.strength_label if res.method != "llm" else "Word frequency"), "tm_kw")
        else:
            toks = [x.split() for x in ss.topic_text.loc[df[df["topic_id"] == t][ID_COL]]]
            fr = ngram_frequencies(toks, 1, 150)
            img = viz.wordcloud_image(dict(zip(fr["term"], fr["frequency"])), "viridis", p.theme == "dark")
            if img is not None:
                st.image(img, caption=f"Word cloud — {ss.topic_names.get(t)}", width="stretch")
    elif ch == "Intertopic distance map":
        V = res.topic_vectors[real]
        coords = tm.project_2d(V, "pca") if len(real) >= 3 else np.zeros((len(real), 2))
        sizes = np.array([(df["topic_id"] == t).sum() for t in real])
        sent = np.array([df.loc[df["topic_id"] == t, "score"].mean() for t in real]) if "score" in df else None
        ui.chart(viz.intertopic_map(coords, sizes, names, p, sent), "tm_idm")
        st.caption("Colour = average sentiment (if computed). Bubble size = responses. Projection is approximate.")
    elif ch == "Document map":
        proj = st.segmented_control("Projection", ["pca", "tsne"], default="pca", key="tm_proj",
                                    format_func={"pca": "PCA (fast)", "tsne": "t-SNE (slower)"}.get) or "pca"
        ta = ss.topic_assign.reset_index(drop=True)
        X = res.embeddings if res.embeddings is not None else res.doc_topic
        n_max = 3000
        idx = np.arange(len(ta)) if len(ta) <= n_max else np.random.default_rng(0).choice(len(ta), n_max, replace=False)

        @st.cache_data(show_spinner="Projecting documents…", max_entries=6)
        def _proj(_X, key, method):
            return tm.project_2d(_X, method)
        xy = _proj(X[idx], (ss.topic_meta.get("run_at"), len(idx)), proj)
        plot = ta.iloc[idx][[ID_COL]].assign(x=xy[:, 0], y=xy[:, 1]).merge(df[[ID_COL, "topic"]], on=ID_COL)
        ui.chart(viz.scatter_2d(plot, "x", "y", "topic", p, [ID_COL], "Document map",
                                f"{proj.upper()} projection of {'embeddings' if res.embeddings is not None else 'topic weights'}"
                                " — approximate, distances are not exact"), "tm_docmap")
    elif ch == "Similarity heatmap":
        S = tm.topic_similarity(res)[np.ix_(real, real)]
        ui.chart(viz.heatmap(pd.DataFrame(S, index=names, columns=names), p, "Topic similarity",
                             "Cosine similarity of topic vectors", colorscale="Blues"), "tm_sim")
    elif ch == "Dendrogram":
        V = res.topic_vectors[real] if res.topic_vectors is not None and len(res.topic_vectors) else \
            res.doc_topic.T[real]
        if len(real) < 3:
            st.info("At least 3 topics are needed.", icon=":material/info:")
        else:
            ui.chart(viz.dendrogram(V, names, p), "tm_dendro")
    elif ch == "Co-occurrence network":
        multi = ss.topic_assign.set_index(ID_COL).loc[df[ID_COL], "topics_multi"].tolist()
        C = tm.cooccurrence(multi, res.n_topics)[np.ix_(real, real)]
        sizes = np.array([(df["topic_id"] == t).sum() for t in real])
        min_edge = st.slider("Minimum shared responses per edge", 1, 50, max(1, ss.min_group), key="tm_net_min")
        if C.max() == 0:
            st.info("No responses are assigned to more than one topic at the current multi-topic threshold.",
                    icon=":material/info:")
        else:
            ui.chart(viz.network(C, names, sizes, p, min_edge), "tm_net")
            ui.chart(viz.heatmap(pd.DataFrame(C, index=names, columns=names), p, "Topic co-occurrence matrix",
                                 "Responses assigned to both topics", fmt=".0f", colorscale="Blues"), "tm_cooc")
    elif ch == "Trends over time":
        if df[DATE_COL].isna().all():
            st.info("No date column was mapped during import.", icon=":material/info:")
        else:
            per = st.segmented_control("Period", ["W", "M", "Q"], default="M", key="tm_period",
                                       format_func={"W": "Week", "M": "Month", "Q": "Quarter"}.get) or "M"
            tmp = vis_df.dropna(subset=[DATE_COL]).assign(period=lambda x: x[DATE_COL].dt.to_period(per).dt.start_time)
            tr = tmp.groupby(["period", "topic"]).size().reset_index(name="Responses")
            tot = tmp.groupby("period").size()
            tr["Share (%)"] = 100 * tr["Responses"] / tr["period"].map(tot)
            ui.chart(viz.line_trend(tr, "period", "Share (%)", p, "topic", "Topic prevalence over time",
                                    "% of responses in each period"), "tm_trend")
    else:
        groups = [g for g in ss.meta.get("group_cols", []) if g in df]
        if not groups:
            st.info("No categorical variables were selected during import.", icon=":material/info:")
        else:
            g = st.selectbox("Category", groups, key="tm_cat")
            sizes = vis_df[g].value_counts()
            keep = sizes[sizes >= ss.min_group].index
            ct = pd.crosstab(vis_df[vis_df[g].isin(keep)][g], vis_df[vis_df[g].isin(keep)]["topic"],
                             normalize="index") * 100
            ui.chart(viz.heatmap(ct, p, f"Topic distribution by {g}", f"% of each group's responses; groups < "
                                 f"{ss.min_group} suppressed", fmt=".0f", colorscale="Blues"), "tm_bycat")
ui.disclaimer()
