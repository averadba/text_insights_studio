"""Topic modeling: LDA, NMF, semantic (embeddings + clustering), and Cortex LLM themes."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import sklearn
from sklearn.decomposition import NMF, PCA, LatentDirichletAllocation, TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.preprocessing import normalize

from . import evaluation as ev
from .privacy import DATA_GUARD, sanitize_for_prompt

UNASSIGNED = -1


@dataclass
class TopicResult:
    method: str
    params: dict
    n_topics: int
    assignments: np.ndarray                 # dominant topic per doc (-1 = unassigned)
    strength: np.ndarray                    # assignment strength (method-specific meaning)
    strength_label: str
    keywords: list[list[tuple[str, float]]]  # per topic (term, weight)
    doc_topic: np.ndarray | None = None      # n_docs x k weights, if available
    topic_vectors: np.ndarray | None = None  # k x d for distance maps
    embeddings: np.ndarray | None = None     # doc embeddings for scatter (semantic)
    metrics: dict = field(default_factory=dict)
    names: dict = field(default_factory=dict)
    descriptions: dict = field(default_factory=dict)
    version: str = f"scikit-learn {sklearn.__version__}"

    def default_names(self) -> dict:
        return {i: f"T{i}: " + ", ".join(w for w, _ in kw[:3]) for i, kw in enumerate(self.keywords)}

    def multi_assign(self, threshold: float) -> list[list[int]]:
        """All topics whose normalised weight >= threshold (multi-topic)."""
        if self.doc_topic is None:
            return [[a] if a >= 0 else [] for a in self.assignments]
        W = self.doc_topic / np.clip(self.doc_topic.sum(axis=1, keepdims=True), 1e-12, None)
        return [list(np.where(r >= threshold)[0]) for r in W]


def _vectorizer(kind: str, min_df, max_df, max_features, ngram_range):
    cls = CountVectorizer if kind == "count" else TfidfVectorizer
    return cls(min_df=min_df, max_df=max_df, max_features=max_features, ngram_range=tuple(ngram_range),
               token_pattern=r"(?u)\b[^\W\d_][^\W\d_]+\b")


def _safe_df(n_docs: int, min_df, max_df):
    """Relax document-frequency limits on tiny corpora so vectorisation succeeds."""
    if isinstance(min_df, int) and min_df > max(1, n_docs // 2):
        min_df = 1
    if isinstance(max_df, float) and max_df * n_docs < (min_df if isinstance(min_df, int) else 1):
        max_df = 1.0
    return min_df, max_df


def _fit_vectorizer(kind: str, texts, min_df, max_df, max_features, ngram_range):
    """Fit a vectorizer, relaxing document-frequency limits if nothing survives."""
    min_df, max_df = _safe_df(len(texts), min_df, max_df)
    vec = _vectorizer(kind, min_df, max_df, max_features, ngram_range)
    try:
        X = vec.fit_transform(texts)
    except ValueError:
        min_df, max_df = 1, 1.0
        vec = _vectorizer(kind, min_df, max_df, max_features, ngram_range)
        X = vec.fit_transform(texts)
    return vec, X, min_df, max_df


def _top_terms(components: np.ndarray, vocab: np.ndarray, n: int):
    kws, idx = [], []
    for row in components:
        top = np.argsort(row)[::-1][:n]
        kws.append([(str(vocab[i]), float(row[i])) for i in top])
        idx.append(list(top))
    return kws, idx


def _assign(W: np.ndarray, min_strength: float):
    norm = W / np.clip(W.sum(axis=1, keepdims=True), 1e-12, None)
    dom = norm.argmax(axis=1)
    strength = norm.max(axis=1)
    empty = W.sum(axis=1) <= 1e-12
    dom = np.where((strength < min_strength) | empty, UNASSIGNED, dom)
    return dom, np.where(empty, 0.0, strength), norm


def fit_lda(texts, k: int, max_iter: int = 20, min_df=2, max_df: float = 0.95, max_features: int = 5000,
            ngram_range=(1, 1), seed: int = 42, n_keywords: int = 10, min_strength: float = 0.0,
            learning_method: str = "auto") -> TopicResult:
    if learning_method == "auto":
        learning_method = "online" if len(texts) > 5000 else "batch"
    vec, X, min_df, max_df = _fit_vectorizer("count", texts, min_df, max_df, max_features, ngram_range)
    vocab = vec.get_feature_names_out()
    lda = LatentDirichletAllocation(n_components=k, max_iter=max_iter, random_state=seed,
                                    learning_method=learning_method)
    W = lda.fit_transform(X)
    comp = lda.components_ / lda.components_.sum(axis=1, keepdims=True)
    kws, idx = _top_terms(comp, vocab, n_keywords)
    dom, strength, norm = _assign(W, min_strength)
    # Docs with no vocabulary terms get a uniform distribution -> unassigned.
    empty = np.asarray(X.sum(axis=1)).ravel() == 0
    dom[empty] = UNASSIGNED
    metrics = {"coherence_npmi": ev.coherence(idx, X, "npmi"), "coherence_umass": ev.coherence(idx, X, "umass"),
               "diversity": ev.diversity([[w for w, _ in t] for t in kws]),
               "perplexity": float(lda.perplexity(X)),
               "pct_unassigned": float(100 * (dom == UNASSIGNED).mean())}
    return TopicResult("lda", dict(k=k, max_iter=max_iter, min_df=min_df, max_df=max_df, max_features=max_features,
                                   ngram_range=list(ngram_range), seed=seed, n_keywords=n_keywords,
                                   min_strength=min_strength, learning_method=learning_method),
                       k, dom, strength, "Topic probability (LDA θ)", kws, doc_topic=norm,
                       topic_vectors=comp, metrics=metrics)


def fit_nmf(texts, k: int, max_iter: int = 400, min_df=2, max_df: float = 0.95, max_features: int = 5000,
            ngram_range=(1, 1), seed: int = 42, n_keywords: int = 10, alpha_W: float = 0.0,
            alpha_H: float | str = "same", l1_ratio: float = 0.0, min_strength: float = 0.0) -> TopicResult:
    vec, X, min_df, max_df = _fit_vectorizer("tfidf", texts, min_df, max_df, max_features, ngram_range)
    vocab = vec.get_feature_names_out()
    nmf = NMF(n_components=k, max_iter=max_iter, random_state=seed, init="nndsvda",
              alpha_W=alpha_W, alpha_H=alpha_H, l1_ratio=l1_ratio)
    W = nmf.fit_transform(X)
    kws, idx = _top_terms(nmf.components_, vocab, n_keywords)
    dom, strength, norm = _assign(W, min_strength)
    metrics = {"coherence_npmi": ev.coherence(idx, X, "npmi"), "coherence_umass": ev.coherence(idx, X, "umass"),
               "diversity": ev.diversity([[w for w, _ in t] for t in kws]),
               "reconstruction_error": float(nmf.reconstruction_err_),
               "pct_unassigned": float(100 * (dom == UNASSIGNED).mean())}
    return TopicResult("nmf", dict(k=k, max_iter=max_iter, min_df=min_df, max_df=max_df, max_features=max_features,
                                   ngram_range=list(ngram_range), seed=seed, n_keywords=n_keywords,
                                   alpha_W=alpha_W, alpha_H=alpha_H, l1_ratio=l1_ratio, min_strength=min_strength),
                       k, dom, strength, "Normalised NMF weight", kws, doc_topic=norm,
                       topic_vectors=normalize(nmf.components_), metrics=metrics)


# ------------------------------------------------------------- semantic
def local_embeddings(texts, n_components: int = 100, seed: int = 42) -> np.ndarray:
    """LSA embeddings (TF-IDF -> truncated SVD, L2-normalised). Runs fully locally."""
    vec = TfidfVectorizer(min_df=1, max_df=0.95, ngram_range=(1, 2), sublinear_tf=True,
                          token_pattern=r"(?u)\b[^\W\d_][^\W\d_]+\b")
    X = vec.fit_transform(texts)
    n_comp = max(2, min(n_components, X.shape[1] - 1, X.shape[0] - 1))
    Z = TruncatedSVD(n_components=n_comp, random_state=seed).fit_transform(X)
    return normalize(Z)


def reduce(emb: np.ndarray, method: str, n_components: int, seed: int = 42) -> np.ndarray:
    if method == "none" or emb.shape[1] <= n_components:
        return emb
    n_components = min(n_components, emb.shape[0] - 1)
    if method == "pca":
        return normalize(PCA(n_components=n_components, random_state=seed).fit_transform(emb))
    if method == "svd":
        return normalize(TruncatedSVD(n_components=n_components, random_state=seed).fit_transform(emb))
    raise ValueError(method)


def project_2d(emb: np.ndarray, method: str = "pca", seed: int = 42) -> np.ndarray:
    if emb.shape[0] < 3:
        return np.zeros((emb.shape[0], 2))
    if method == "tsne":
        from sklearn.manifold import TSNE
        perp = max(2, min(30, (emb.shape[0] - 1) // 3))
        return TSNE(n_components=2, random_state=seed, perplexity=perp, init="pca", metric="cosine").fit_transform(emb)
    return PCA(n_components=2, random_state=seed).fit_transform(emb)


def c_tf_idf(texts, labels, k: int, n_keywords: int, ngram_range=(1, 1)):
    """Class-based TF-IDF keywords per cluster (as in BERTopic)."""
    docs = pd.Series(list(texts))
    lab = np.asarray(labels)
    joined = [" ".join(docs[lab == t]) for t in range(k)]
    vec = CountVectorizer(ngram_range=tuple(ngram_range), token_pattern=r"(?u)\b[^\W\d_][^\W\d_]+\b")
    try:
        C = vec.fit_transform(joined).toarray().astype(float)
    except ValueError:
        return [[] for _ in range(k)], np.zeros((k, 1))
    vocab = vec.get_feature_names_out()
    tf = C / np.clip(C.sum(axis=1, keepdims=True), 1, None)
    avg = C.sum() / max(k, 1)
    idf = np.log(1 + avg / np.clip(C.sum(axis=0), 1, None))
    M = tf * idf
    kws, _ = _top_terms(M, vocab, n_keywords)
    return kws, M


def fit_semantic(texts, embeddings: np.ndarray | None, k: int = 8, algorithm: str = "kmeans",
                 reducer: str = "none", n_components: int = 50, min_cluster_size: int = 10,
                 seed: int = 42, n_keywords: int = 10, min_strength: float = 0.0,
                 embedding_source: str = "local", ngram_range=(1, 1)) -> TopicResult:
    from sklearn.cluster import AgglomerativeClustering, KMeans
    emb = embeddings if embeddings is not None else local_embeddings(texts, seed=seed)
    Z = reduce(emb, reducer, n_components, seed)
    # Empty documents give zero vectors; nudge them so cosine metrics are defined.
    zero = ~np.any(Z, axis=1)
    if zero.any():
        Z = Z.copy()
        Z[zero] = 1e-6
    strength_label = "Cosine similarity to topic centroid"
    if algorithm == "kmeans":
        k = max(2, min(k, len(texts) - 1))
        labels = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(Z)
    elif algorithm == "agglomerative":
        k = max(2, min(k, len(texts) - 1))
        labels = AgglomerativeClustering(n_clusters=k, metric="cosine", linkage="average").fit_predict(Z)
    elif algorithm == "hdbscan":
        from sklearn.cluster import HDBSCAN
        h = HDBSCAN(min_cluster_size=max(2, min_cluster_size), metric="euclidean", copy=True)
        labels = h.fit_predict(Z)
        k = int(labels.max() + 1) if labels.max() >= 0 else 0
        strength_label = "HDBSCAN membership probability"
    else:
        raise ValueError(algorithm)
    if k == 0:
        cent = np.zeros((0, Z.shape[1]))
    else:
        cent = normalize(np.vstack([Z[labels == t].mean(axis=0) if (labels == t).any() else np.zeros(Z.shape[1])
                                    for t in range(k)]))
    sims = normalize(Z) @ cent.T if k else np.zeros((len(Z), 0))
    if algorithm == "hdbscan":
        strength = h.probabilities_
    else:
        strength = sims[np.arange(len(Z)), np.clip(labels, 0, None)] if k else np.zeros(len(Z))
    labels = np.where((labels >= 0) & (strength < min_strength), UNASSIGNED, labels)
    kws, M = c_tf_idf(texts, labels, k, n_keywords, ngram_range)
    vec = CountVectorizer(vocabulary=sorted({w for t in kws for w, _ in t}) or None,
                          ngram_range=tuple(ngram_range), token_pattern=r"(?u)\b[^\W\d_][^\W\d_]+\b")
    metrics = {"silhouette": ev.silhouette(Z, labels), "diversity": ev.diversity([[w for w, _ in t] for t in kws]),
               "pct_unassigned": float(100 * (labels == UNASSIGNED).mean())}
    try:
        X = vec.fit_transform(texts)
        vocab_index = {w: i for i, w in enumerate(vec.get_feature_names_out())}
        idx = [[vocab_index[w] for w, _ in t if w in vocab_index] for t in kws]
        metrics["coherence_npmi"] = ev.coherence(idx, X, "npmi")
    except ValueError:
        metrics["coherence_npmi"] = float("nan")
    # Soft weights from centroid similarities (for multi-topic), clipped at 0.
    doc_topic = np.clip(sims, 0, None) if k else None
    return TopicResult("semantic", dict(k=k, algorithm=algorithm, reducer=reducer, n_components=n_components,
                                        min_cluster_size=min_cluster_size, seed=seed, n_keywords=n_keywords,
                                        min_strength=min_strength, embedding_source=embedding_source),
                       k, labels, np.asarray(strength, dtype=float), strength_label, kws, doc_topic=doc_topic,
                       topic_vectors=cent, embeddings=Z, metrics=metrics)


# ------------------------------------------------------------- LLM themes
THEME_SCHEMA_HINT = ('[{"name": "Short theme name", "description": "one sentence", '
                     '"subthemes": ["...", "..."]}]')


def discover_themes_llm(session, texts: list[str], model: str, n_themes: int = 8,
                        sample_size: int = 150, seed: int = 42) -> list[dict]:
    """Cortex AI_COMPLETE theme discovery on a random sample (LLM-based, not statistical)."""
    from .snowflake_backend import complete_one
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(texts), size=min(sample_size, len(texts)), replace=False)
    sample = "\n".join(f"<response>{sanitize_for_prompt(texts[i], 300)}</response>" for i in idx)
    prompt = (f"You are a qualitative research analyst. {DATA_GUARD}\n"
              f"Identify up to {n_themes} distinct, non-overlapping themes in the responses below. "
              "Theme names must be 1-4 words, in English, without personal names. For each theme give a "
              f"one-sentence description and 2-4 subthemes. Return ONLY JSON in this form: {THEME_SCHEMA_HINT}\n"
              + sample)
    raw = complete_one(session, model, prompt, temperature=0)
    m = re.search(r"\[.*\]", raw, re.S)
    try:
        themes = json.loads(m.group(0)) if m else []
    except Exception:
        themes = []
    out = []
    for t in themes:
        name = re.sub(r"[^\w\s&/-]", "", str(t.get("name", ""))).strip()[:50]
        if name:
            out.append({"name": name, "description": str(t.get("description", ""))[:300],
                        "subthemes": [str(s)[:60] for s in t.get("subthemes", [])][:6]})
    return out[:n_themes]


def assign_themes_llm(session, ids, texts, themes: list[str], progress=None) -> TopicResult:
    """Multi-label theme assignment with Cortex AI_CLASSIFY."""
    from .snowflake_backend import ai_classify
    res = ai_classify(session, ids, texts, themes + ["Other"], multi=True, progress=progress)
    lab_map = dict(zip(res["id"], res["labels"]))
    k = len(themes)
    doc_topic = np.zeros((len(ids), k))
    for i, _id in enumerate(ids):
        for lab in lab_map.get(_id, []) or []:
            if lab in themes:
                doc_topic[i, themes.index(lab)] = 1.0
    has = doc_topic.sum(axis=1) > 0
    first = np.where(has, doc_topic.argmax(axis=1), UNASSIGNED)
    kws = [[(t.lower(), 1.0)] for t in themes]
    return TopicResult("llm", {"themes": themes, "engine": "AI_CLASSIFY multi-label"}, k, first,
                       has.astype(float), "Assigned by AI_CLASSIFY (binary, no probability)", kws,
                       doc_topic=doc_topic, metrics={"pct_unassigned": float(100 * (~has).mean())},
                       names={i: t for i, t in enumerate(themes)}, version="Snowflake Cortex AI_CLASSIFY")


def generate_topic_labels_llm(session, model: str, result: TopicResult, examples: dict[int, list[str]]) -> dict:
    """Ask an LLM to name/describe statistical topics from keywords + examples."""
    from .snowflake_backend import complete_one
    lines = []
    for t, kw in enumerate(result.keywords):
        ex = " | ".join(sanitize_for_prompt(e, 160) for e in examples.get(t, [])[:3])
        lines.append(f'Topic {t}: keywords=[{", ".join(w for w, _ in kw[:10])}] examples=<response>{ex}</response>')
    prompt = (f"{DATA_GUARD}\nFor each topic, write a concise 2-4 word English name and a one-sentence "
              'description. Return ONLY JSON: [{"topic": 0, "name": "...", "description": "..."}]\n'
              + "\n".join(lines))
    raw = complete_one(session, model, prompt, temperature=0)
    m = re.search(r"\[.*\]", raw, re.S)
    try:
        items = json.loads(m.group(0)) if m else []
    except Exception:
        items = []
    return {int(i["topic"]): (str(i.get("name", ""))[:50], str(i.get("description", ""))[:300])
            for i in items if "topic" in i}


# ------------------------------------------------------------- tables
def topic_similarity(result: TopicResult) -> np.ndarray:
    V = result.topic_vectors
    if V is None or len(V) == 0:
        if result.doc_topic is None:
            return np.zeros((0, 0))
        V = normalize(result.doc_topic.T)
    V = normalize(V)
    return V @ V.T


def cooccurrence(multi: list[list[int]], k: int) -> np.ndarray:
    M = np.zeros((k, k), dtype=int)
    for labs in multi:
        for a in labs:
            for b in labs:
                if a != b:
                    M[a, b] += 1
    return M
