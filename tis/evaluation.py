"""Topic-model evaluation metrics and automatic topic-number search."""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from scipy import sparse

# Which metrics are valid for which algorithm (others are not computed).
APPLICABLE = {
    "lda": ["coherence_npmi", "coherence_umass", "diversity", "perplexity", "stability"],
    "nmf": ["coherence_npmi", "coherence_umass", "diversity", "reconstruction_error", "stability"],
    "semantic": ["coherence_npmi", "diversity", "silhouette", "pct_unassigned", "stability"],
}
HIGHER_IS_BETTER = {"coherence_npmi": True, "coherence_umass": True, "diversity": True, "silhouette": True,
                    "stability": True, "perplexity": False, "reconstruction_error": False,
                    "pct_unassigned": False}
# Metrics used in the recommendation composite. Perplexity and reconstruction
# error improve almost monotonically with k, so they would always favour the
# largest k; they are displayed but not used to recommend.
COMPOSITE = {"coherence_npmi": 0.4, "diversity": 0.25, "silhouette": 0.2, "stability": 0.15}


def _binary_doc_term(X) -> sparse.csc_matrix:
    B = sparse.csc_matrix(X, dtype=bool).astype(np.int32)
    return B


def coherence(top_terms: list[list[int]], X, measure: str = "npmi", eps: float = 1e-12) -> float:
    """Document co-occurrence coherence over top-term indices.

    npmi in [-1, 1] (higher better); umass <= 0 (closer to 0 better)."""
    B = _binary_doc_term(X)
    n_docs = B.shape[0]
    df = np.asarray(B.sum(axis=0)).ravel()
    scores = []
    for terms in top_terms:
        terms = [t for t in terms if df[t] > 0]
        pair_scores = []
        for i, j in itertools.combinations(range(len(terms)), 2):
            a, b = terms[i], terms[j]
            co = int(B[:, a].multiply(B[:, b]).sum())
            if measure == "umass":
                # ordered by frequency rank: log((D(wi,wj)+1)/D(wj))
                pair_scores.append(np.log((co + 1) / df[b]))
            else:
                p_ab = co / n_docs
                p_a, p_b = df[a] / n_docs, df[b] / n_docs
                if p_ab <= 0:
                    pair_scores.append(-1.0)
                else:
                    pmi = np.log(p_ab / (p_a * p_b))
                    pair_scores.append(pmi / (-np.log(p_ab) + eps))
        if pair_scores:
            scores.append(float(np.mean(pair_scores)))
    return float(np.mean(scores)) if scores else float("nan")


def diversity(top_words: list[list[str]]) -> float:
    allw = [w for t in top_words for w in t]
    return len(set(allw)) / len(allw) if allw else float("nan")


def stability(runs_top_words: list[list[list[str]]]) -> float:
    """Mean best-match Jaccard similarity of topics across runs with different seeds."""
    if len(runs_top_words) < 2:
        return float("nan")
    sims = []
    base = runs_top_words[0]
    for other in runs_top_words[1:]:
        for t in base:
            s = set(t)
            sims.append(max((len(s & set(o)) / len(s | set(o)) if s | set(o) else 0) for o in other))
    return float(np.mean(sims)) if sims else float("nan")


def silhouette(emb: np.ndarray, labels: np.ndarray, max_n: int = 3000, seed: int = 0) -> float:
    from sklearn.metrics import silhouette_score
    mask = labels >= 0
    if mask.sum() < 3 or len(set(labels[mask])) < 2:
        return float("nan")
    idx = np.where(mask)[0]
    if len(idx) > max_n:
        idx = np.random.default_rng(seed).choice(idx, max_n, replace=False)
    return float(silhouette_score(emb[idx], labels[idx], metric="cosine"))


def evaluate_range(method: str, texts: list[str], ks: list[int], params: dict,
                   embeddings: np.ndarray | None = None, n_seeds: int = 2, progress=None) -> pd.DataFrame:
    """Fit candidate models for each k and compute applicable metrics."""
    from . import topics as tm
    rows = []
    for i, k in enumerate(ks):
        runs = []
        res = None
        for s in range(n_seeds):
            p = {**params, "seed": params.get("seed", 42) + s}
            if method == "lda":
                r = tm.fit_lda(texts, k, **p)
            elif method == "nmf":
                r = tm.fit_nmf(texts, k, **p)
            else:
                r = tm.fit_semantic(texts, embeddings, k=k, **p)
            runs.append([[w for w, _ in kw] for kw in r.keywords])
            if res is None:
                res = r
        row = {"k": k, **{m: v for m, v in res.metrics.items() if m in APPLICABLE[method]}}
        if "stability" in APPLICABLE[method] and n_seeds > 1:
            row["stability"] = stability(runs)
        row["n_topics_found"] = res.n_topics
        rows.append(row)
        if progress:
            progress((i + 1) / len(ks))
    return pd.DataFrame(rows)


def recommend(evals: pd.DataFrame) -> tuple[int | None, pd.Series]:
    """Weighted z-score composite of applicable, non-monotonic metrics."""
    if evals.empty:
        return None, pd.Series(dtype=float)
    score = pd.Series(0.0, index=evals.index)
    used = 0.0
    for m, w in COMPOSITE.items():
        if m in evals and evals[m].notna().sum() > 1 and evals[m].std() > 0:
            z = (evals[m] - evals[m].mean()) / evals[m].std()
            score += w * (z if HIGHER_IS_BETTER[m] else -z)
            used += w
    if used == 0:
        return int(evals["k"].iloc[0]), score
    best = int(evals.loc[score.idxmax(), "k"])
    return best, score / used
