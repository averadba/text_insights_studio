"""Exploratory text statistics: word / n-gram frequencies, lengths, keyword search."""
from __future__ import annotations

import re
from collections import Counter

import pandas as pd

from .utils import get_stopwords, ngrams, tokenize


def token_lists(texts, stopwords: set[str] | None = None, min_len: int = 2) -> list[list[str]]:
    stop = stopwords or set()
    return [[t for t in tokenize(x) if t not in stop and len(t) >= min_len] for x in texts]


def ngram_frequencies(tok_lists: list[list[str]], n: int = 1, top: int = 30, min_freq: int = 1) -> pd.DataFrame:
    c: Counter = Counter()
    doc_c: Counter = Counter()
    for toks in tok_lists:
        grams = toks if n == 1 else ngrams(toks, n)
        c.update(grams)
        doc_c.update(set(grams))
    rows = [(g, f, doc_c[g]) for g, f in c.most_common() if f >= min_freq][:top]
    return pd.DataFrame(rows, columns=["term", "frequency", "documents"])


def corpus_stats(texts) -> dict:
    toks = [tokenize(t) for t in texts]
    total = sum(len(t) for t in toks)
    vocab = {w for t in toks for w in t}
    return {"responses": len(toks), "total_words": total, "unique_words": len(vocab),
            "avg_words": total / len(toks) if toks else 0.0}


def phrase_frequency(texts, phrases: list[str]) -> pd.DataFrame:
    rows = []
    low = [str(t).lower() for t in texts]
    for p in phrases:
        p = p.strip().lower()
        if not p:
            continue
        pat = re.compile(r"(?<!\w)" + re.escape(p) + r"(?!\w)")
        counts = [len(pat.findall(t)) for t in low]
        rows.append({"phrase": p, "occurrences": sum(counts), "responses": sum(1 for x in counts if x)})
    return pd.DataFrame(rows)


def find_responses(texts: pd.Series, term: str) -> pd.Series:
    """Boolean mask of responses containing a word/phrase (case-insensitive, whole-word)."""
    if not term:
        return pd.Series(False, index=texts.index)
    pat = r"(?<!\w)" + re.escape(term.lower()) + r"(?!\w)"
    return texts.fillna("").str.lower().str.contains(pat, regex=True)


def default_stopwords(custom: list[str] | None = None) -> set[str]:
    return get_stopwords("en+es", custom, keep_negations=False)
