"""Data validation and quality assessment."""
from __future__ import annotations

import pandas as pd

from .config import LANG_COL, TEXT_COL
from .privacy import pii_summary
from .utils import detect_languages, word_count

PLACEHOLDERS = {"", "n/a", "na", "none", "null", "nan", "-", ".", "no comment", "sin comentarios"}


def is_valid_text(s: pd.Series) -> pd.Series:
    clean = s.fillna("").astype(str).str.strip().str.lower()
    return ~clean.isin(PLACEHOLDERS)


def quality_report(corpus: pd.DataFrame, detect_lang: bool = True) -> dict:
    texts = corpus[TEXT_COL].fillna("").astype(str)
    valid = is_valid_text(texts)
    vt = texts[valid]
    dup_mask = vt.str.lower().str.strip().duplicated(keep="first")
    wc = vt.map(word_count)
    if detect_lang:
        langs = corpus[LANG_COL] if LANG_COL in corpus else detect_languages(texts)
        lang_dist = langs[valid].value_counts().to_dict()
    else:
        lang_dist = {}
    pii = pii_summary(vt)
    return {
        "total": int(len(texts)),
        "valid": int(valid.sum()),
        "missing": int((~valid).sum()),
        "duplicates": int(dup_mask.sum()),
        "avg_words": float(wc.mean()) if len(wc) else 0.0,
        "avg_chars": float(vt.str.len().mean()) if len(vt) else 0.0,
        "languages": lang_dist,
        "pii": pii,
    }
