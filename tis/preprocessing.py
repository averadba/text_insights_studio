"""Configurable text preprocessing with separate pipelines for sentiment and topics.

Rationale
---------
* Sentiment input keeps case, punctuation ("!"), emojis and negations because
  lexicon and LLM methods use them as signal (e.g. VADER boosts "GREAT!!").
* Topic input is aggressively normalised so that the vocabulary reflects content.
"""
from __future__ import annotations

import html
import re
from dataclasses import asdict, dataclass, field
from functools import lru_cache

import pandas as pd

from .privacy import mask_pii
from .utils import get_stopwords, tokenize

URL_RE = re.compile(r"\bhttps?://\S+|\bwww\.\S+", re.I)
HTML_RE = re.compile(r"<[^>]+>")
NUM_RE = re.compile(r"\b\d+(?:[.,]\d+)?\b")
# Keep letters (incl. accents), digits, whitespace, apostrophes and emoji ranges.
SPECIAL_RE = re.compile(r"[^\w\s'’.,!?¡¿\U0001F300-\U0001FAFF\u2600-\u27BF-]", re.UNICODE)
PUNCT_RE = re.compile(r"[^\w\s\U0001F300-\U0001FAFF\u2600-\u27BF]", re.UNICODE)


@dataclass
class PreprocessConfig:
    lowercase: bool = False
    remove_punctuation: bool = False
    remove_special: bool = False
    remove_urls: bool = True
    remove_html: bool = True
    remove_stopwords: bool = False
    remove_numbers: bool = False
    lemmatize: bool = False
    stem: bool = False
    language: str = "en+es"
    custom_stopwords: list[str] = field(default_factory=list)
    mask_pii: bool = False
    keep_negations: bool = True
    # Corpus-level options
    drop_duplicates: bool = False
    min_words: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


def sentiment_defaults() -> PreprocessConfig:
    return PreprocessConfig()


def topic_defaults() -> PreprocessConfig:
    return PreprocessConfig(lowercase=True, remove_punctuation=True, remove_special=True,
                            remove_stopwords=True, remove_numbers=True, keep_negations=False, min_words=0)


@lru_cache(maxsize=4)
def _stemmer(lang: str):
    from nltk.stem.snowball import SnowballStemmer
    return SnowballStemmer("spanish" if lang == "es" else "english")


@lru_cache(maxsize=1)
def get_lemmatizer():
    """Return a WordNet lemmatizer, downloading the corpus once if needed.

    Returns ``None`` when the corpus is unavailable (e.g. no network)."""
    try:
        import nltk
        from nltk.stem import WordNetLemmatizer
        try:
            nltk.data.find("corpora/wordnet.zip")
        except LookupError:
            try:
                nltk.data.find("corpora/wordnet")
            except LookupError:
                nltk.download("wordnet", quiet=True)
                nltk.download("omw-1.4", quiet=True)
        lem = WordNetLemmatizer()
        lem.lemmatize("tests")  # raises if corpus still missing
        return lem
    except Exception:
        return None


def _is_spanish_token(tok: str) -> bool:
    return bool(re.search(r"[áéíóúñü]", tok))


def preprocess_text(text: str, cfg: PreprocessConfig, lang_hint: str | None = None) -> str:
    if not isinstance(text, str):
        return ""
    t = text
    if cfg.remove_html:
        t = html.unescape(HTML_RE.sub(" ", t))
    if cfg.remove_urls:
        t = URL_RE.sub(" ", t)
    if cfg.mask_pii:
        t = mask_pii(t)
    if cfg.remove_numbers:
        t = NUM_RE.sub(" ", t)
    if cfg.remove_special:
        t = SPECIAL_RE.sub(" ", t)
    if cfg.remove_punctuation:
        # Protect PII mask tokens like [EMAIL] by turning them into words.
        t = re.sub(r"\[([A-Z_]+)\]", r" \1 ", t)
        t = PUNCT_RE.sub(" ", t).replace("_", " ")
    if cfg.lowercase:
        t = t.lower()
    needs_tokens = cfg.remove_stopwords or cfg.stem or cfg.lemmatize
    if needs_tokens:
        stop = get_stopwords(cfg.language, cfg.custom_stopwords, cfg.keep_negations) \
            if cfg.remove_stopwords else set()
        toks = tokenize(t) if cfg.remove_punctuation else t.split()
        out = []
        lem = get_lemmatizer() if cfg.lemmatize else None
        for tok in toks:
            low = tok.lower().strip(".,!?¡¿")
            if low in stop:
                continue
            w = tok
            is_es = lang_hint == "es" or _is_spanish_token(low)
            if lem is not None and not is_es:
                w = lem.lemmatize(w)
            if cfg.stem or (cfg.lemmatize and is_es):
                # WordNet is English-only; Spanish falls back to Snowball stemming.
                w = _stemmer("es" if is_es else "en").stem(w)
            out.append(w)
        t = " ".join(out)
    return re.sub(r"\s+", " ", t).strip()


def apply_pipeline(corpus: pd.DataFrame, text_col: str, cfg: PreprocessConfig,
                   lang_col: str | None = None) -> pd.Series:
    if lang_col and lang_col in corpus.columns:
        return pd.Series([preprocess_text(t, cfg, l) for t, l in zip(corpus[text_col], corpus[lang_col])],
                         index=corpus.index)
    return corpus[text_col].map(lambda x: preprocess_text(x, cfg))


def corpus_mask(processed: pd.Series, cfg: PreprocessConfig) -> pd.Series:
    """Boolean mask of rows kept after duplicate and min-word filtering."""
    keep = processed.fillna("").str.strip().ne("")
    if cfg.min_words > 0:
        keep &= processed.fillna("").str.split().str.len().fillna(0) >= cfg.min_words
    if cfg.drop_duplicates:
        keep &= ~processed.str.lower().duplicated(keep="first")
    return keep
