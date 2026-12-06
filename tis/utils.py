"""Shared helpers: tokenisation, stopwords, language detection, misc."""
from __future__ import annotations

import re
import unicodedata
from datetime import datetime, timezone
from functools import lru_cache
from typing import Iterable

import pandas as pd

# ---------------------------------------------------------------- stopwords
# English list adapted from scikit-learn's ENGLISH_STOP_WORDS (kept in code so
# the app has no runtime corpus download). Spanish list is a standard set.
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

SPANISH_STOP_WORDS = frozenset("""
a al algo algunas algunos ante antes como con contra cual cuales cuando de del
desde donde durante e el ella ellas ellos en entre era erais eran eras eres es
esa esas ese eso esos esta estaba estabais estaban estabas estad estada estadas
estado estados estamos estando estar estaremos estará estarán estarás estaré
estaréis estaría estaríais estaríamos estarían estarías estas este estemos esto
estos estoy estuve estuvo está estáis están fue fueron fui fuimos ha habéis
haber había habían hace hacen hacer han has hasta hay he hemos la las le les lo
los me mi mis mucho muchos muy más nos nosotros o os otra otras otro otros para
pero poco por porque que quien quienes qué se sea sean ser será si sido siendo
sobre sois somos son soy su sus también te tengo tiene tienen todo todos tu tus
tú un una uno unos usted ustedes vosotros y ya yo él éramos esta están cada así
""".split())

# Negations / intensity-shifting words that must never be removed for sentiment.
NEGATIONS = frozenset("""
no not nor never neither none nobody nothing nowhere without cannot cant can't
don't doesn't didn't isn't wasn't aren't weren't won't wouldn't shouldn't
couldn't hasn't haven't hadn't ain't
nunca jamás jamas ni ningún ningun ninguna ninguno nada nadie tampoco sin
""".split())

TOKEN_RE = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)?", re.UNICODE)


def get_stopwords(language: str = "en+es", custom: Iterable[str] | None = None,
                  keep_negations: bool = True) -> set[str]:
    """Return a stopword set for 'en', 'es' or 'en+es'."""
    words: set[str] = set()
    if "en" in language:
        words |= set(ENGLISH_STOP_WORDS)
    if "es" in language:
        words |= set(SPANISH_STOP_WORDS)
    if custom:
        words |= {w.strip().lower() for w in custom if w and w.strip()}
    if keep_negations:
        words -= NEGATIONS
    return words


def tokenize(text: str) -> list[str]:
    """Unicode-aware word tokenizer that keeps accents (á, ñ, ü...)."""
    if not isinstance(text, str):
        return []
    return TOKEN_RE.findall(text.lower())


def word_count(text: str) -> int:
    return len(text.split()) if isinstance(text, str) else 0


def strip_accents(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))


# ---------------------------------------------------------- language detect
@lru_cache(maxsize=1)
def _langdetect():
    try:
        from langdetect import DetectorFactory, detect_langs
        DetectorFactory.seed = 0  # deterministic results
        return detect_langs
    except Exception:  # pragma: no cover - optional dependency
        return None


_ES_HINTS = {"el", "la", "los", "las", "que", "muy", "pero", "con", "es", "una", "por", "para", "mi", "y"}
_EN_HINTS = {"the", "and", "is", "are", "very", "but", "with", "my", "to", "of", "for", "it", "was"}


def detect_language(text: str) -> str:
    """Return ISO 639-1 language code, 'unknown' for short/empty text."""
    if not isinstance(text, str) or len(text.strip()) < 3:
        return "unknown"
    toks = set(tokenize(text))
    detector = _langdetect()
    if detector is not None and len(text) >= 20:
        try:
            best = detector(text)[0]
            if best.prob >= 0.70:
                return best.lang
        except Exception:
            pass
    # Fallback heuristic (short texts are unreliable for langdetect).
    es, en = len(toks & _ES_HINTS), len(toks & _EN_HINTS)
    if es == en == 0:
        return "unknown"
    return "es" if es > en else "en"


def _heuristic(toks: set[str]) -> str | None:
    es, en = len(toks & _ES_HINTS), len(toks & _EN_HINTS)
    if es == en:
        return None
    if max(es, en) >= 2 and min(es, en) == 0 or max(es, en) >= 2 * max(1, min(es, en)):
        return "es" if es > en else "en"
    return None


FAST_THRESHOLD = 3000  # above this many unique texts, use the fast hybrid detector


def detect_languages(texts: pd.Series, fast: bool | None = None) -> pd.Series:
    """Detect languages for a series (deduplicated).

    Fast mode (automatic for large inputs): a function-word heuristic decides
    clear English/Spanish texts and langdetect handles the rest."""
    s = texts.fillna("").astype(str)
    uniq = pd.unique(s)
    if fast is None:
        fast = len(uniq) > FAST_THRESHOLD
    out = {}
    for t in uniq:
        lang = None
        if fast and len(t.strip()) >= 3:
            lang = _heuristic(set(tokenize(t)))
        out[t] = lang or detect_language(t)
    return s.map(out)


# ----------------------------------------------------------------- misc
def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def estimate_tokens(text: str) -> int:
    """Rough token estimate (~4 characters per token). Labelled as an estimate."""
    return max(1, len(text) // 4) if isinstance(text, str) else 0


def safe_identifier(name: str) -> bool:
    """Only allow plain or quoted-safe Snowflake identifiers (prevents injection)."""
    return bool(re.fullmatch(r'[A-Za-z_][A-Za-z0-9_$]{0,254}', name or ""))


def ngrams(tokens: list[str], n: int) -> list[str]:
    return [" ".join(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]
