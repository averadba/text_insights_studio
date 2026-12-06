"""Aspect-based sentiment analysis (ABSA).

Local engine: clause segmentation + keyword aspect lexicon + VADER(EN/ES) per clause.
Cortex engine: AI_SENTIMENT with user/AI-defined categories (Snowflake-native ABSA).
"""
from __future__ import annotations

import json
import re
from collections import Counter

import numpy as np
import pandas as pd

from .config import SENTIMENT_LABELS
from .privacy import DATA_GUARD, sanitize_for_prompt
from .sentiment import _vader, classify, vader_score
from .utils import get_stopwords, tokenize

DEFAULT_ASPECTS: dict[str, list[str]] = {
    "Leadership": ["manager", "supervisor", "leadership", "leaders", "boss", "director", "management",
                   "jefe", "supervisor", "dirección", "directivos", "liderazgo", "mentor"],
    "Workload": ["workload", "overtime", "understaffed", "burnout", "deadlines", "hours", "pace",
                 "carga", "horas extra", "agotadora", "personal"],
    "Compensation": ["salary", "pay", "compensation", "bonus", "benefits", "raise", "raises",
                     "salario", "sueldo", "aumentos", "beneficios", "pago"],
    "Career growth": ["career", "promotion", "promotions", "growth", "learn", "training", "path",
                      "carrera", "ascenso", "crecimiento", "capacitación"],
    "Culture": ["colleagues", "team", "culture", "trust", "respected", "included", "compañeros",
                "equipo", "ambiente", "cultura", "valorado"],
    "Remote work": ["remote", "hybrid", "office", "home", "commute", "remoto", "oficina", "casa"],
    "Customer service": ["support", "agent", "service", "hold", "help", "soporte", "atención"],
    "Delivery": ["delivery", "shipping", "package", "arrived", "order", "envío", "entrega", "paquete"],
    "Price": ["price", "expensive", "value", "fees", "cost", "precio", "caro", "costo"],
    "Quality": ["quality", "broke", "durable", "calidad"],
    "Product features": ["battery", "camera", "screen", "display", "performance", "app", "website",
                         "batería", "cámara", "pantalla"],
    "Training": ["instructor", "trainer", "course", "content", "material", "exercises", "session"],
}

CLAUSE_SPLIT = re.compile(r"(?:[.;!?]+\s*|,?\s+\b(?:but|however|although|though|while|whereas|yet|"
                          r"pero|aunque|sin embargo|mientras)\b\s*|"
                          r",?\s+(?:and|y)\s+(?=(?:the|my|our|their|his|her|el|la|los|las|mi|mis|nuestro|nuestra)\b))",
                          re.I)


def split_clauses(text: str) -> list[str]:
    parts = [p.strip(" ,") for p in CLAUSE_SPLIT.split(text or "")]
    return [p for p in parts if len(p) > 2]


def _match(clause: str, keywords: list[str]) -> bool:
    low = clause.lower()
    return any(re.search(r"(?<!\w)" + re.escape(k.lower()) + r"(?!\w)", low) for k in keywords)


def local_absa(ids, texts, aspects: dict[str, list[str]], thresholds: dict | None = None) -> pd.DataFrame:
    an = _vader(True)
    rows = []
    for _id, text in zip(ids, texts):
        for clause in split_clauses(text):
            for aspect, kws in aspects.items():
                if kws and _match(clause, kws):
                    s = vader_score(an, clause)
                    rows.append({"id": _id, "aspect": aspect, "score": s,
                                 "sentiment": classify(s, thresholds), "evidence": clause,
                                 "engine": "Local lexicon (VADER EN/ES per clause)"})
    return pd.DataFrame(rows, columns=["id", "aspect", "score", "sentiment", "evidence", "engine"])


def suggest_aspects_local(texts, n: int = 15) -> list[str]:
    """Frequent content words as aspect candidates (user should curate)."""
    stop = get_stopwords("en+es", keep_negations=False)
    c = Counter(t for txt in texts for t in tokenize(txt) if t not in stop and len(t) > 3)
    return [w for w, _ in c.most_common(n)]


CORTEX_MAP = {"positive": ("Positive", 0.5), "negative": ("Negative", -0.5), "neutral": ("Neutral", 0.0),
              "mixed": ("Mixed", 0.0)}


def cortex_absa(session, ids, texts, aspect_names: list[str], progress=None) -> pd.DataFrame:
    from .snowflake_backend import ai_sentiment
    if len(aspect_names) > 10:
        raise ValueError("AI_SENTIMENT supports at most 10 aspects per call; consolidate first.")
    res = ai_sentiment(session, ids, texts, aspects=aspect_names, progress=progress)
    text_map = dict(zip(ids, texts))
    rows = []
    for _id, asp in zip(res["id"], res["aspects"]):
        for name, cat in (asp or {}).items():
            cat = str(cat).lower()
            if cat in CORTEX_MAP:  # 'unknown' = aspect not mentioned
                label, score = CORTEX_MAP[cat]
                rows.append({"id": _id, "aspect": name, "score": score, "sentiment": label,
                             "evidence": text_map.get(_id, "")[:300],
                             "engine": "Snowflake Cortex AI_SENTIMENT (categorical; score mapped)"})
    return pd.DataFrame(rows, columns=["id", "aspect", "score", "sentiment", "evidence", "engine"])


def discover_aspects_cortex(session, texts, model: str, n: int = 8) -> list[str]:
    from .snowflake_backend import complete_one
    sample = "\n".join(f"<response>{sanitize_for_prompt(t, 300)}</response>" for t in texts[:80])
    prompt = (f"{DATA_GUARD}\nIdentify the {n} most frequently discussed aspects/subjects in these "
              "responses (e.g. 'Compensation', 'Leadership'). Use short Title Case English names of 1-3 "
              "words. Return ONLY a JSON array of strings.\n" + sample)
    raw = complete_one(session, model, prompt, temperature=0)
    m = re.search(r"\[.*\]", raw, re.S)
    try:
        names = json.loads(m.group(0)) if m else []
    except Exception:
        names = []
    clean = [re.sub(r"[^\w\s&/-]", "", str(x)).strip()[:40] for x in names]
    return [c for c in clean if c][:n]


def apply_consolidation(absa: pd.DataFrame, mapping: dict[str, str]) -> pd.DataFrame:
    out = absa.copy()
    out["aspect"] = out["aspect"].map(lambda a: mapping.get(a, a) or a)
    return out[out["aspect"].str.lower() != "(drop)"]


def aspect_matrix(absa: pd.DataFrame) -> pd.DataFrame:
    """Aspect x sentiment counts plus mean score."""
    if absa.empty:
        return pd.DataFrame()
    piv = absa.pivot_table(index="aspect", columns="sentiment", values="id", aggfunc="count", fill_value=0)
    cols = [c for c in SENTIMENT_LABELS + ["Mixed"] if c in piv.columns]
    piv = piv[cols]
    piv["Mentions"] = piv.sum(axis=1)
    piv["Avg score"] = absa.groupby("aspect")["score"].mean()
    return piv.sort_values("Mentions", ascending=False)


def response_aspect_matrix(absa: pd.DataFrame) -> pd.DataFrame:
    """Response x aspect mean score (NaN = not mentioned)."""
    if absa.empty:
        return pd.DataFrame()
    return absa.pivot_table(index="id", columns="aspect", values="score", aggfunc=np.mean)
