"""Optional Snowflake Cortex backend.

Activated only when ``[connections.snowflake]`` exists in Streamlit secrets.
All text is processed inside Snowflake via temporary tables (dropped at session
end). Nothing is sent to any non-Snowflake service.
"""
from __future__ import annotations

import json
import re
import uuid
from typing import Any

import numpy as np
import pandas as pd

from .utils import safe_identifier

# Sentiment labels returned by AI_SENTIMENT
AI_SENTIMENT_VALUES = ["positive", "negative", "neutral", "mixed", "unknown"]


class CortexError(RuntimeError):
    pass


# ----------------------------------------------------------- connection
def get_session(conn_name: str = "snowflake"):
    """Return a Snowpark session from st.connection, or None if not configured."""
    import streamlit as st
    try:
        if "connections" not in st.secrets or conn_name not in st.secrets["connections"]:
            return None
    except Exception:
        return None
    conn = st.connection(conn_name, type="snowflake")
    return conn.session()


def session_context(session) -> dict:
    row = session.sql("SELECT CURRENT_USER(), CURRENT_ROLE(), CURRENT_WAREHOUSE(), "
                      "CURRENT_DATABASE(), CURRENT_SCHEMA(), CURRENT_REGION()").collect()[0]
    return dict(zip(["user", "role", "warehouse", "database", "schema", "region"], list(row)))


def probe_capabilities(session, llm_models: list[str], embed_models: list[str]) -> dict:
    """Check which Cortex functions/models actually respond (one tiny call each)."""
    caps: dict[str, Any] = {"ai_sentiment": False, "ai_classify": False, "llm": [], "embed": []}
    def ok(sql: str, params=None) -> bool:
        try:
            session.sql(sql, params=params).collect()
            return True
        except Exception:
            return False
    caps["ai_sentiment"] = ok("SELECT AI_SENTIMENT('good')")
    caps["ai_classify"] = ok("SELECT AI_CLASSIFY('good pay', ['pay','team'])")
    caps["llm"] = [m for m in llm_models if ok("SELECT AI_COMPLETE(?, 'Reply OK')", [m])]
    caps["embed"] = [m for m in embed_models if ok("SELECT AI_EMBED(?, 'hello')", [m])]
    return caps


# ----------------------------------------------------------- temp table I/O
def _upload(session, df: pd.DataFrame) -> str:
    """Upload ID/TXT (and optional PROMPT) columns to a TEMPORARY table."""
    name = "TIS_TMP_" + uuid.uuid4().hex[:12].upper()
    up = df.copy()
    up.columns = [c.upper() for c in up.columns]
    session.write_pandas(up, name, auto_create_table=True, table_type="temporary",
                         overwrite=True, quote_identifiers=False)
    return name


def _drop(session, name: str) -> None:
    try:
        session.sql(f"DROP TABLE IF EXISTS {name}").collect()
    except Exception:
        pass


def _run(session, df: pd.DataFrame, select_expr: str, batch_size: int = 2000,
         progress=None) -> pd.DataFrame:
    """Run ``SELECT ID, <expr> AS OUT FROM tmp`` in batches, returning ID/OUT."""
    out = []
    n = len(df)
    for start in range(0, n, batch_size):
        chunk = df.iloc[start:start + batch_size]
        tmp = _upload(session, chunk)
        try:
            res = session.sql(f"SELECT ID, {select_expr} AS OUT FROM {tmp}").to_pandas()
        except Exception as e:
            raise CortexError(str(e)) from e
        finally:
            _drop(session, tmp)
        out.append(res)
        if progress:
            progress(min(1.0, (start + len(chunk)) / n))
    res = pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["ID", "OUT"])
    res.columns = ["id", "out"]
    return res


def _sql_str_array(values: list[str]) -> str:
    """Build a SQL array literal of validated label strings."""
    clean = []
    for v in values:
        v = str(v).strip()
        if not v:
            continue
        if not re.fullmatch(r"[\w\s&/,.()'\-áéíóúñüÁÉÍÓÚÑÜ]{1,60}", v):
            raise ValueError(f"Label contains unsupported characters: {v!r}")
        clean.append("'" + v.replace("'", "''") + "'")
    if not clean:
        raise ValueError("At least one label is required.")
    return "[" + ", ".join(clean) + "]"


def _parse_json(v) -> Any:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    if isinstance(v, (dict, list)):
        return v
    try:
        return json.loads(v)
    except Exception:
        m = re.search(r"\{.*\}|\[.*\]", str(v), re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except Exception:
                return None
    return None


# ----------------------------------------------------------- AI functions
def ai_sentiment(session, ids, texts, aspects: list[str] | None = None, progress=None) -> pd.DataFrame:
    """AI_SENTIMENT: categorical overall (+ optional aspect) sentiment."""
    df = pd.DataFrame({"id": list(ids), "txt": list(texts)})
    expr = "TO_JSON(AI_SENTIMENT(TXT))" if not aspects else \
        f"TO_JSON(AI_SENTIMENT(TXT, {_sql_str_array(aspects)}))"
    res = _run(session, df, expr, progress=progress)
    rows = []
    for _id, raw in zip(res["id"], res["out"]):
        obj = _parse_json(raw) or {}
        cats = {c.get("name"): c.get("sentiment") for c in obj.get("categories", [])}
        rows.append({"id": _id, "overall": cats.pop("overall", "unknown"), "aspects": cats})
    return pd.DataFrame(rows)


def ai_classify(session, ids, texts, labels: list[str], multi: bool = True, progress=None) -> pd.DataFrame:
    df = pd.DataFrame({"id": list(ids), "txt": list(texts)})
    mode = ", {'output_mode': 'multi'}" if multi else ""
    res = _run(session, df, f"TO_JSON(AI_CLASSIFY(TXT, {_sql_str_array(labels)}{mode}))", progress=progress)
    res["labels"] = res["out"].map(lambda r: (_parse_json(r) or {}).get("labels", []))
    return res[["id", "labels"]]


def ai_embed(session, ids, texts, model: str, progress=None) -> np.ndarray:
    if not re.fullmatch(r"[\w.\-]+", model):
        raise ValueError("Invalid model name")
    df = pd.DataFrame({"id": list(ids), "txt": [t[:8000] for t in texts]})
    res = _run(session, df, f"AI_EMBED('{model}', TXT)::ARRAY", progress=progress)
    order = {k: i for i, k in enumerate(df["id"])}
    res = res.assign(_o=res["id"].map(order)).sort_values("_o")
    return np.array([np.array(_parse_json(v), dtype=float) for v in res["out"]])


def ai_complete_batch(session, ids, prompts, model: str, schema: dict | None = None,
                      temperature: float = 0.0, progress=None) -> pd.DataFrame:
    """Row-wise AI_COMPLETE. With ``schema`` uses structured JSON output."""
    if not re.fullmatch(r"[\w.\-]+", model):
        raise ValueError("Invalid model name")
    df = pd.DataFrame({"id": list(ids), "txt": list(prompts)})
    params = f"{{'temperature': {float(temperature)}}}"
    if schema:
        fmt = json.dumps({"type": "json", "schema": schema}).replace("'", "''")
        expr = (f"TO_JSON(AI_COMPLETE(model => '{model}', prompt => TXT, model_parameters => {params}, "
                f"response_format => PARSE_JSON('{fmt}')))")
    else:
        expr = f"AI_COMPLETE(model => '{model}', prompt => TXT, model_parameters => {params})"
    res = _run(session, df, expr, batch_size=500, progress=progress)
    if schema:
        res["parsed"] = res["out"].map(_parse_json)
    return res


def complete_one(session, model: str, prompt: str, temperature: float = 0.2,
                 max_tokens: int = 4096) -> str:
    """Single AI_COMPLETE call with bind parameters."""
    row = session.sql(
        "SELECT AI_COMPLETE(model => ?, prompt => ?, model_parameters => "
        "OBJECT_CONSTRUCT('temperature', ?::FLOAT, 'max_tokens', ?::INT))",
        params=[model, prompt, temperature, max_tokens]).collect()[0][0]
    return str(row)


# ----------------------------------------------------------- table import
def list_objects(session, kind: str, database: str | None = None, schema: str | None = None) -> list[str]:
    if kind == "databases":
        rows = session.sql("SHOW TERSE DATABASES").collect()
    elif kind == "schemas":
        _check(database)
        rows = session.sql(f'SHOW TERSE SCHEMAS IN DATABASE "{database}"').collect()
    else:
        _check(database), _check(schema)
        rows = session.sql(f'SHOW TERSE OBJECTS IN SCHEMA "{database}"."{schema}"').collect()
        return [r["name"] for r in rows if str(r["kind"]).upper() in ("TABLE", "VIEW", "MATERIALIZED_VIEW",
                                                                        "DYNAMIC_TABLE", "EXTERNAL_TABLE")]
    return [r["name"] for r in rows]


def _check(name: str | None) -> None:
    if not name or '"' in name or len(name) > 255:
        raise ValueError(f"Invalid identifier: {name!r}")


def read_table(session, database: str, schema: str, table: str, limit: int) -> pd.DataFrame:
    for n in (database, schema, table):
        _check(n)
    limit = int(max(1, min(limit, 100_000)))
    # Identifiers are quoted (and validated to contain no quotes); limit is an int.
    return session.sql(f'SELECT * FROM "{database}"."{schema}"."{table}" LIMIT {limit}').to_pandas()


def persist_dataframe(session, df: pd.DataFrame, database: str, schema: str, table: str) -> int:
    """Explicitly authorised persistence of results to a permanent table."""
    for n in (database, schema, table):
        if not safe_identifier(n):
            raise ValueError(f"Invalid identifier: {n!r}")
    out = df.copy()
    out.columns = [re.sub(r"\W", "_", str(c)).upper().strip("_") or "COL" for c in out.columns]
    session.write_pandas(out, table.upper(), database=database.upper(), schema=schema.upper(),
                         auto_create_table=True, overwrite=True, quote_identifiers=False)
    return len(out)
