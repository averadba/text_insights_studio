"""Data ingestion: files, direct text, Snowflake tables, sample data."""
from __future__ import annotations

import csv
import io
import re
from typing import Literal

import pandas as pd

from .config import DATE_COL, ID_COL, MAX_UPLOAD_ROWS, SOURCE_COL, TEXT_COL

SplitMode = Literal["line", "paragraph", "whole"]


def read_csv(data: bytes) -> pd.DataFrame:
    """Read CSV with encoding and delimiter detection."""
    last_err: Exception | None = None
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            text = data.decode(enc)
        except UnicodeDecodeError as e:
            last_err = e
            continue
        try:
            dialect = csv.Sniffer().sniff(text[:20000], delimiters=",;\t|")
            sep = dialect.delimiter
        except csv.Error:
            sep = ","
        return pd.read_csv(io.StringIO(text), sep=sep, nrows=MAX_UPLOAD_ROWS)
    raise ValueError(f"Could not decode CSV file: {last_err}")


def excel_sheets(data: bytes) -> list[str]:
    return pd.ExcelFile(io.BytesIO(data), engine="openpyxl").sheet_names


def read_excel(data: bytes, sheet: str | int = 0) -> pd.DataFrame:
    return pd.read_excel(io.BytesIO(data), sheet_name=sheet, engine="openpyxl", nrows=MAX_UPLOAD_ROWS)


def decode_text(data: bytes) -> str:
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def split_text(text: str, mode: SplitMode) -> list[str]:
    """Turn free text into observations."""
    text = (text or "").replace("\r\n", "\n").replace("\r", "\n")
    if mode == "whole":
        parts = [text]
    elif mode == "paragraph":
        parts = re.split(r"\n\s*\n", text)
    else:
        parts = text.split("\n")
    return [p.strip() for p in parts if p and p.strip()]


def text_to_frame(text: str, mode: SplitMode) -> pd.DataFrame:
    parts = split_text(text, mode)[:MAX_UPLOAD_ROWS]
    return pd.DataFrame({"response_id": [f"T{i + 1:05d}" for i in range(len(parts))],
                         "response": parts})


def build_corpus(df: pd.DataFrame, text_cols: list[str], id_col: str | None = None,
                 date_col: str | None = None, combine: Literal["combine", "separate"] = "combine",
                 separator: str = " ") -> pd.DataFrame:
    """Create the analysis frame.

    Keeps every original column, adds a stable unique id (``_tis_id``), the text
    to analyse (``_tis_text``), the source text column, and a parsed date.
    ``separate`` produces one row per (record, text column).
    """
    if not text_cols:
        raise ValueError("Select at least one text column.")
    missing = [c for c in text_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Columns not found: {missing}")
    base = df.copy().reset_index(drop=True)
    if id_col and id_col in base.columns:
        ids = base[id_col].astype(str)
        if ids.duplicated().any():
            # Make ids unique without losing the original value.
            ids = ids + "_" + base.groupby(ids).cumcount().astype(str)
    else:
        ids = pd.Series([f"ROW{i + 1:06d}" for i in range(len(base))])
    base[ID_COL] = ids.values

    def _clean(s: pd.Series) -> pd.Series:
        return s.where(s.notna(), "").astype(str).str.strip()

    if combine == "combine" or len(text_cols) == 1:
        if len(text_cols) == 1:
            base[TEXT_COL] = _clean(base[text_cols[0]])
        else:
            base[TEXT_COL] = base[text_cols].apply(
                lambda r: separator.join(str(v).strip() for v in r if pd.notna(v) and str(v).strip()), axis=1)
        base[SOURCE_COL] = "+".join(text_cols)
        out = base
    else:
        frames = []
        for col in text_cols:
            part = base.copy()
            part[TEXT_COL] = _clean(part[col])
            part[SOURCE_COL] = col
            part[ID_COL] = part[ID_COL] + "::" + col
            frames.append(part)
        out = pd.concat(frames, ignore_index=True)

    if date_col and date_col in out.columns:
        out[DATE_COL] = pd.to_datetime(out[date_col], errors="coerce")
    else:
        out[DATE_COL] = pd.NaT
    out[TEXT_COL] = out[TEXT_COL].replace({"nan": "", "None": ""})
    return out


def guess_text_column(df: pd.DataFrame) -> str | None:
    """Pick the object column with the longest average length."""
    best, best_len = None, 0.0
    for c in df.columns:
        if pd.api.types.is_object_dtype(df[c]) or pd.api.types.is_string_dtype(df[c]):
            avg = df[c].dropna().astype(str).str.len().mean()
            if pd.notna(avg) and avg > best_len:
                best, best_len = c, avg
    return best


def guess_date_column(df: pd.DataFrame) -> str | None:
    for c in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[c]):
            return c
        if "date" in str(c).lower() or "fecha" in str(c).lower():
            return c
    return None


def categorical_candidates(df: pd.DataFrame, max_unique: int = 50) -> list[str]:
    out = []
    for c in df.columns:
        if str(c).startswith("_tis_"):
            continue
        n = df[c].nunique(dropna=True)
        if 1 < n <= max_unique:
            out.append(c)
    return out
