"""Export helpers: Excel (multi-sheet), CSV, JSON, HTML report, PDF report."""
from __future__ import annotations

import io
import json
import re

import pandas as pd

from .config import APP_NAME, APP_VERSION, LEGAL_NOTICE, LEGAL_NOTICE_PLAIN
from .utils import utc_now

EXCEL_SHEETS = ["Original Data", "Sentiment Results", "Topic Assignments", "Topic Profiles",
                "Keyword Analysis", "Model Evaluation", "Executive Summary", "Analysis Parameters"]


def _excel_safe(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in out.columns:
        if isinstance(out[c].dtype, pd.DatetimeTZDtype):
            out[c] = out[c].dt.tz_localize(None)
        if pd.api.types.is_object_dtype(out[c]) or pd.api.types.is_string_dtype(out[c]):
            out[c] = out[c].astype(object)
            out[c] = out[c].map(lambda v: json.dumps(v, default=str) if isinstance(v, (list, dict, set, tuple)) else v)
            # Neutralise spreadsheet formula injection (=, +, -, @ at start).
            out[c] = out[c].map(lambda v: "'" + v if isinstance(v, str) and v[:1] in ("=", "+", "-", "@") else v)
    return out


def to_excel(sheets: dict[str, pd.DataFrame]) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        for name in EXCEL_SHEETS:
            df = sheets.get(name)
            if df is None or (isinstance(df, pd.DataFrame) and df.empty):
                df = pd.DataFrame({"note": ["Not computed in this session."]})
            _excel_safe(df).to_excel(xw, sheet_name=name[:31], index=False)
        for name, df in sheets.items():
            if name not in EXCEL_SHEETS and isinstance(df, pd.DataFrame):
                _excel_safe(df).to_excel(xw, sheet_name=name[:31], index=False)
        notice = [l.strip() for l in re.sub(r"\*\*", "", LEGAL_NOTICE).split("\n\n") if l.strip()]
        pd.DataFrame({"Legal notice": [" ".join(p.split()) for p in notice]}).to_excel(
            xw, sheet_name="Legal Notice", index=False)
    return buf.getvalue()


def to_csv(df: pd.DataFrame) -> bytes:
    return _excel_safe(df).to_csv(index=False).encode("utf-8-sig")


def to_json(obj) -> bytes:
    return json.dumps(obj, indent=2, default=str, ensure_ascii=False).encode("utf-8")


def provenance(params: dict) -> dict:
    return {"application": APP_NAME, "version": APP_VERSION, "exported_at_utc": utc_now(),
            "notice": LEGAL_NOTICE_PLAIN, **params}


def params_frame(params: dict) -> pd.DataFrame:
    flat = pd.json_normalize(params, sep=".").T.reset_index()
    flat.columns = ["parameter", "value"]
    flat["value"] = flat["value"].map(lambda v: json.dumps(v, default=str) if isinstance(v, (list, dict)) else v)
    return flat


def html_report(title: str, summary_md: str, figures: list, params: dict) -> bytes:
    import html as _h
    parts = [f"<html><head><meta charset='utf-8'><title>{_h.escape(title)}</title>",
             "<style>body{font-family:Inter,Arial,sans-serif;max-width:1100px;margin:auto;padding:24px}"
             "pre{white-space:pre-wrap;background:#f6f6f6;padding:12px}</style></head><body>",
             f"<h1>{_h.escape(title)}</h1><p><i>Generated {utc_now()} by {APP_NAME} {APP_VERSION}</i></p>",
             "<div style='border:1px solid #B35806;background:#FFF4E5;padding:10px;border-radius:6px'>"
             f"<b>Important notice.</b> {_h.escape(LEGAL_NOTICE_PLAIN)}</div>",
             f"<h2>Summary</h2><pre>{_h.escape(summary_md or 'No summary generated.')}</pre>"]
    for i, fig in enumerate(figures):
        parts.append(fig.to_html(full_html=False, include_plotlyjs="cdn" if i == 0 else False))
    parts.append(f"<h2>Legal notice</h2><pre>{_h.escape(re.sub(r'[*]', '', LEGAL_NOTICE))}</pre>")
    parts.append(f"<h2>Parameters</h2><pre>{_h.escape(json.dumps(params, indent=2, default=str))}</pre>")
    parts.append("</body></html>")
    return "".join(parts).encode("utf-8")


def _latin1(s: str) -> str:
    return s.encode("latin-1", "replace").decode("latin-1")


def pdf_report(title: str, summary_md: str, tables: dict[str, pd.DataFrame], params: dict) -> bytes:
    """Simple text PDF (fpdf2 core fonts). Charts are exported separately as PNG/SVG/HTML."""
    from fpdf import FPDF
    pdf = FPDF()
    pdf.set_auto_page_break(True, margin=15)
    pdf.add_page()
    _orig = pdf.multi_cell

    def _mc(w, h, txt):  # always return to the left margin on a new line
        _orig(w, h, txt, new_x="LMARGIN", new_y="NEXT")
    pdf.multi_cell = _mc  # type: ignore[method-assign]
    pdf.set_font("Helvetica", "B", 16)
    pdf.multi_cell(0, 9, _latin1(title))
    pdf.set_font("Helvetica", "I", 9)
    pdf.multi_cell(0, 5, _latin1(f"Generated {utc_now()} by {APP_NAME} {APP_VERSION}"))
    pdf.ln(2)
    pdf.set_font("Helvetica", "B", 9)
    pdf.multi_cell(0, 4.5, _latin1(LEGAL_NOTICE_PLAIN))
    pdf.ln(3)
    for line in (summary_md or "").splitlines():
        clean = re.sub(r"[*_`#>]", "", line).strip()
        if line.startswith("#"):
            pdf.set_font("Helvetica", "B", 12)
        else:
            pdf.set_font("Helvetica", "", 10)
        pdf.multi_cell(0, 5.5, _latin1(clean) if clean else " ")
    for name, df in tables.items():
        if df is None or df.empty:
            continue
        pdf.add_page()
        pdf.set_font("Helvetica", "B", 12)
        pdf.multi_cell(0, 7, _latin1(name))
        pdf.set_font("Courier", "", 7)
        pdf.multi_cell(0, 3.6, _latin1(df.head(60).to_string(index=False, max_colwidth=40)))
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 12)
    pdf.multi_cell(0, 7, "Legal notice")
    pdf.set_font("Helvetica", "", 9)
    for para in re.sub(r"\*\*", "", LEGAL_NOTICE).split("\n\n"):
        pdf.multi_cell(0, 4.8, _latin1(" ".join(para.split())))
        pdf.ln(1)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 12)
    pdf.multi_cell(0, 7, "Analysis parameters")
    pdf.set_font("Courier", "", 7)
    pdf.multi_cell(0, 3.6, _latin1(json.dumps(params, indent=1, default=str)))
    return bytes(pdf.output())
