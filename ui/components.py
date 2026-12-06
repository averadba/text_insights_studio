"""Reusable UI components: KPI cards, charts with export, privacy-aware verbatims."""
from __future__ import annotations

import os

import pandas as pd
import streamlit as st

from tis.config import DISCLAIMER, ID_COL, LEGAL_NOTICE, TEXT_COL
from tis.privacy import mask_pii

from . import state


def kpis(items: list[tuple[str, str, str | None]]) -> None:
    """items: (label, value, help)."""
    cols = st.columns(len(items))
    for col, (label, value, help_) in zip(cols, items):
        with col.container(border=True):
            st.metric(label, value, help=help_)


def chart(fig, key: str, selectable: bool = False, alt: str | None = None):
    """Render a Plotly chart with PNG/SVG modebar download and an HTML download."""
    p = state.prefs()
    config = {"displaylogo": False,
              "toImageButtonOptions": {"format": p.export_format, "filename": key, "scale": 2}}
    testing = bool(os.environ.get("TIS_DISABLE_CHART_SELECT"))
    # AppTest cannot serialise keyed/selectable Plotly charts; tests set this flag.
    kwargs = dict(config=config) if testing else dict(key=key, config=config)
    if selectable and not testing:
        kwargs.update(on_select="rerun", selection_mode=("points",))
    event = st.plotly_chart(fig, **kwargs)
    st.download_button("Interactive HTML", fig.to_html(include_plotlyjs="cdn").encode(), f"{key}.html",
                       "text/html", key=f"dl_{key}", icon=":material/download:", type="tertiary")
    return event


def selected_points(event) -> list[dict]:
    try:
        return list(event.selection.points)  # type: ignore[union-attr]
    except Exception:
        try:
            return list(event["selection"]["points"])
        except Exception:
            return []


def require_data() -> bool:
    if state.has_data():
        return True
    with st.container(border=True):
        st.markdown("#### :material/upload_file: No data loaded yet")
        st.write("Import a file, paste text, connect to Snowflake, or load one of the built-in synthetic "
                 "datasets to get started.")
        st.page_link("app_pages/data_import.py", label="Go to Data Import", icon=":material/arrow_forward:")
    return False


def empty_state(title: str, body: str, page: str | None = None, label: str | None = None) -> None:
    with st.container(border=True):
        st.markdown(f"#### {title}")
        st.write(body)
        if page:
            st.page_link(page, label=label or "Open", icon=":material/arrow_forward:")


def disclaimer() -> None:
    st.caption(":material/info: " + DISCLAIMER)
    with st.expander(":material/gavel: Full legal notice"):
        st.markdown(LEGAL_NOTICE)


def verbatims(df: pd.DataFrame, extra_cols: list[str] | None = None, key: str = "verb",
              max_rows: int = 200, title: str | None = None, population: int | None = None) -> None:
    """Show individual responses subject to privacy controls.

    ``population`` is the size of the group the rows were selected from (defaults
    to ``len(df)``); it must reach the minimum reporting size."""
    ss = st.session_state
    if title:
        st.markdown(f"**{title}**")
    if not ss.allow_verbatims:
        st.info("Access to individual responses is disabled in Settings & Methodology → Privacy.",
                icon=":material/lock:")
        return
    passcode = _passcode()
    if passcode and not ss.verbatim_unlocked:
        st.info("Individual responses are protected. Enter the reviewer passcode in Settings to view them.",
                icon=":material/lock:")
        return
    pop = len(df) if population is None else population
    if pop < ss.min_group:
        st.warning(f"Selection has {pop} responses, fewer than the minimum reporting group size "
                   f"({ss.min_group}). Responses are suppressed to protect anonymity.", icon=":material/shield:")
        return
    cols = [c for c in [ID_COL, TEXT_COL] + (extra_cols or []) if c in df.columns]
    show = df[cols].head(max_rows).copy()
    if ss.mask_display_pii:
        show[TEXT_COL] = show[TEXT_COL].map(mask_pii)
    show = show.rename(columns={ID_COL: "ID", TEXT_COL: "Response"})
    st.dataframe(show, hide_index=True, key=key, width="stretch",
                 column_config={"Response": st.column_config.TextColumn(width="large")})
    if len(df) > max_rows:
        st.caption(f"Showing first {max_rows} of {len(df):,} matching responses.")
    state.audit("verbatims_viewed", rows=min(len(df), max_rows), context=key)


def _passcode() -> str | None:
    try:
        return st.secrets.get("access", {}).get("verbatim_passcode")
    except Exception:
        return None


def method_card(info) -> None:
    with st.expander(f":material/menu_book: About {info.name}"):
        st.markdown(f"- **Languages:** {info.languages}\n- **Scoring:** {info.scoring}\n"
                    f"- **Strengths:** {info.strengths}\n- **Limitations:** {info.limitations}")


def confirm_expensive(n_calls: int, est_tokens: int, key: str, what: str = "Cortex AI calls") -> bool:
    """Show a cost notice and require explicit confirmation."""
    rate = st.session_state.get("credits_per_m_tokens") or 0.0
    msg = f"This will make about **{n_calls:,} {what}** (~{est_tokens:,} input tokens, estimated as characters ÷ 4)."
    if rate:
        msg += f" Estimated cost ≈ **{est_tokens / 1e6 * rate:.3f} credits** at your configured rate."
    else:
        msg += " Set a credits-per-million-tokens rate in Settings to see a cost estimate."
    st.info(msg, icon=":material/payments:")
    return st.checkbox("I understand and want to run this operation", key=f"confirm_{key}")


def page_header(subtitle: str) -> None:
    st.caption(subtitle)
