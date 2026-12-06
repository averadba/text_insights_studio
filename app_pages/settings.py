import hmac
import json
from pathlib import Path

import streamlit as st

from tis.config import CONTINUOUS_SCALES, DISCLAIMER, LEGAL_NOTICE, PALETTES
from tis.viz import ChartPrefs
from ui import components as ui
from ui import state

ss = st.session_state
ui.page_header("Privacy and governance controls, chart preferences, Snowflake connection, audit log and methodology.")

section = st.segmented_control("Section", ["Privacy", "Charts", "Snowflake", "Audit log", "Methodology"],
                               default="Privacy", key="set_section")

if section == "Privacy":
    with st.container(border=True):
        st.markdown("#### :material/shield: Anonymity & access")
        ss.min_group = st.number_input("Minimum reporting group size", 1, 100, ss.min_group, key="set_min_group",
                                       help="Groups, topics, cells and drill-downs with fewer responses are suppressed.")
        ss.allow_verbatims = st.toggle("Allow viewing individual responses", ss.allow_verbatims, key="set_verb")
        ss.mask_display_pii = st.toggle("Mask detected PII when displaying responses", ss.mask_display_pii,
                                        key="set_mask")
        try:
            code = st.secrets.get("access", {}).get("verbatim_passcode")
        except Exception:
            code = None
        if code:
            if ss.verbatim_unlocked:
                st.success("Reviewer access unlocked for this session.", icon=":material/lock_open:")
                if st.button("Lock again"):
                    ss.verbatim_unlocked = False
                    st.rerun()
            else:
                entered = st.text_input("Reviewer passcode (required to view individual responses)", type="password")
                if entered and hmac.compare_digest(entered, str(code)):
                    ss.verbatim_unlocked = True
                    state.audit("verbatim_access_unlocked")
                    st.rerun()
                elif entered:
                    state.audit("verbatim_access_denied")
                    st.error("Incorrect passcode.", icon=":material/error:")
        else:
            st.caption("Optional: set `[access] verbatim_passcode` in app secrets to require a passcode before "
                       "individual responses are shown.")
    with st.container(border=True):
        st.markdown("#### :material/delete: Data retention")
        st.write("Uploaded data and results live **only in this browser session's memory**. They are discarded when "
                 "the session ends or when you clear them below. Nothing is written to disk or to Snowflake unless "
                 "you explicitly save results on the Export page.")
        if st.button("Clear all data and results now", type="primary", icon=":material/delete_forever:"):
            keep = {"audit"}
            for k in list(ss.keys()):
                if k not in keep:
                    del ss[k]
            state.init()
            state.audit("session_data_cleared")
            st.success("All data and results were removed from this session.", icon=":material/check_circle:")
    st.warning(DISCLAIMER, icon=":material/gavel:")
    with st.expander(":material/gavel: Full legal notice", expanded=True):
        st.markdown(LEGAL_NOTICE)

elif section == "Charts":
    p: ChartPrefs = ss.chart_prefs
    with st.form("chart_prefs"):
        c1, c2, c3 = st.columns(3)
        theme = c1.segmented_control("Chart theme", ["light", "dark"], default=p.theme)
        palette = c2.selectbox("Categorical palette", list(PALETTES), index=list(PALETTES).index(p.palette))
        cont = c3.selectbox("Continuous scale", CONTINUOUS_SCALES, index=CONTINUOUS_SCALES.index(p.continuous))
        font = c1.slider("Font size", 9, 22, p.font_size)
        height = c2.slider("Chart height (px)", 250, 900, p.height, 10)
        legend = c3.selectbox("Legend position", ["right", "bottom", "top", "hidden"],
                              index=["right", "bottom", "top", "hidden"].index(p.legend))
        labels = c1.toggle("Show data labels", p.data_labels)
        dec = c2.number_input("Decimal precision", 0, 4, p.decimals)
        sort = c3.selectbox("Sort order", ["descending", "ascending", "alphabetical"],
                            index=["descending", "ascending", "alphabetical"].index(p.sort))
        maxc = c1.number_input("Max categories displayed", 3, 100, p.max_categories)
        fmt = c2.segmented_control("Chart image download format", ["png", "svg"], default=p.export_format)
        if st.form_submit_button("Apply", type="primary"):
            ss.chart_prefs = ChartPrefs(theme or "light", palette, cont, font, height, legend, labels, int(dec), sort,
                                        int(maxc), fmt or "png")
            st.toast("Chart preferences applied", icon=":material/check:")
    st.caption("Sentiment colours use a colour-blind-safe blue/orange scale plus bar patterns, so meaning never "
               "depends on red vs green. The app theme (light/dark) is set from the ⋮ menu → Settings.")
    c1, c2 = st.columns(2)
    c1.download_button("Save preferences (JSON)", json.dumps(ss.chart_prefs.to_dict(), indent=2).encode(),
                       "tis_chart_preferences.json", "application/json", icon=":material/save:")
    up = c2.file_uploader("Load preferences", type=["json"], key="set_prefs_up")
    if up is not None:
        try:
            ss.chart_prefs = ChartPrefs(**{k: v for k, v in json.loads(up.getvalue()).items()
                                           if k in ChartPrefs.__dataclass_fields__})
            st.success("Preferences loaded.", icon=":material/check_circle:")
        except Exception as e:
            st.error(f"Invalid preferences file: {e}", icon=":material/error:")

elif section == "Snowflake":
    if not state.secrets_configured():
        st.info("Snowflake is **not configured**. All local features work without it. To enable Cortex AI "
                "(AI_SENTIMENT, AI_CLASSIFY, AI_EMBED, AI_COMPLETE) and table import, add this to the app's "
                "secrets (Streamlit Community Cloud → App settings → Secrets):", icon=":material/cloud_off:")
        st.code('[connections.snowflake]\naccount = "ORGNAME-ACCOUNTNAME"\nuser = "TIS_SERVICE_USER"\n'
                'password = "<programmatic access token>"  # a PAT scoped to the role below\n'
                'role = "TIS_APP_ROLE"\nwarehouse = "TIS_WH"\ndatabase = "TIS_DB"\nschema = "APP"', language="toml")
        st.caption("Use a dedicated least-privilege role (see sql/01_setup.sql). Never commit secrets to Git.")
    else:
        ss.sf_enabled = st.toggle("Use Snowflake features in this session", ss.sf_enabled, key="set_sf_on")
        ss.consent_cortex = st.toggle("I authorise sending response text to Snowflake Cortex in our account",
                                      ss.consent_cortex, key="set_consent")
        if st.button("Re-check connection and models", icon=":material/refresh:"):
            ss.sf_caps = None
            ss.sf_error = None
        caps = state.sf_caps()
        if caps.get("connected"):
            st.success("Connected", icon=":material/cloud_done:")
            st.json({"context": caps.get("context"), "AI_SENTIMENT": caps["ai_sentiment"],
                     "AI_CLASSIFY": caps["ai_classify"], "LLM models responding": caps["llm"],
                     "Embedding models responding": caps["embed"]})
            st.caption("Access to tables and functions is governed by the Snowflake role in the secrets. "
                       "The app can only read objects that role is granted.")
        else:
            st.error(f"Not connected: {ss.sf_error or 'unknown error'}", icon=":material/error:")
    with st.container(border=True):
        st.markdown("#### :material/payments: Cost estimation")
        ss.credits_per_m_tokens = st.number_input(
            "Credits per million tokens for your chosen model", 0.0, 100.0, float(ss.get("credits_per_m_tokens", 0.0)),
            0.01, help="Look up current rates in the Snowflake Service Consumption Table. Leave 0 to show token "
                       "estimates only. Token counts are approximated as characters ÷ 4.")

elif section == "Audit log":
    st.caption("Analytical events in this session. Raw response text is never logged.")
    log = ss.audit.to_frame()
    if log.empty:
        st.info("No events yet.", icon=":material/info:")
    else:
        st.dataframe(log, hide_index=True)
        st.download_button("Download audit log (CSV)", log.to_csv(index=False).encode(), "tis_audit_log.csv",
                           "text/csv", icon=":material/download:")

else:
    path = Path(__file__).resolve().parent.parent / "docs" / "METHODOLOGY.md"
    if path.exists():
        st.markdown(path.read_text(encoding="utf-8"))
    else:
        st.warning("Methodology document not found.", icon=":material/warning:")
