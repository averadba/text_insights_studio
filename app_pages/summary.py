import json

import pandas as pd
import streamlit as st

from tis import summary as sm
from tis.privacy import flag_injection
from tis.config import TEXT_COL
from tis.utils import estimate_tokens
from ui import components as ui
from ui import filters, state

ss = st.session_state
ui.page_header("Narratives generated strictly from computed results, with automatic number verification.")
if not ui.require_data():
    st.stop()
if ss.sentiment is None:
    ui.empty_state(":material/summarize: Sentiment results needed", "Run sentiment analysis first "
                   "(topic modeling is recommended too).", "app_pages/sentiment.py", "Go to sentiment analysis")
    st.stop()

df = filters.filtered()
df = df[df["sentiment"].notna()]
has_topics = ss.topic_assign is not None
group_cols = [g for g in ss.meta.get("group_cols", []) if g in df]

with st.expander(":material/shield: How summaries stay grounded and safe", expanded=False):
    st.markdown(
        "1. All statistics are computed in Python first and assembled into a **facts JSON** (shown below).\n"
        "2. Groups and topics below the minimum reporting size are removed from the facts.\n"
        "3. Quotes are PII-masked, length-limited, and responses that look like prompt injection are excluded.\n"
        "4. The LLM is instructed to use only the facts and treat response text as data.\n"
        "5. Every number in the generated text is checked against the facts; mismatches are flagged.")

c1, c2, c3 = st.columns(3)
rtype = c1.selectbox("Report type", list(sm.REPORT_TYPES), key="su_type")
language = c2.selectbox("Language", ["English", "Spanish", "Portuguese", "French", "German"], key="su_lang")
tone = c3.selectbox("Tone", ["professional", "neutral", "concise and direct", "supportive"], key="su_tone")
c1, c2, c3 = st.columns(3)
audience = c1.selectbox("Audience", ["executives", "HR leaders", "people managers", "product team",
                                     "data analysts"], key="su_aud")
length = c2.selectbox("Length", ["short (≈200 words)", "medium (≈500 words)", "long (≈1000 words)"], index=1,
                      key="su_len")
quotes = c3.toggle("Include anonymised example quotes", ss.allow_verbatims, key="su_quotes",
                   disabled=not ss.allow_verbatims)

caps = state.sf_caps() if state.secrets_configured() else {"connected": False, "llm": []}
engines = ["Deterministic (no AI)"] + [f"Cortex {m}" for m in caps.get("llm", [])]
engine = st.selectbox("Generation engine", engines, key="su_engine",
                      help="The deterministic engine needs no AI and is always available.")

facts = sm.build_facts(df, ss.min_group, group_cols, "topic" if has_topics else None, allow_quotes=quotes,
                       methods={"sentiment": ss.sentiment_meta.get("method"),
                                "topics": ss.topic_meta.get("method") if has_topics else None},
                       mixed_policy=ss.mixed_policy)
if has_topics and ss.get("quadrants"):
    facts["priority_matrix"] = ss.quadrants["cuts"]
    facts["quadrants"] = ss.quadrants["quadrants"]
facts["filters_active"] = filters.active()

ok = True
if engine != "Deterministic (no AI)":
    ss.consent_cortex = st.checkbox("I authorise sending these aggregated facts (and anonymised quotes) to "
                                    "Snowflake Cortex", ss.consent_cortex, key="su_consent")
    ok = ss.consent_cortex and ui.confirm_expensive(1, estimate_tokens(json.dumps(facts, default=str)) + 600,
                                                    "summary", "AI_COMPLETE call")

if st.button("Generate report", type="primary", icon=":material/auto_awesome:", disabled=not ok):
    with st.spinner("Generating…"):
        try:
            if engine == "Deterministic (no AI)":
                text = sm.rule_based_report(facts, rtype)
                model = None
            else:
                model = engine.replace("Cortex ", "")
                text = sm.llm_report(state.sf_session(), model, facts, rtype, language, tone, audience, length)
            ss.summary = text
            ss.pop("su_edit", None)
            ss.summary_meta = {"engine": engine, "model": model, "report_type": rtype, "language": language,
                               "tone": tone, "audience": audience, "length": length, "facts": facts,
                               "generated_at": pd.Timestamp.now('UTC').isoformat()}
            state.audit("summary_generated", engine=engine, report_type=rtype)
        except Exception as e:
            st.error(f"Generation failed: {e}", icon=":material/error:")

if ss.summary:
    st.warning("This report is an automated estimate to support — not replace — your judgement. Check its "
               "claims against the original responses and the dashboards before sharing or acting on it, and "
               "label it as AI-assisted when you distribute it.", icon=":material/gavel:")
    with st.container(border=True):
        st.markdown(ss.summary)
    bad = sm.verify_numbers(ss.summary, ss.summary_meta.get("facts", facts))
    if bad:
        st.warning("These numbers in the report were not found in the computed facts — verify or edit before "
                   "sharing: " + ", ".join(bad), icon=":material/fact_check:")
    else:
        st.success("Number check passed: every number in the report matches a computed fact.",
                   icon=":material/fact_check:")
    ss.summary = st.text_area("Edit report (Markdown)", ss.summary, height=300, key="su_edit")
    st.download_button("Download Markdown", ss.summary.encode(), "summary.md", "text/markdown",
                       icon=":material/download:")

with st.expander(":material/data_object: Facts JSON supplied to the generator"):
    st.json(facts, expanded=False)
n_flag = int(df[TEXT_COL].map(flag_injection).sum())
if n_flag:
    st.caption(f":material/security: {n_flag} response(s) contain instruction-like text and are never quoted.")
ui.disclaimer()
