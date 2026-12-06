"""Headless UI tests with streamlit.testing (no browser, no Snowflake)."""
import os
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

os.environ["TIS_DISABLE_CHART_SELECT"] = "1"  # AppTest does not support Plotly selection widgets

ROOT = Path(__file__).resolve().parent.parent
APP = str(ROOT / "streamlit_app.py")
PAGES = ["home", "data_import", "preprocessing", "exploration", "sentiment", "aspects", "topics", "insights",
         "summary", "export", "settings"]


def _app() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=180)
    at.run()
    assert not at.exception, at.exception
    return at


def _click(at: AppTest, label: str) -> AppTest:
    btn = next(b for b in at.button if b.label == label)
    btn.click().run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def _goto(at: AppTest, page: str) -> AppTest:
    at.switch_page(f"app_pages/{page}.py").run()
    assert not at.exception, [e.value for e in at.exception]
    return at


@pytest.fixture(scope="module")
def loaded():
    at = _app()
    _goto(at, "data_import")
    _click(at, "Use this dataset")
    assert at.session_state.corpus is not None
    return at


@pytest.mark.parametrize("page", PAGES)
def test_every_page_renders_without_data(page):
    at = _app()
    _goto(at, page)


def test_full_workflow(loaded):
    at = loaded
    _goto(at, "preprocessing")
    _click(at, "Apply preprocessing")
    assert at.session_state.sent_text is not None

    _goto(at, "exploration")
    for view in ["Words", "Bigrams", "Trigrams", "Word cloud", "Phrases", "Overview"]:
        at.segmented_control(key="ex_view").set_value(view).run()
        assert not at.exception, (view, at.exception)

    _goto(at, "sentiment")
    _click(at, "Run sentiment analysis")
    s = at.session_state.sentiment
    assert s is not None and s["score"].between(-1, 1).all()
    for view in ["By group", "Over time", "Heatmap", "Responses", "Distribution"]:
        at.segmented_control(key="se_view").set_value(view).run()
        assert not at.exception, (view, at.exception)

    _goto(at, "aspects")
    _click(at, "Run aspect-based sentiment")
    assert at.session_state.absa is not None and len(at.session_state.absa) > 0

    _goto(at, "topics")
    _click(at, "Run topic model")
    assert at.session_state.topic_result is not None
    at.session_state["tm_step"] = "Results & editing"
    at.run()
    assert not at.exception
    at.session_state["tm_step"] = "Visualizations"
    at.run()
    for ch in at.selectbox(key="tm_vis").options:
        at.selectbox(key="tm_vis").set_value(ch).run()
        assert not at.exception, (ch, [e.value for e in at.exception])
    at.session_state["tm_step"] = "Optimize number of topics"
    at.run()
    at.slider(key="tm_eval_range").set_value((3, 5)).run()
    _click(at, "Evaluate")
    assert at.session_state.eval_df is not None and len(at.session_state.eval_df) == 3

    _goto(at, "insights")
    for view in ["Heatmap", "Frequency vs sentiment", "By demographic", "Trends", "Sankey", "Sentiment by topic"]:
        at.segmented_control(key="in_view").set_value(view).run()
        assert not at.exception, (view, [e.value for e in at.exception])

    _goto(at, "summary")
    _click(at, "Generate report")
    assert at.session_state.summary and "Net Sentiment Score" in at.session_state.summary
    assert any("Number check passed" in s.value for s in at.success)

    _goto(at, "export")
    _click(at, "Prepare Excel")
    _click(at, "Build HTML report")
    _click(at, "Build PDF")
    assert at.session_state.exp_xlsx[:2] == b"PK" and at.session_state.exp_pdf[:4] == b"%PDF"

    _goto(at, "settings")
    for sec in ["Charts", "Snowflake", "Audit log", "Methodology", "Privacy"]:
        at.segmented_control(key="set_section").set_value(sec).run()
        assert not at.exception, sec
    log = at.session_state.audit.to_frame()
    assert {"sentiment_run", "topic_model_run", "export"} <= set(log["action"])


def test_global_filters_and_small_group_suppression(loaded):
    at = loaded
    _goto(at, "sentiment")
    if at.session_state.sentiment is None:
        _click(at, "Run sentiment analysis")
    at.session_state["min_group"] = 100000  # every group / drill-down suppressed
    at.multiselect(key="flt_sent").set_value(["Negative"]).run()
    assert not at.exception
    from ui import filters  # noqa: F401  (import check)
    at.segmented_control(key="se_view").set_value("By group").run()
    assert any("minimum reporting size" in w.value for w in at.warning)
    at.session_state["min_group"] = 5
    _click(at, "Reset all filters")


def test_txt_paste_ingestion_and_mixed_language():
    at = _app()
    _goto(at, "data_import")
    at.segmented_control(key="imp_source").set_value("Paste text").run()
    at.text_area(key="imp_paste").input("Me encanta mi equipo\nThe pay is too low\n\nNo me gusta el horario").run()
    _click(at, "Use this dataset")
    assert len(at.session_state.corpus) == 3
    at.segmented_control(key="imp_paste_mode").set_value("paragraph").run()
    _click(at, "Use this dataset")
    assert len(at.session_state.corpus) == 2
