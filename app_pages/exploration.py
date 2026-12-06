import pandas as pd
import streamlit as st

from tis import viz
from tis.config import LANG_COL, TEXT_COL
from tis.exploration import (corpus_stats, default_stopwords, find_responses, ngram_frequencies,
                             phrase_frequency, token_lists)
from ui import components as ui
from ui import filters, state

ss = st.session_state
ui.page_header("Interactive overview of the vocabulary, phrases and response lengths. Respects global filters.")
if not ui.require_data():
    st.stop()

df = filters.filtered()
if df is None or df.empty:
    st.warning("No responses match the current global filters.", icon=":material/filter_alt_off:")
    st.stop()
p = state.prefs()


@st.cache_data(show_spinner=False, max_entries=20)
def _tokens(texts: tuple, stop: frozenset, min_len: int):
    return token_lists(texts, set(stop), min_len)


with st.popover("Display options", icon=":material/tune:"):
    top_n = st.slider("Number of terms", 5, 100, 25, key="ex_top")
    min_freq = st.number_input("Minimum frequency", 1, 1000, 2, key="ex_minf")
    remove_stop = st.toggle("Remove stopwords (EN + ES)", True, key="ex_stop")
    custom = st.text_input("Extra stopwords (comma-separated)", key="ex_custom")
    min_len = st.number_input("Minimum word length", 1, 10, 3, key="ex_minlen")
    color = st.color_picker("Bar colour", p.colors[0], key="ex_color")
    title_prefix = st.text_input("Chart title prefix", "", key="ex_title")

stop = frozenset(default_stopwords([w.strip() for w in custom.split(",")])) if remove_stop else frozenset()
texts = tuple(df[TEXT_COL].fillna("").tolist())
toks = _tokens(texts, stop, int(min_len))
stats = corpus_stats(df[TEXT_COL].fillna(""))

ui.kpis([("Total responses", f"{stats['responses']:,}", None),
         ("Total words", f"{stats['total_words']:,}", None),
         ("Unique words", f"{stats['unique_words']:,}", "Distinct lower-cased tokens before stopword removal."),
         ("Avg. words / response", f"{stats['avg_words']:.1f}", None)])

view = st.segmented_control("View", ["Overview", "Words", "Bigrams", "Trigrams", "Word cloud", "Phrases"],
                            default="Overview", key="ex_view")


def drill(freq: pd.DataFrame, n: int, key: str):
    fig = viz.bar(freq.rename(columns={"term": "Term", "frequency": "Frequency"}), "Term", "Frequency", p,
                  title=f"{title_prefix} Most frequent {['words', 'bigrams', 'trigrams'][n - 1]}".strip(),
                  subtitle="Click a bar to see responses containing the term")
    fig.update_traces(marker_color=color)
    ev = ui.chart(fig, key, selectable=True)
    pts = ui.selected_points(ev)
    options = freq["term"].tolist()
    picked = pts[0].get("y") if pts else None
    term = st.selectbox("Show responses containing", options, index=options.index(picked) if picked in options else None,
                        key=f"{key}_term", placeholder="Choose a term…")
    if term:
        # n-grams are built after stopword removal, so match all of their words.
        mask = pd.Series(True, index=df.index)
        for w in term.split():
            mask &= find_responses(df[TEXT_COL], w)
        ui.verbatims(df[mask], [c for c in ["sentiment", "topic"] if c in df], key=f"{key}_v",
                     title=f"{int(mask.sum())} responses containing '{term}'")


if view == "Overview":
    c1, c2 = st.columns(2)
    with c1:
        ui.chart(viz.histogram(df["_tis_words"], p, "Response length distribution", "Words per response",
                               "Words", color=color), "ex_len_words")
    with c2:
        ui.chart(viz.histogram(df[TEXT_COL].fillna("").str.len(), p, "Response length distribution",
                               "Characters per response", "Characters", color=color), "ex_len_chars")
    if LANG_COL in df:
        lang = df[LANG_COL].value_counts().rename_axis("Language").reset_index(name="Responses")
        ui.chart(viz.bar(lang, "Language", "Responses", p, "Language distribution"), "ex_lang")
    freq_all = ngram_frequencies(toks, 1, 100000, 1)
    st.caption(f"Vocabulary after filtering: {len(freq_all):,} terms; "
               f"{int((freq_all['frequency'] == 1).sum()):,} appear only once.")
    if not freq_all.empty:
        ui.chart(viz.histogram(freq_all["frequency"].clip(upper=freq_all['frequency'].quantile(0.99)), p,
                               "Word frequency distribution", "How often each word appears (99th pct. clipped)",
                               "Frequency", color=color), "ex_freqdist")
elif view in ("Words", "Bigrams", "Trigrams"):
    n = {"Words": 1, "Bigrams": 2, "Trigrams": 3}[view]
    freq = ngram_frequencies(toks, n, top_n, int(min_freq))
    if freq.empty:
        st.info("No terms reach the minimum frequency. Lower it in Display options.", icon=":material/info:")
    else:
        drill(freq, n, f"ex_ng{n}")
        with st.expander("Frequency table"):
            st.dataframe(freq, hide_index=True)
elif view == "Word cloud":
    cmap = st.selectbox("Colour map", ["viridis", "cividis", "plasma", "Blues", "PuOr", "tab10"], key="ex_cmap")
    max_w = st.slider("Max words", 20, 300, 150, key="ex_wcmax")
    freq = ngram_frequencies(toks, 1, max_w, int(min_freq))
    img = viz.wordcloud_image(dict(zip(freq["term"], freq["frequency"])), cmap, p.theme == "dark")
    if img is None:
        st.info("Not enough words for a word cloud.", icon=":material/info:")
    else:
        st.image(img, caption="Word size is proportional to frequency", width="stretch")
        import io
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        st.download_button("Download PNG", buf.getvalue(), "wordcloud.png", "image/png", icon=":material/download:")
else:
    phrases = st.text_area("Phrases to count (one per line)", "work life balance\nsalary\ncareer path\nsalario",
                           key="ex_phrases")
    pf = phrase_frequency(df[TEXT_COL], phrases.splitlines())
    if not pf.empty:
        ui.chart(viz.bar(pf, "phrase", "responses", p, "Phrase frequency", "Responses containing each phrase"),
                 "ex_phrase")
        st.dataframe(pf, hide_index=True)
        pick = st.selectbox("Show responses for phrase", pf["phrase"], index=None, key="ex_phrase_pick")
        if pick:
            ui.verbatims(df[find_responses(df[TEXT_COL], pick)], key="ex_phrase_v")
