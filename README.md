# Text Insights Studio

A Streamlit application for **sentiment analysis, aspect-based sentiment, topic modeling and
exploratory text analytics** of open-ended feedback (surveys, exit interviews, reviews, suggestions),
designed for users with little or no programming experience.

It runs on **Streamlit Community Cloud** with fully local analytics. **Snowflake Cortex AI** is an
optional add-on that is enabled only when you add Snowflake credentials to the app's secrets.

> Sentiment and topic results are analytical estimates. Do not use them as the sole basis for
> decisions about individual people, including employment decisions.

## Features

| Area | Capabilities |
|---|---|
| Data import | Excel (sheet selection), CSV (encoding and delimiter detection), TXT and pasted text (split by line, paragraph or whole text), authorised Snowflake tables or views, 7 synthetic sample datasets; column mapping, pre-filtering, sampling, multiple text columns (combined or separate) |
| Data quality | Totals, valid / missing / duplicate counts, word and character averages, language detection, PII scan |
| Preprocessing | Separate sentiment and topic pipelines; lowercase, punctuation, special characters, URLs, HTML, stopwords (EN/ES + custom), numbers, lemmatization, stemming, duplicates, minimum words, PII masking; negations and accents preserved; side-by-side preview |
| Exploration | KPIs; word, bigram and trigram frequencies; length and language distributions; word clouds; phrase counts; click a bar to see the matching responses |
| Sentiment | VADER, VADER + Spanish and domain lexicon, TextBlob, Cortex `AI_SENTIMENT`, Cortex LLM (`AI_COMPLETE`, structured JSON); five-point scale + Mixed; adjustable thresholds; NSS with a documented Mixed policy; dashboard by group, over time, heatmaps, top and bottom responses |
| Aspect-based sentiment | Local clause-level lexicon engine or Cortex `AI_SENTIMENT` with aspect lists; local or AI aspect discovery; editing and consolidation; matrix, heatmaps, evidence review |
| Topic modeling | LDA, NMF (with regularisation), semantic clustering (local LSA or Cortex `AI_EMBED` embeddings; K-means, agglomerative, HDBSCAN; PCA/SVD), Cortex LLM thematic analysis with multi-label `AI_CLASSIFY` |
| Optimization | Topic-count search with NPMI and UMass coherence, diversity, perplexity, reconstruction error, silhouette, stability and % unassigned (only metrics that apply to the algorithm); recommendation you can override |
| Topic results | Rename, describe, merge, hide, reassign; strength threshold; Other / Unassigned; original vs adjusted audit trail |
| Topic visuals | Frequency, treemap, keyword importance, topic word clouds, intertopic distance map, document map (PCA / t-SNE), similarity heatmap, dendrogram, co-occurrence network, trends, distribution by category |
| Insights | Sentiment by topic, topic × sentiment heatmap, frequency vs sentiment, demographic breakdowns, trends, Sankey, **topic priority matrix** with adjustable quadrants |
| Summaries | Deterministic (no AI) or Cortex LLM; 5 report types; language, tone, audience and length options; grounded facts JSON; automatic number verification |
| Export | Excel (8 named worksheets + extras), CSV, JSON, interactive HTML, PDF, PNG/SVG per chart, optional save to Snowflake |
| Governance | Minimum group size suppression, verbatim access toggle and passcode, PII masking, session-only retention, raw-text-free audit log, prompt-injection defences, spreadsheet formula-injection guard |

## Quick start (local)

```bash
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Click **Try it now with a sample dataset** on the Home page. No credentials are needed.

## Deploy to Streamlit Community Cloud

1. Push this folder to a GitHub repository. `.streamlit/secrets.toml` is git-ignored; never commit
   it.
2. At [share.streamlit.io](https://share.streamlit.io), choose **Create app** and select the
   repository, the branch and the main file `streamlit_app.py`.
3. Under **Advanced settings**, select **Python 3.11 or 3.12**.
4. *(Optional, enables Cortex)* Paste the following into **Secrets**:

   ```toml
   [connections.snowflake]
   account   = "ORGNAME-ACCOUNTNAME"
   user      = "TIS_SERVICE_USER"
   password  = "<programmatic access token>"
   role      = "TIS_APP_ROLE"
   warehouse = "TIS_WH"
   database  = "TIS_DB"
   schema    = "APP"

   [access]                    # optional: passcode required to view individual responses
   verbatim_passcode = "choose-a-strong-passcode"
   ```

   Create the role, warehouse, service user and token with [`sql/01_setup.sql`](sql/01_setup.sql).
   Read the network-policy note in that script before running it.
5. Deploy. On first use, the app checks which Cortex functions and models respond for that role
   and shows only those engines.

**Community Cloud notes**

- The app is stateless. Uploaded data lives in the session's memory and disappears when the session
  ends.
- Community Cloud apps can be public. For confidential data, make the app **private** (share it only
  with specific viewers) and set `verbatim_passcode`.
- Community Cloud resources (memory and CPU) are limited. Analyse a sample first for very large
  files. Timings for 22,440 responses on a development laptop:

  | Step | Time |
  |---|---|
  | Language detection | ~2–4 s per 1,000 *unique* responses (can be turned off at import) |
  | VADER sentiment | 1.9 s |
  | Topic preprocessing | 1.1 s |
  | NMF (k = 10) | 1.0 s |
  | Semantic K-means | 2.1 s |
  | LDA (k = 10) | ~31 s (online variational Bayes above 5,000 documents) |

  Community Cloud is typically slower. t-SNE and multi-seed topic optimization are the most
  expensive interactive operations.
- Lemmatization downloads the NLTK WordNet corpus on first use. If the download fails, the app falls
  back to stemming and tells you.

## Snowflake Cortex (optional)

| Function | Used for | Verified in development account |
|---|---|---|
| `AI_SENTIMENT(text)` / `AI_SENTIMENT(text, [aspects])` | Overall and aspect sentiment | yes |
| `AI_CLASSIFY(text, labels, {'output_mode':'multi'})` | Multi-label theme assignment | yes |
| `AI_EMBED(model, text)` | Semantic topic embeddings | `snowflake-arctic-embed-m-v1.5`, `snowflake-arctic-embed-l-v2.0`, `multilingual-e5-large` |
| `AI_COMPLETE(model, prompt, …, response_format)` | LLM sentiment, theme discovery, topic naming, summaries | `llama3.3-70b`, `claude-sonnet-4-5`, `llama3.1-8b` |

The legacy `SNOWFLAKE.CORTEX.*` functions are not used, because new accounts block them. Model
availability varies by region and account, so the app probes availability at runtime.

All Cortex processing runs in batches through **temporary tables** in your account. Every Cortex
operation requires explicit consent and a cost confirmation. Changing filters or chart settings
never re-runs AI.

## Project structure

```
streamlit_app.py            entrypoint: navigation, sidebar, global filters
app_pages/                  one file per page (UI only)
ui/                         session state, global filters, components, topic bookkeeping
tis/                        UI-independent analytical core
  config.py  utils.py  sample_data.py  ingestion.py  validation.py  preprocessing.py
  sentiment.py  aspects.py  topics.py  evaluation.py  exploration.py  summary.py
  viz.py  export.py  privacy.py  snowflake_backend.py
tests/                      pytest unit tests + Streamlit AppTest UI tests
sql/                        optional Snowflake setup and governance scripts
docs/                       USER_GUIDE.md, METHODOLOGY.md
.streamlit/config.toml      theme; secrets.toml.example (template only)
```

## Testing

```bash
pip install pytest
pytest -q
```

There are 66 tests. They cover ingestion (Excel, CSV, TXT, pasted text), English, Spanish and mixed
text, missing and duplicate responses, threshold and score transformations, LDA, NMF and semantic
models across k, small datasets, multi-topic assignment, global filters, small-group suppression,
exports (Excel, JSON, HTML, PDF), unsupported-method handling, SQL-label injection, Cortex response
parsing (using payloads captured from live calls), summary number verification, and a full UI
workflow through every page.

## Legal notice

Results are automated, probabilistic estimates that **support, and do not replace, human
judgement**. They may be inaccurate or biased, and they must be checked against the original
responses before anyone acts on them. Do not use them as the sole or primary basis for decisions
about individuals (for example hiring, pay, performance, discipline or termination). Users are
responsible for having a lawful basis for processing, for obtaining consent and for regulatory
compliance (GDPR, CCPA/CPRA, the EU AI Act, labour law and similar rules). The software is provided
"as is", without warranty, and this notice is not legal advice.

The full notice is in `tis/config.py` (`LEGAL_NOTICE`). The app shows it on the Home page (with an
acknowledgement checkbox), below every analysis page, in Settings → Privacy, next to generated
summaries, and in every export (a PDF page, an HTML banner, an Excel "Legal Notice" sheet and a
JSON field).

## Limitations

- Transformer models, BERTopic and UMAP are not included because of Community Cloud resource
  limits. Cortex provides neural alternatives.
- PII detection uses patterns only and does not detect personal names.
- Local sentiment engines are lexicon-based. Use Cortex engines for context-heavy or multilingual
  text.
- Group differences are descriptive and are not tested for statistical significance.

See [docs/METHODOLOGY.md](docs/METHODOLOGY.md) and [docs/USER_GUIDE.md](docs/USER_GUIDE.md).
