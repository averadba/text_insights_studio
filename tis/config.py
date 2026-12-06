"""Central configuration: constants, defaults, labels, and palettes."""
from __future__ import annotations

APP_NAME = "Text Insights Studio"
APP_VERSION = "1.0.0"

# Internal column names. Prefixed to avoid collisions with user columns.
ID_COL = "_tis_id"
TEXT_COL = "_tis_text"
SOURCE_COL = "_tis_source_column"
LANG_COL = "_tis_language"
DATE_COL = "_tis_date"

MAX_UPLOAD_ROWS = 100_000
DEFAULT_SAMPLE_SIZE = 500

SENTIMENT_LABELS = ["Very Negative", "Negative", "Neutral", "Positive", "Very Positive"]
MIXED_LABEL = "Mixed"
ALL_SENTIMENT_LABELS = SENTIMENT_LABELS + [MIXED_LABEL]
POSITIVE_LABELS = {"Positive", "Very Positive"}
NEGATIVE_LABELS = {"Negative", "Very Negative"}

DEFAULT_THRESHOLDS = {
    "very_negative": -0.60,  # score <= this -> Very Negative
    "negative": -0.05,       # score <= this -> Negative
    "positive": 0.05,        # score >= this -> Positive
    "very_positive": 0.60,   # score >= this -> Very Positive
}

# Colour-blind-safe diverging palette (blue <-> orange) rather than red/green.
SENTIMENT_COLORS = {
    "Very Negative": "#B35806",
    "Negative": "#F1A340",
    "Neutral": "#BDBDBD",
    "Positive": "#7FA9D6",
    "Very Positive": "#2C5C9A",
    "Mixed": "#8E6BB4",
}

PALETTES = {
    "Accessible (Okabe-Ito)": ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9",
                               "#D55E00", "#F0E442", "#000000"],
    "Plotly": None,  # plotly default
    "Viridis-like": ["#440154", "#3B528B", "#21918C", "#5EC962", "#FDE725",
                     "#31688E", "#35B779", "#90D743"],
    "Muted": ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3", "#937860",
              "#DA8BC3", "#8C8C8C"],
}

CONTINUOUS_SCALES = ["RdBu", "PuOr", "Viridis", "Cividis", "Blues"]

# Snowflake Cortex models verified to respond in the development account.
# Availability varies by region; the app re-checks at runtime.
CORTEX_LLM_MODELS = ["llama3.3-70b", "claude-sonnet-4-5", "llama3.1-8b"]
CORTEX_EMBED_MODELS = ["snowflake-arctic-embed-m-v1.5", "snowflake-arctic-embed-l-v2.0",
                       "multilingual-e5-large"]

MIN_GROUP_SIZE_DEFAULT = 5

DISCLAIMER = (
    "Results are statistical and AI-generated **estimates** that support, but never replace, "
    "human judgement. Review them critically against the original responses and do not use them "
    "as the sole basis for decisions about individual people, including employment decisions."
)

LEGAL_NOTICE = """\
**Important notice: analytical estimates, not determinations**

1. **Decision support only.** Text Insights Studio produces automated, probabilistic estimates
   (sentiment scores, categories, topics, aspects, priority quadrants and AI-generated summaries).
   These outputs are intended to *assist* qualified people in exploring feedback. They do not
   replace professional, managerial, legal or ethical judgement, and they are not facts about any
   person or group.

2. **Results can be wrong.** Accuracy depends on the method, language, data quality, preprocessing
   choices and thresholds. Lexicon methods miss sarcasm, irony, idioms, cultural nuance and domain
   jargon. Topic models are sensitive to parameters and random seeds. Large language models can
   misread text, be inconsistent between runs, reflect biases in their training data, or produce
   plausible but incorrect statements. Numbers flagged by the summary verification check must be
   corrected before use.

3. **Verify before acting.** Always read representative original responses, compare more than one
   method where possible, and consider sample size, missing responses, non-response bias and who
   chose to respond. Differences between groups are descriptive and are not tested for statistical
   significance; associations do not imply causation.

4. **No decisions about individuals.** Do not use these results, alone or as a primary factor, to
   make or support decisions that affect specific individuals, such as hiring, promotion,
   compensation, performance evaluation, discipline, termination, credit, housing, healthcare or
   access to services. Do not attempt to re-identify respondents.

5. **Your responsibilities.** You are responsible for having a lawful basis and appropriate consent
   to process the data you upload, for complying with applicable privacy, employment,
   anti-discrimination and AI regulations (for example GDPR, CCPA/CPRA, the EU AI Act and local
   labour law), and for your organisation's policies, including any obligation to consult works
   councils or employee representatives. Privacy controls in this app (PII masking, small-group
   suppression) reduce risk but do not guarantee anonymity.

6. **Communicating results.** When sharing outputs, state that they are automated estimates,
   describe the method used, and keep human review in the loop.

7. **No warranty.** The software and its outputs are provided "as is", without warranty of any kind,
   express or implied, including fitness for a particular purpose. To the maximum extent permitted
   by law, the authors and operators accept no liability for decisions made or actions taken based
   on its outputs. This notice is general information, not legal advice; consult your legal or
   compliance team for your specific use.
"""

LEGAL_NOTICE_PLAIN = (
    "IMPORTANT NOTICE: All results are automated, probabilistic estimates intended to support - not "
    "replace - human judgement. They may be inaccurate or biased. Verify against the original "
    "responses before acting. Do not use them as the sole or primary basis for decisions about "
    "individuals (e.g. employment decisions). Users are responsible for lawful data processing and "
    "regulatory compliance. Provided 'as is' without warranty; not legal advice."
)
