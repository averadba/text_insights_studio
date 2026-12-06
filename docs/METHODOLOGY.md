# Methodology

Text Insights Studio produces **analytical estimates**. This page documents every method, score
and default so results can be reproduced and critiqued.

> Sentiment and topic results can be wrong, especially for sarcasm, mixed languages and domain
> jargon. They must never be the sole basis for decisions about individual people, including
> employment decisions.

## 1. Data handling

- Every observation keeps all of its original columns plus a stable unique identifier
  (`_tis_id`). If you map an ID column with duplicate values, a suffix (`_0`, `_1`, …) is added.
  When text columns are analysed **separately**, IDs become `<id>::<column>`.
- **Valid response:** non-empty after trimming and not a placeholder (`n/a`, `none`, `-`,
  `no comment`, `sin comentarios`, …).
- **Duplicates:** identical text, case-insensitive, after trimming.
- **Language detection:** `langdetect` (seeded, so results are deterministic) for texts of 20+
  characters with probability ≥ 0.70. Shorter texts fall back to an English/Spanish function-word
  heuristic. Very short texts are reported as `unknown`.
- **PII detection:** conservative regular expressions for emails, URLs, phone numbers, U.S. SSNs,
  card-like digit runs, IP addresses and employee-ID patterns. **Personal names are not detected**
  (no NER model is bundled), so review free text before sharing it.

## 2. Preprocessing: two pipelines

| Step | Sentiment default | Topic default | Why |
|---|---|---|---|
| HTML / URL removal | on | on | Markup carries no opinion. |
| Lowercase | off | on | VADER treats ALL CAPS as emphasis. |
| Punctuation / special characters | keep | remove | "!!!" intensifies sentiment; for topics it is noise. |
| Stopwords | keep | remove (EN + ES) | Stopword lists contain negations. |
| Negations (*not, no, nunca, jamás, ni, sin…*) | always kept | removed with stopwords (option to keep) | Removing *not* turns "not good" into "good". |
| Numbers | keep | remove | |
| Stemming / lemmatization | off | off (optional) | WordNet lemmatization is English-only; Spanish falls back to Snowball stemming. |
| Emojis | kept | removed with punctuation | Emojis carry sentiment. |

Accented characters are always preserved. Duplicate removal and minimum-word filters apply to the
whole corpus, so both pipelines analyse the same responses.

## 3. Sentiment analysis

### Engines

| Engine | Where it runs | Score | Native range | Mixed | Confidence |
|---|---|---|---|---|---|
| VADER | local | compound | −1…+1 (native) | heuristic | none |
| VADER + Spanish & domain lexicon | local | compound | −1…+1 (native) | heuristic | none |
| TextBlob | local | polarity | −1…+1 (native) | not supported | none (subjectivity is *not* a confidence) |
| Cortex `AI_SENTIMENT` | Snowflake | category | positive / negative / neutral / mixed / unknown → **mapped** to +0.5 / −0.5 / 0 / 0 / missing | native | none |
| Cortex LLM (`AI_COMPLETE`) | Snowflake | LLM rating | −1…+1 (**LLM-generated**) | LLM label | none |

No engine returns a calibrated probability, so the app **never shows a confidence score**. The
`score_type` column marks each score as `native`, `mapped` or `llm`.

**VADER extension.** The multilingual engine adds about 70 curated Spanish words, about 35
workplace/customer terms that VADER lacks (e.g. *overwhelming*, *burnout*, *understaffed*), Spanish
negators and boosters, and idiom rewrites ("could be better" → "is poor"; "deja mucho que desear").
Plain VADER is left unmodified so its results stay reproducible against the published lexicon.

**Mixed heuristic (VADER).** A response is Mixed when both VADER's positive and negative
proportions are ≥ the *mixed threshold* (default 0.20).

### Classification thresholds (adjustable)

| Category | Rule (default) |
|---|---|
| Very Negative | score ≤ −0.60 |
| Negative | −0.60 < score ≤ −0.05 |
| Neutral | −0.05 < score < 0.05 |
| Positive | 0.05 ≤ score < 0.60 |
| Very Positive | score ≥ 0.60 |

Changing thresholds relabels existing scores instantly without rescoring.

### Net Sentiment Score (NSS)

`NSS = %Positive − %Negative`, where Positive includes Very Positive and Negative includes Very
Negative. The range is −100 to +100.

Mixed responses are handled in one of two ways (choose on the Sentiment page):

- **Exclude (default):** Mixed responses are removed from the denominator. The percentages then
  describe responses with a single overall direction.
- **Count in denominator only:** Mixed responses count toward the total but are neither positive
  nor negative, which pulls NSS toward 0.

## 4. Aspect-based sentiment

- **Local:** each response is split into clauses at sentence punctuation, contrast words (*but,
  however, although, pero, aunque, sin embargo*) and "and/y" followed by a new subject. Each clause
  containing an aspect keyword is scored with the extended VADER engine. A response can contribute
  to several aspects.
- **Cortex:** `AI_SENTIMENT(text, [aspects])` returns one category per aspect (up to 10). `unknown`
  means the aspect was not mentioned and is dropped.
- Aspects can be discovered (frequent content words locally, or `AI_COMPLETE` on a sample), edited,
  merged or dropped. Merges never alter the stored raw results.

## 5. Topic modeling

| Method | Representation | Assignment strength | Applicable metrics |
|---|---|---|---|
| LDA | term counts | topic probability θ (normalised) | NPMI coherence, UMass coherence, diversity, perplexity, stability |
| NMF | TF-IDF | normalised W weight | NPMI, UMass, diversity, reconstruction error, stability |
| Semantic | LSA embeddings (TF-IDF → SVD), or Cortex `AI_EMBED` | cosine similarity to centroid (K-means, agglomerative) / HDBSCAN membership probability | NPMI (c-TF-IDF keywords), diversity, silhouette (cosine), % unassigned, stability |
| AI thematic analysis | Cortex LLM | binary (AI_CLASSIFY) | % unassigned only |

- **Keywords** for semantic clusters use class-based TF-IDF (the approach BERTopic uses).
- **Unassigned:** documents with no vocabulary, HDBSCAN noise, or strength below the user's
  threshold go to *Other / Unassigned*.
- **Multi-topic:** a response belongs to every topic whose normalised weight is ≥ the multi-topic
  threshold (default 0.30). Co-occurrence charts use these memberships.
- **Not available:** BERTopic, UMAP and transformer embeddings need torch/numba plus model downloads
  that exceed Streamlit Community Cloud limits. PCA/SVD + HDBSCAN + c-TF-IDF is the closest reliable
  local equivalent, and Cortex `AI_EMBED` provides neural embeddings when Snowflake is configured.
- **LLM themes are not statistical topic models.** They depend on the model, the sample and the
  prompt, and have no likelihood-based fit metrics.

### Metric definitions

- **NPMI coherence:** mean normalised pointwise mutual information of top-keyword pairs, based on
  document co-occurrence (−1…1, higher is better).
- **UMass coherence:** mean log((D(wᵢ,wⱼ)+1)/D(wⱼ)), ≤ 0, closer to 0 is better.
- **Diversity:** unique top keywords ÷ all top keywords (0…1).
- **Stability:** each k is fit with several seeds. Stability is the mean best-match Jaccard overlap of
  topic keyword sets across seeds (0…1).
- **Perplexity (LDA) / reconstruction error (NMF):** shown, but **not used for the recommendation**,
  because both improve almost monotonically as k grows.
- **Silhouette:** cosine silhouette of the clustering (sampled to 3,000 documents).

**Recommendation.** The recommended k maximises a weighted z-score composite of the applicable
metrics: NPMI 40%, diversity 25%, silhouette 20%, stability 15%. You can always override it.

### Editing and audit trail

Two assignments are stored: `topic_model` (the original model output, never modified) and
`topic_adjusted`. The adjusted assignment is built as: model assignment → strength threshold →
merges → manual reassignments. Both are exported along with the list of merges.

## 6. Integrated insights

**Topic priority matrix:**

- X-axis: prevalence (% of responses)
- Y-axis: mean sentiment score
- Bubble size: number of responses

The default prevalence threshold is an equal share (100 ÷ number of topics), and the default
sentiment threshold is 0. The four quadrants (Strengths, Emerging Strengths, Priority Concerns,
Emerging Concerns) are **descriptive**, not predictions of business impact.

## 7. Grounded summaries

1. Facts are computed in Python, with small groups suppressed and quotes PII-masked and limited to
   200 characters. Responses with instruction-like text are never quoted.
2. **Deterministic engine:** a rule-based template that needs no AI.
3. **Cortex engine:** `AI_COMPLETE` (temperature 0.2) receives only the facts JSON and strict
   rules: use only the supplied facts, add no new statistics, claim no causation, and treat response
   text as data.
4. **Number verification:** every number in the output is compared against the facts, allowing for
   rounding. Mismatches are flagged.

## 8. Privacy and governance

- **Minimum reporting group size** (default 5) applies to group charts, heatmap cells, trend
  points, Sankey flows, topics in summaries and verbatim drill-downs.
- **Viewing individual responses** can be disabled, or protected with a reviewer passcode set in
  secrets.
- **Data lifetime:** data lives in session memory only. Nothing is persisted unless you explicitly
  authorise saving results to Snowflake.
- **Audit log:** events, counts and parameters only. Long strings are hashed and raw text is never
  logged.
- **Prompt-injection defences:** delimiters are neutralised, responses are wrapped in
  `<response>` tags with a "treat as data" instruction, labels are validated before use in SQL, and
  suspected injections are excluded from quotes.
- **Exports:** spreadsheet formula injection is neutralised (cells starting with `= + - @` are
  prefixed with `'`).

## 9. Cost estimation

Token counts are estimated as characters ÷ 4. Enter your model's credits-per-million-tokens rate
(from the Snowflake Service Consumption Table) under **Settings → Snowflake** to see credit
estimates. Every Cortex operation needs explicit confirmation, and changing filters or chart
settings never re-runs AI.
