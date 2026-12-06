# User guide

This guide follows the workflow shown on the Home page:
**Import → Explore → Analyze sentiment → Discover topics → Generate insights → Export**.

## 1. Import data (Data import)

1. Choose a **Data source**:
   - **Sample dataset:** seven synthetic datasets (employee engagement, exit interviews, customer
     feedback, product reviews, suggestions, training evaluations, mixed English/Spanish).
   - **File upload:** `.xlsx` (pick the worksheet), `.csv`, or `.txt` (choose whether each *line*,
     *paragraph* or the *entire text* is one response).
   - **Paste text:** paste responses directly and choose the same split option.
   - **Snowflake table:** available when the administrator has configured Snowflake. Only objects
     your role can read are listed.
2. Map your columns:
   - **Text column(s):** the open-ended responses. If you pick several, choose **Combine** (one text
     per record) or **Analyze separately** (one row per record and column).
   - **Unique identifier** (optional): a row ID is generated if you leave it empty.
   - **Date column** (optional): enables trend charts.
   - **Demographic / categorical variables:** used for breakdowns and filters.
3. *(Optional)* Under **Filter observations**, keep only some groups or draw a random sample. This is
   a good way to try a costly AI method on a small sample first.
4. Click **Use this dataset** and review the **Data quality assessment**. If personal information is
   detected, enable masking in the next step.

## 2. Preprocess (Text preprocessing)

The defaults work well for most data, so you can skip this step. There are two pipelines:

- The **Sentiment pipeline** is light on purpose. The app warns you if you remove signals that
  sentiment engines rely on, such as negations, punctuation or capitalisation.
- The **Topic pipeline** removes stopwords, punctuation and numbers so that topics reflect content.

Click **Apply preprocessing** and compare the original and processed text side by side. Changing
preprocessing clears earlier sentiment and topic results so that everything stays consistent.

## 3. Explore (Exploratory text analysis)

Pick a view: Overview, Words, Bigrams, Trigrams, Word cloud or Phrases. Use **Display options** to set
the number of terms, minimum frequency, stopwords, colour and title prefix. **Click a bar**, or
choose a term from the list, to read the responses that contain it.

## 4. Analyze sentiment (Sentiment analysis)

1. Choose an **engine**. Open *About …* to see its languages, scoring, strengths and limitations.
   - With Spanish or mixed-language data and no Snowflake, use **VADER + Spanish & domain lexicon**.
   - Cortex engines are context-aware but consume credits. Tick the consent box and confirm the cost
     notice to run them.
2. Choose **All**, **Sample** or **Current filter**, then click **Run sentiment analysis**.
3. Adjust the **thresholds** and **Mixed handling** if needed. Labels update immediately without
   rescoring.
4. Explore the dashboard: Distribution (click a bar to drill down), By group, Over time, Heatmap and
   Responses (most positive and most negative).

**Net Sentiment Score** = % positive − % negative, on a scale from −100 to +100.

## 5. Aspect-based sentiment (advanced)

1. Review the suggested **aspects and keywords** table. Add, edit or delete rows. You can also ask
   for suggestions from the data or from Cortex AI.
2. Choose the **Local lexicon** or **Cortex AI_SENTIMENT** engine (Cortex accepts up to 10 aspects)
   and click **Run**.
3. Use **Review and consolidate** to merge aspects (type the target name) or drop them (type
   `(drop)`).
4. Read the aspect matrix and heatmaps, then review the supporting text for any aspect.

## 6. Discover topics (Topic modeling)

1. **Configure & run:** choose LDA, NMF, Semantic or AI thematic analysis, set the number of topics
   and the parameters, then click **Run topic model**.
2. **Optimize number of topics** *(optional)*: evaluate a range of k values and read the
   recommendation and the trade-offs. Click **Use k = …** to apply the recommendation.
3. **Results & editing:**
   - Rename topics, edit descriptions and hide topics directly in the table.
   - Generate names with Cortex if it is available.
   - Merge topics, reassign individual responses, and set a minimum assignment strength (weaker
     responses move to *Other / Unassigned*).
   - The **Audit** section shows what changed compared with the original model.
4. **Visualizations:** choose from 11 charts. Charts based on dimensionality reduction are labelled
   as approximations.

## 7. Generate insights (Sentiment & topic insights)

The **Topic priority matrix** plots prevalence against average sentiment. Move the threshold
sliders to redefine the quadrants:

- **Strengths:** high prevalence and positive sentiment.
- **Emerging Strengths:** low prevalence and positive sentiment.
- **Priority Concerns:** high prevalence and negative sentiment.
- **Emerging Concerns:** low prevalence and negative sentiment.

Below the matrix you'll find sentiment by topic, heatmaps, demographic splits, trends, a Sankey
diagram and a drill-down to individual responses.

## 8. AI executive summary

Choose the report type, language, tone, audience and length, and pick an engine:

- **Deterministic (no AI)** is always available.
- **Cortex models** write prose from the computed facts.

After generation, the app checks every number in the report against the facts and flags any that
don't match. You can edit the text before downloading it.

## 9. Export

Choose whether to export only filtered rows, mask PII, or exclude raw text. Then download:

- an Excel workbook with one sheet per table,
- a CSV of any table,
- a JSON file with all parameters,
- an interactive HTML report,
- a PDF report.

For a single chart, use the camera icon (PNG or SVG, set in Settings → Charts) or the
**Interactive HTML** button below it.

## Global filters

Open **Global filters** in the sidebar to filter by date, demographic variables, sentiment, score,
topic, language, length and keywords. Filters change what is *shown* on every page; they never
retrain models. To retrain on a subset, choose **Current filter** as the scope when you run an
analysis. Use **Reset all filters** to clear them.

## Settings & methodology

- **Privacy:** set the minimum reporting group size, turn verbatim access on or off, mask PII on
  screen, enter the reviewer passcode, and clear all session data.
- **Charts:** set the theme, palette, fonts, size, legend, labels, decimals, sorting, maximum
  categories and download format. You can save and load preferences as JSON.
- **Snowflake:** see the connection status, the functions and models that are available, the
  consent switch and the cost rate.
- **Audit log:** a list of analytical events; raw text is never logged.
- **Methodology:** full documentation of the methods.

## Troubleshooting

| Symptom | What to do |
|---|---|
| "No data loaded yet" | Load data on the Data import page. Opening a page URL directly starts a new session. |
| Cortex engines missing | Snowflake secrets aren't configured, or the role lacks `SNOWFLAKE.CORTEX_USER`. Check Settings → Snowflake. |
| "Groups suppressed" messages | Lower the minimum reporting group size in Settings, if your privacy policy allows it. |
| HDBSCAN finds no topics | Lower **Min cluster size**, or use K-means. |
| The app is slow on large files | Use **Random sample size** during import, or the **Sample** scope on analysis pages. |
