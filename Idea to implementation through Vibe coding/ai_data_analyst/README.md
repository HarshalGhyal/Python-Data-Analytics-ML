# AI Data Analyst

A local, human-in-the-loop **data analytics copilot** for small datasets (around
1,000 rows). It inspects a dataset before it lets you analyze it, asks you to
decide what happens to every detected problem, and only then unlocks grounded
LLM questions and a Markdown/PDF report.

The important promise:

> **Your rows never go to the LLM.** The model sees column metadata and three
> sample rows. Pandas computes every number; the model only narrates the result.

---

## Contents

1. [What it does](#what-it-does)
2. [How it works](#how-it-works)
3. [Requirements](#requirements)
4. [Quick start](#quick-start)
5. [User manual](#user-manual)
6. [Reference: issue types](#reference-issue-types)
7. [Reference: cleaning actions](#reference-cleaning-actions)
8. [Configuration](#configuration)
9. [Project structure](#project-structure)
10. [Running the tests](#running-the-tests)
11. [Troubleshooting](#troubleshooting)
12. [Privacy, safety, and honest limits](#privacy-safety-and-honest-limits)
13. [Known limitations](#known-limitations)
14. [Sample dataset](#sample-dataset)

---

## What it does

| Stage | What happens |
|---|---|
| **Load** | CSV, Excel (`.xlsx` / `.xlsm` / `.xls`), SQLite, or MySQL into pandas. CSV encodings are detected automatically (`utf-8-sig` → `cp932` → `charset-normalizer`). |
| **Check** | Detects missing values, exact duplicates, duplicate keys, placeholder strings (`N/A`, `?`, …), negative values, invalid dates, future dates, and IQR outliers. |
| **Decide** | Shows the rule, the affected-row count, and sample rows for every issue. **Nothing is changed without a decision**, and "leave it unchanged" is a valid decision. |
| **Clean** | Applies the decisions in a fixed order, records one audit-log entry per decision, then re-runs the check on the cleaned data. |
| **Ask** | A local LLM (Ollama) writes pandas code from a schema card, the code is validated and executed against a copy of the data, and the model narrates only the computed numbers. |
| **Export** | One Markdown file and one PDF containing the overview, detected issues, cleaning decisions, remaining issues, questions, answers, tables, and saved charts. |

Analytics stays locked until cleaning has been applied. That gate lives in
`src/state.py`, not in the UI, so a missing widget cannot unlock the LLM.

---

## How it works

```
             +------------------+
  file/DB -> |  src/loaders.py  | -> DataFrame
             +------------------+
                      |
                      v
             +------------------+      Issue objects
             | src/profiler.py  | --------------------+
             +------------------+                     |
                      |                               v
                      |                    +-----------------------+
                      |                    |  your decisions (UI)  |
                      |                    +-----------------------+
                      |                               |
                      v                               v
             +------------------+          +------------------+
             |  src/state.py    |  gate -> | src/cleaner.py   |
             | phase machine    |          +------------------+
             +------------------+                   |
                      |                               v
                      |                     cleaned DataFrame
                      |                     + audit log
                      v
             +------------------+      +-------------------+
             | src/llm_engine.py| ---> | src/executor.py   |
             | prompt + narrate |      | AST + builtins    |
             +------------------+      +-------------------+
                      |                               |
                      v                               v
               QARecord (answer,            AnalysisResult
               code, result)                (scalars, tables,
                      |                      PNG paths)
                      |                               |
                      |                 +-------------+-------------+
                      |                 |                           |
                      |                 v                           v
                      |       +------------------+        +-------------------+
                      |       | src/visualizer.py|        |  src/reporter.py  |
                      |       | screen charts    |        |  Markdown + PDF   |
                      |       | (not exported)   |        +-------------------+
                      |       +------------------+
                      |
                      +--------------------------------> included in the report
```

The phase machine is:

```
empty -> loaded -> profiled -> cleaned
```

`can_analyze` is true only in `cleaned`. Trying to add a Q&A record earlier
raises an error instead of silently working.

---

## Requirements

- **Python 3.11 or newer** (developed and tested on Python 3.13).
- **pip** and the packages in `requirements.txt`.
- **Ollama** (only for the "Ask questions" stage). Cleaning, charts from
  computed results, and report export work without it.
- A local model that fits your machine. The default is
  `qwen2.5-coder:3b`, which runs on roughly 4 GB of VRAM.
- Windows, macOS, or Linux. The instructions below show Windows PowerShell
  first, with bash equivalents where useful.

Disk/network note: MySQL access needs a reachable MySQL server and
`mysql-connector-python` (already in `requirements.txt`). SQLite needs only the
standard library.

---

## Quick start

### 1. Open the project folder

```powershell
cd "C:\Users\HP\OneDrive\ドキュメント\Default Project\ai_data_analyst"
```

### 2. Create a virtual environment and install

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If PowerShell blocks activation, allow it for this shell only:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Create the configuration file

```powershell
Copy-Item .env.example .env
```

The defaults work with a local Ollama install. Open `.env` only if you need to
change the endpoint, model, or MySQL details.

### 4. Start Ollama (needed for questions only)

Install Ollama from <https://ollama.com>, then in a separate terminal:

```powershell
ollama serve
ollama pull qwen2.5-coder:3b
```

Check that it answers:

```powershell
curl http://localhost:11434/v1/models
```

If `ollama serve` says the port is already in use, Ollama is already running.

### 5. Start the app

```powershell
streamlit run app.py
```

Streamlit opens <http://localhost:8501>. Keep the terminal open; closing it
stops the app.

### 6. First run with the bundled sample

1. In the sidebar choose **CSV / Excel file**.
2. Upload `sample_data/messy_sales_1000.csv`.
3. Set **Primary key** to `order_id`.
4. Click **Run data check**.
5. Decide every issue and click **Apply cleaning**.
6. Ask a question such as *"What is the total revenue by region?"*.
7. Click **Generate Markdown + PDF** and download both files.

---

## User manual

### The layout

- **Sidebar** — data source, session status, and **Start over**.
- **Main area** — data preview, then the stages for the current phase.
- Stage headers are numbered: `1. Data source`, `2. Check the data`,
  `3. Cleaning summary`, `4. Ask questions`, `5. Export report`.

### Step 1 — Choose a data source

#### CSV / Excel file

1. Select **CSV / Excel file** in the sidebar.
2. Click **Choose a CSV or Excel file** and pick a file.
   - Maximum size is **50 MB** (`maxUploadSize` in `.streamlit/config.toml`).
   - Supported: `.csv`, `.xlsx`, `.xlsm`, `.xls`.
3. For a workbook, choose a **Sheet**.
4. Click **Load dataset**.

CSV encoding is detected automatically. The loader treats only empty cells as
missing (`keep_default_na=False, na_values=[""]`), so a literal `N/A` survives
to be reported as a placeholder instead of disappearing.

#### SQLite database

1. Select **SQLite database**.
2. Enter the full path to the `.db` file.
3. Click **List tables**, choose a table, then click **Load table**.

#### MySQL database

1. Select **MySQL database**.
2. Fill in **Host**, **Port**, **User**, **Password**, and **Database**.
   Values from `.env` are pre-filled when present.
3. Click **List tables**, choose a table, then click **Load table**.

The password is used for the connection but is not shown in logs or the
session summary.

After a successful load you see a preview (first 20 rows by default, with a
**Show all rows** toggle) and the **Session** panel with the phase, row counts,
column count, issue counts, and number of answered questions.

### Step 2 — Check the data

Open **Data check options**:

| Option | Meaning | Default |
|---|---|---|
| **Primary key** | A column that should be unique. Key duplicates are only checked when this is set. | `(none)` |
| **Date columns** | Columns to treat as dates. Leave empty to auto-detect by name and content. | empty (auto) |
| **Columns that must not be negative** | Numeric columns where a negative value is invalid. Leave empty to auto-detect by name (`price`, `quantity`, `revenue`, …). | empty (auto) |
| **Placeholder tokens** | Comma-separated strings that mean "no value", such as `N/A` or `?`. The default list comes from the profiler. | profiler default |
| **Outlier IQR factor** | How far outside the interquartile range a value must be to count as extreme. `3.0` flags only extreme values; `1.5` is the textbook default and flags much more. | `3.0` |

Click **Run data check**.

Notes:

- Re-running the check **discards the decisions currently on screen**. That is
  intentional: the issues may have changed.
- The reference date ("today" for future-date detection) is captured when you
  run the check, so re-running it on the same day gives the same answer.
- On the bundled sample with `order_id` as the primary key, the check finds
  **19 issue groups**.

### Step 3 — Decide on each issue

Each issue is an expander labeled with its ID and message, for example
`NULL-revenue - 24 missing values in 'revenue' (2.4% of rows)`.

Inside an expander you see:

- The issue kind, severity, number of affected rows, and columns.
- The detection rule, for example `value < 0`.
- A small table of sample rows (up to five).
- A **What should happen?** dropdown.

The dropdown starts at **(choose an action)**. An issue with no choice is
**not** decided, and **Apply cleaning** stays disabled until every issue has a
decision. Choosing **Leave it unchanged** *is* a decision, so you are never
forced to modify data you want to keep.

If you choose **Fill with a constant value**, an extra input appears:

- Numeric column: enter a finite number.
- Text column: enter any non-empty text, for example `Unknown`.

The **Apply cleaning** button unlocks only when no issues are undecided. A
warning lists the issue IDs that still need a decision.

If the check finds **no issues**, a **Continue to analysis** button appears
instead.

### Step 4 — Review the cleaning summary

After applying, the page shows:

- **Rows before**, **Rows after**, and the number of **remaining issue groups**
  (or "not re-checked" if the automatic post-clean check failed).
- **Audit log** — one row per applied decision:
  `Step`, `Action`, `Issue`, `Rows affected`, `Message`, `Your note`.
- **Remaining issues** — the result of re-running the same check on the cleaned
  data. These are reported, not automatically fixed.

Things worth knowing:

- Decisions are applied in a fixed order: row drops and duplicate handling
  first, then normalization (`replace_with_nan`, `clip`), then imputation, then
  flags and skips. The audit log follows that execution order, not the order the
  issues appeared on screen.
- `replace_with_nan` can create new missing values; the post-clean check will
  show them.
- `flag_only` adds a `flag_<issue_id>` column. Flag columns are audit
  bookkeeping: they are excluded from the post-clean check and from the schema
  the LLM sees.
- There is no second cleaning pass in this version. If remaining issues bother
  you, click **Start over**, adjust the decisions, and apply again.

### Step 5 — Ask questions

Analytics is available only in the `cleaned` phase. Type a question and click
**Ask**.

Good questions are specific and use real column names:

- `What is the total revenue?`
- `What is the total revenue by region?`
- `Which product category has the highest average unit price?`
- `How many orders were placed per month? Plot the result.`
- `What is the average quantity for orders paid by credit card?`

What happens behind the button:

1. The app builds a **schema card**: column names, data types, null counts,
   basic statistics (min/max/mean/median or top categories), and **three sample
   rows**. The full table is not sent.
2. The LLM replies with JSON containing `code` and `explanation`.
3. The code must pass an AST allowlist and runs in a restricted namespace with
   `df`, `pd`, `np`, `plt`, and `save_chart`. Imports, file reads/writes, and
   dunder access are rejected.
4. If execution fails, the error is sent back to the model for up to two repair
   attempts.
5. The computed `result` is narrated by the model using only those numbers and
   tables.

The screen then shows, for each question:

- The answer text.
- **Computed values** (scalars).
- Each returned table.
- Automatically chosen charts (Plotly): date + numeric → line,
  category + numeric → bar, two or more numeric → scatter, one numeric →
  bar by row.
- Any PNG saved by the generated code via `save_chart`.
- An expander with the generated code.

The report includes scalars, tables, and `save_chart` PNGs. The automatic
Plotly charts are a screen aid and are **not** embedded in the PDF or Markdown.

### Step 6 — Export the report

Click **Generate Markdown + PDF**. Both files are written to
`outputs/reports/` with a timestamped name, and download buttons appear.

The report contains:

1. Dataset overview (rows before/after, columns, issue counts, questions).
2. Detected data issues before cleaning.
3. Cleaning decisions applied.
4. Issues remaining after cleaning (or an explicit "not re-checked" note).
5. Questions and answers, with computed values, tables, chart images, and a
   code appendix.

Markdown chart links are relative (`../charts/<file>.png`), so keep the
`outputs/` folder structure together when moving the report.

### Start over

The sidebar's **Start over** button clears the dataset, issues, decisions,
audit log, questions, and report paths. It does not delete files already
written to `outputs/reports/`.

---

## Reference: issue types

| Kind | Meaning | Typical detection rule |
|---|---|---|
| `missing` | A real empty cell (`NaN`). | `isna()` |
| `duplicate` (exact) | A row identical to an earlier row. | `duplicated()` |
| `duplicate` (key) | A non-null primary-key value appears more than once. | `duplicated(subset=[key])` |
| `placeholder` | A string such as `N/A`, `?`, `null`, `-` used as a fake blank. | value is in the token list |
| `negative_value` | A value below zero in a column that should not be negative. | `value < 0` |
| `invalid_date` | A non-empty cell that cannot be parsed as a date. | `pd.to_datetime(..., errors="coerce")` is `NaT` |
| `future_date` | A date later than the reference "today". | `date > today` |
| `outlier` | A numeric value far outside the interquartile range. | below `Q1 - factor*IQR` or above `Q3 + factor*IQR` |

IDs are deterministic, for example `NULL-revenue`, `DUP-key-order-id`,
`DATE-FUTURE-order-date`, or `OUTLIER-quantity`.

---

## Reference: cleaning actions

| Action | What it does | Good for |
|---|---|---|
| `drop_rows` | Removes the affected rows. | Rows that are unusable. |
| `impute_median` | Fills target cells with the column median. | Skewed numeric columns. |
| `impute_mean` | Fills target cells with the column mean. | Roughly symmetric numeric columns. |
| `impute_mode` | Fills with the most frequent value. | Text, categories, and dates. |
| `impute_constant` | Fills with a value you provide. | `"Unknown"`, `0`, a fixed date. |
| `keep_first` | Keeps the first row of each duplicate group. | Exact and key duplicates. |
| `keep_last` | Keeps the last row of each duplicate group. | When the newest record should win. |
| `replace_with_nan` | Marks the value as missing. | Placeholders, bad dates, values you want to handle later. |
| `clip` | Negatives → `0`; outliers → the IQR fences. | Keeping the row but removing the extreme value. |
| `flag_only` | Adds a boolean `flag_<issue>` column; data is untouched. | Preserving evidence for review. |
| `skip` | Changes nothing. | When the "issue" is legitimate. |

`skip` is a complete decision. Use it deliberately; the issue will still appear
in the "before cleaning" section and, if it remains, in the post-clean check.

---

## Configuration

### `.env`

| Variable | Purpose | Default |
|---|---|---|
| `OLLAMA_BASE_URL` | OpenAI-compatible endpoint used for all LLM calls. | `http://localhost:11434/v1` |
| `OLLAMA_MODEL` | Model that writes pandas code. | `qwen2.5-coder:3b` |
| `OLLAMA_CHAT_MODEL` | Model that writes the final short answer. | same as `OLLAMA_MODEL` |
| `LLM_TEMPERATURE` | Sampling temperature. `0` is best for code. | `0` |
| `OPENAI_API_KEY` | API key sent to the endpoint above. Ollama ignores the value. | `ollama` |
| `MYSQL_HOST` | MySQL host pre-filled in the UI. | empty |
| `MYSQL_PORT` | MySQL port. | `3306` |
| `MYSQL_USER` | MySQL user. | empty |
| `MYSQL_PASSWORD` | MySQL password. | empty |
| `MYSQL_DATABASE` | MySQL database. | empty |

Important: the app always connects to `OLLAMA_BASE_URL`. `OPENAI_API_KEY` is
only the key, not a provider switch. To use a cloud OpenAI-compatible endpoint,
point `OLLAMA_BASE_URL` at that endpoint, set `OPENAI_API_KEY` to your real key,
and set `OLLAMA_MODEL` / `OLLAMA_CHAT_MODEL` to model names that endpoint
accepts. Ollama is the default and keeps data local.

### `.streamlit/config.toml`

- `server.maxUploadSize = 50` (megabytes).
- Light theme colors.

### Output folders

| Folder | Contents |
|---|---|
| `outputs/charts/` | PNGs saved by generated analysis code. |
| `outputs/reports/` | Generated Markdown and PDF reports. |

Generated files are ignored by git except for `.gitkeep` placeholders.

---

## Project structure

```
ai_data_analyst/
├── app.py                     Streamlit UI and stage wiring
├── requirements.txt
├── .env / .env.example        LLM and MySQL settings
├── .streamlit/config.toml     Upload limit and theme
├── README.md
├── src/
│   ├── __init__.py
│   ├── schemas.py             Shared Pydantic contracts
│   ├── loaders.py             CSV / Excel / SQLite / MySQL loaders
│   ├── profiler.py            Issue detection (read-only)
│   ├── cleaner.py             Applies decisions, writes the audit log
│   ├── executor.py            AST validation and safe execution
│   ├── llm_engine.py          Prompting, repair loop, grounded narration
│   ├── visualizer.py          Chart selection and formatting
│   ├── reporter.py            Markdown and PDF builders
│   └── state.py               Session state and phase gates
├── sample_data/
│   ├── generate_sample_data.py
│   ├── messy_sales_1000.csv
│   └── messy_sales_1000.truth.json
├── tests/
│   ├── conftest.py
│   └── test_pipeline.py
└── outputs/
    ├── charts/
    └── reports/
```

Every `src` module has a self-test at the bottom. Run one with, for example:

```powershell
python -m src.profiler
```

That runs assertions and prints a short summary; it does not start the UI.

---

## Running the tests

### Integration tests (no LLM required)

```powershell
python -m pytest tests -q
```

Expected:

```
3 passed
```

The integration test loads the real 1,000-row sample, profiles it, applies
sensible decisions, re-profiles the cleaned frame, checks the session gates,
and builds a real Markdown and PDF in a temporary folder.

### Individual module self-tests

```powershell
python -m src.schemas
python -m src.loaders
python -m src.profiler
python -m src.cleaner
python -m src.executor
python -m src.visualizer
python -m src.reporter
python -m src.state
```

`python -m src.llm_engine` is an optional live test: it needs Ollama running
with `qwen2.5-coder:3b` installed and actually generates and executes code.

The reporter self-test writes a real chart and report into `outputs/`.

---

## Troubleshooting

### "Connection refused" or a hanging question

Ollama is not reachable.

```powershell
ollama serve
ollama list
curl http://localhost:11434/v1/models
```

If you changed `OLLAMA_BASE_URL`, make sure it ends with `/v1` for Ollama's
OpenAI-compatible API.

### "model not found"

```powershell
ollama pull qwen2.5-coder:3b
```

Or set `OLLAMA_MODEL` and `OLLAMA_CHAT_MODEL` in `.env` to a model listed by
`ollama list`.

### Questions are very slow or time out

The LLM client timeout is 180 seconds. A 3B model on a CPU can take a while.
Keep questions narrow, close other GPU-heavy apps, or use a smaller/simpler
question. Code generation quality improves noticeably with a larger coder
model if your hardware allows it.

### The model writes code that fails

The executor repairs execution errors up to two times. If it still fails:

- Use the exact column names shown in the preview.
- Ask for one thing at a time ("total revenue by region", not a whole
  dashboard).
- Avoid questions that need outside data or web access.
- Check the generated-code expander to see what was attempted.

The app never crashes on bad generated code; it returns a failed result with
the error.

### "Unsupported file type" when uploading

Only `.csv`, `.xlsx`, `.xlsm`, and `.xls` are accepted. Old `.xls` files need
`xlrd`, which is already installed. Password-protected workbooks are not
supported.

### Excel file has no sheets

The workbook is empty, corrupt, or not a real Excel file. Open it in Excel or
LibreOffice first to confirm.

### CSV text looks garbled

The loader tries UTF-8, then CP932, then automatic detection. If a file uses an
unusual encoding, save it as UTF-8 and upload again.

### MySQL fails to connect

- Confirm the server is running and reachable from this machine.
- Check host, port, user, password, and database name.
- The driver is `mysql-connector-python`; it is included in
  `requirements.txt`.
- Network firewalls and VPNs can block port 3306.

### Upload fails: file too large

Raise `maxUploadSize` in `.streamlit/config.toml` and restart Streamlit.

Use `streamlit run app.py` again after changing configuration.

### PDF has no charts

The PDF embeds PNGs produced by `save_chart` in generated code. If the model
returned only tables, the on-screen Plotly chart is not written to disk. Ask
explicitly: *"Plot the revenue by region and save the chart."* Also check the
generated code for a `save_chart(...)` call.

Charts in the Markdown are relative links to `outputs/charts/`; moving only the
`.md` file will break them.

### The report says "not re-checked"

The automatic post-clean check failed (rare). The cleaning itself was still
applied. The report includes a note instead of pretending the data is clean.
Check the terminal for the error and run the app again.

### Streamlit widgets behave strangely after switching datasets

The app clears issue widgets when a new dataset is loaded or the check is
re-run. If a stale choice ever appears, click **Start over** and load again.

### PowerShell will not activate the virtual environment

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### `pytest` is not recognized

Use the module form:

```powershell
python -m pytest tests -q
```

---

## Privacy, safety, and honest limits

### What leaves the machine

By default, **nothing**. All LLM calls go to
`http://localhost:11434/v1` (Ollama on the same machine).

The prompt sent to the model contains:

- the question,
- column names, dtypes, null counts, basic statistics, and the most common
  values in text columns,
- exactly **three sample rows**,
- the computed result for narration.

It does **not** contain the full dataset, and it never contains file contents
from the original upload.

If you point `OLLAMA_BASE_URL` at a remote endpoint, those schema cards and
computed results leave your machine. The rows still do not.

### What the executor allows

- Only names `df`, `pd`, `np`, `plt`, and `save_chart` are provided.
- Imports are rejected.
- File reads/writes and `to_csv`, `to_json`, `read_csv`, `savefig` are
  rejected.
- Dunder attributes are rejected.
- The code runs against a deep copy of the DataFrame.
- `save_chart` is the only approved writer, and it writes into
  `outputs/charts/`.

### What this is not

This is **not a hardened security sandbox** for hostile code. It is a
constrained local analytics helper that reduces accidental damage from a small
model's mistakes. Run it on data and questions you trust, on your own machine,
and review the generated code when the answer matters.

The model can still be wrong. That is why:

- pandas computes the numbers,
- the narration is instructed to use only those numbers,
- the generated code is shown to you,
- every cleaning step is logged.

---

## Known limitations

- **One cleaning pass.** After cleaning, issues found by the post-clean check
  are reported but cannot be cleaned in the same session. Start over with
  different decisions if needed.
- **No multi-round audit history.** A second cleaning run replaces the previous
  log rather than appending to it.
- **Single-user, local UI.** There is no login, multi-user session isolation, or
  server deployment hardening.
- **PDF fonts are Latin-only.** Non-Latin text may not render in the PDF even if
  it appears correctly in the app.
- **Plotly is screen-only.** The PDF and Markdown embed Matplotlib PNGs saved by
  `save_chart`; automatic Plotly charts are not embedded.
- **MySQL needs an external server.** The prototype does not create or manage
  databases.
- **Optimized for around 1,000 rows.** Larger files work but the preview and
  profiling become slower, and the upload cap is 50 MB.
- **LLM quality depends on the model.** A 3B model is chosen to fit small GPUs;
  complex questions may need a larger model.

---

## Sample dataset

`sample_data/messy_sales_1000.csv` contains 1,000 seeded sales rows with 11
columns and a known set of defects:

- 8 exact duplicate rows and 15 duplicate `order_id` values,
- 15 placeholder values,
- missing values across text and numeric columns,
- negative quantity, unit price, and revenue values,
- 3 invalid dates and 4 future dates,
- extreme quantity and revenue outliers.

`sample_data/messy_sales_1000.truth.json` records the authoritative counts and
row labels. The integration test uses it for the detection assertions.

Regenerate the sample (fixed seed) with:

```powershell
python sample_data/generate_sample_data.py
```

The generator stamps "today" into the data. If you regenerate it on a later
date, update the pinned date in `tests/test_pipeline.py` (and expect the future
date rows to be relative to the new run date).

---

## License

No license has been chosen for this prototype. Treat it as private,
all-rights-reserved until you add one.
