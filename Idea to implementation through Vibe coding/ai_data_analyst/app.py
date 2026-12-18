"""
app.py
======
TASK: The Streamlit screen that wires the whole prototype together.

Flow (enforced by src/state.py):
    1. Load      CSV / Excel / SQLite / MySQL -> DataFrame
    2. Check     profile -> list of Issue objects
    3. Decide    the human picks one action per issue
    4. Clean     apply the decisions -> cleaned DataFrame + audit log
    5. Ask       grounded LLM questions (schema card only, never raw rows)
    6. Export    Markdown + PDF report

Why the UI is split into small functions:
- Each stage can be read on its own.
- The phase gates live in SessionState, not in this file, so a missing UI
  check cannot accidentally unlock the LLM.

Run from the project root:
    streamlit run app.py
"""

# TASK 1: Make the project importable no matter where Streamlit was launched.
import math
import os
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import streamlit as st

from src.cleaner import apply_decisions
from src.insights import build_story_document, extract_insights
from src.llm_engine import answer_question, generate_story_narrative
from src.loaders import (
    list_excel_sheets,
    list_mysql_tables,
    list_sqlite_tables,
    load_csv,
    load_excel,
    load_mysql,
    load_sqlite,
)
from src.profiler import DEFAULT_PLACEHOLDER_TOKENS, detect_issues
from src.reporter import (
    REPORTS_DIR,
    build_pdf,
    build_story_pdf,
    write_markdown,
    write_story_markdown,
)
from src.schemas import CleaningDecision, DatasetInsights, Issue
from src.state import SessionState
from src.visualizer import (
    build_figure,
    build_figures,
    ensure_result_charts,
    format_scalars,
    suggest_chart,
    table_to_frame,
)


# TASK 2: Friendly labels for the action values stored in decisions.
# The enum stays technical; only the screen uses human words.
ACTION_LABELS = {
    "drop_rows": "Drop the affected rows",
    "impute_median": "Fill with the median",
    "impute_mean": "Fill with the mean",
    "impute_mode": "Fill with the most common value",
    "impute_constant": "Fill with a constant value",
    "keep_first": "Keep the first duplicate",
    "keep_last": "Keep the last duplicate",
    "replace_with_nan": "Replace with empty (NaN)",
    "clip": "Clip to a valid range",
    "flag_only": "Keep the data and add a flag column",
    "skip": "Leave it unchanged",
}

ACTION_HELP = {
    "drop_rows": "Removes the rows listed above. Use when the rows are unusable.",
    "impute_median": "Robust to outliers; good for skewed numeric columns.",
    "impute_mean": "Sensitive to outliers; use only for roughly symmetric data.",
    "impute_mode": "Fills with the most frequent value; works for text and dates.",
    "impute_constant": "You provide the value, for example 'Unknown' or 0.",
    "keep_first": "Removes later duplicate rows.",
    "keep_last": "Removes earlier duplicate rows.",
    "replace_with_nan": "Marks the value as missing. A later check can fill it.",
    "clip": "Negatives go to 0; outliers go to the IQR fences.",
    "flag_only": "Adds a boolean flag_<issue> column; data is not changed.",
    "skip": "Keeps the issue as-is. It will still be reported.",
}

PLACEHOLDER_DEFAULT = ", ".join(sorted(DEFAULT_PLACEHOLDER_TOKENS))

# Temporary UI-only keys. The SessionState class owns only "ada_" keys.
SQLITE_TABLES_KEY = "ui_sqlite_tables"
MYSQL_TABLES_KEY = "ui_mysql_tables"
NOTICE_KEY = "ui_notice"
CLEAR_ISSUE_FLAG = "ui_clear_issue_widgets"
CLEAR_PROFILE_FLAG = "ui_clear_profile_widgets"


# TASK 3: Small helpers.
def _notice(message: str) -> None:
    """Queue a message that survives the st.rerun() after an action."""
    st.session_state[NOTICE_KEY] = message


def _show_notice() -> None:
    message = st.session_state.pop(NOTICE_KEY, None)
    if message:
        st.success(message)


def _dataframe_preview(frame: pd.DataFrame, key: str) -> None:
    """Show a bounded preview so a 1,000-row table stays responsive."""
    show_all = st.toggle("Show all rows", key=f"toggle_{key}")
    view = frame if show_all else frame.head(20)
    st.caption(
        f"{len(frame):,} rows x {len(frame.columns):,} columns"
        + ("" if show_all else " (showing the first 20)")
    )
    st.dataframe(view, width="stretch", hide_index=True)


def _default_constant(issue: Issue, frame: pd.DataFrame):
    """A sensible starting value for impute_constant."""
    column = issue.columns[0] if issue.columns else None
    if column and column in frame.columns:
        if pd.api.types.is_numeric_dtype(frame[column]):
            return 0
    return "Unknown"


def _pop_prefixed_keys(prefixes: tuple[str, ...]) -> None:
    """Delete widget keys by prefix. Only call before widgets are created."""
    for key in list(st.session_state.keys()):
        if isinstance(key, str) and key.startswith(prefixes):
            st.session_state.pop(key, None)


def _clear_issue_widgets() -> None:
    """
    Queue removal of saved dropdown/expander values for issues.

    Without this, a choice made for dataset A can be silently replayed for a
    same-named issue in dataset B, recording a decision the user never made.

    It only queues the work. Deleting an instantiated widget's key mid-run
    corrupts Streamlit's internal widget state, so the actual deletion happens
    at the top of the next run in _apply_pending_clears().
    """
    st.session_state[CLEAR_ISSUE_FLAG] = True


def _clear_profile_widgets() -> None:
    """Queue removal of column-dependent options after the dataset changes."""
    st.session_state[CLEAR_PROFILE_FLAG] = True


def _apply_pending_clears() -> None:
    """
    Run queued widget-key deletions BEFORE any widget is created this run.

    This ordering is what makes the deletion safe. Streamlit forbids mutating
    an instantiated widget's state; at the top of a fresh run, nothing exists
    yet, so the cleanup cannot conflict with the widget registry.
    """
    if st.session_state.pop(CLEAR_ISSUE_FLAG, False):
        _pop_prefixed_keys(("ui_action_", "ui_constant_", "ui_expander_"))
    if st.session_state.pop(CLEAR_PROFILE_FLAG, False):
        _pop_prefixed_keys(
            (
                "ui_primary_key",
                "ui_date_columns",
                "ui_non_negative",
                "ui_tokens",
                "ui_factor",
            )
        )


# TASK 4: Sidebar - data source and session status.
def _render_sidebar(state: SessionState) -> None:
    with st.sidebar:
        st.header("1. Data source")
        source_type = st.radio(
            "Where is your data?",
            ["CSV / Excel file", "SQLite database", "MySQL database"],
            key="ui_source_type",
        )

        if source_type == "CSV / Excel file":
            _sidebar_upload(state)
        elif source_type == "SQLite database":
            _sidebar_sqlite(state)
        else:
            _sidebar_mysql(state)

        st.divider()
        st.header("Session")
        summary = state.summary()
        st.write(f"**Phase:** `{summary['phase']}`")
        if state.has_data:
            st.write(
                f"**Rows:** {summary['rows_before']:,} &rarr; "
                f"{summary['rows_after']:,}"
            )
            st.write(f"**Columns:** {summary['columns']:,}")
            after = summary["issues_after"]
            st.write(
                f"**Issues:** {summary['issues_before']} before, "
                f"{'not re-checked' if after is None else after} after"
            )
            st.write(f"**Questions answered:** {summary['qa_records']}")

        if st.button("Start over", key="ui_reset"):
            state.reset()
            _clear_profile_widgets()
            _clear_issue_widgets()
            st.session_state.pop(SQLITE_TABLES_KEY, None)
            st.session_state.pop(MYSQL_TABLES_KEY, None)
            st.rerun()


def _sidebar_upload(state: SessionState) -> None:
    uploaded = st.file_uploader(
        "Choose a CSV or Excel file",
        type=["csv", "xlsx", "xlsm", "xls"],
        key="ui_upload",
    )
    if uploaded is None:
        return

    suffix = Path(uploaded.name).suffix.lower()
    sheet = 0

    if suffix in {".xlsx", ".xlsm", ".xls"}:
        try:
            sheets = list_excel_sheets(uploaded, uploaded.name)
        except Exception as error:
            st.error(f"Could not read the workbook: {error}")
            return

        if not sheets:
            st.error("The workbook has no sheets.")
            return
        sheet = st.selectbox("Sheet", sheets, key="ui_sheet")

    if st.button("Load dataset", type="primary", key="ui_load_upload"):
        try:
            if suffix == ".csv":
                frame = load_csv(uploaded)
            elif suffix in {".xlsx", ".xlsm", ".xls"}:
                frame = load_excel(
                    uploaded, sheet_name=sheet, filename=uploaded.name
                )
            else:
                raise ValueError(f"Unsupported file type: {suffix}")

            state.set_dataset(frame, uploaded.name, suffix.lstrip("."))
            _clear_profile_widgets()
            _clear_issue_widgets()
            _notice(
                f"Loaded {uploaded.name}: {len(frame):,} rows, "
                f"{len(frame.columns):,} columns."
            )
            st.rerun()
        except Exception as error:
            st.error(f"Could not load the file: {error}")


def _sidebar_sqlite(state: SessionState) -> None:
    db_path = st.text_input(
        "SQLite file path",
        key="ui_sqlite_path",
        placeholder=r"C:\data\sales.db",
    )

    if st.button("List tables", key="ui_sqlite_list"):
        try:
            st.session_state[SQLITE_TABLES_KEY] = list_sqlite_tables(db_path)
        except Exception as error:
            st.session_state[SQLITE_TABLES_KEY] = []
            st.error(f"Could not open the database: {error}")

    tables = st.session_state.get(SQLITE_TABLES_KEY, [])
    if not tables:
        return

    table = st.selectbox("Table", tables, key="ui_sqlite_table")
    if st.button("Load table", type="primary", key="ui_sqlite_load"):
        try:
            frame = load_sqlite(db_path, table)
            state.set_dataset(
                frame, f"{Path(db_path).name}:{table}", "sqlite"
            )
            _clear_profile_widgets()
            _clear_issue_widgets()
            _notice(
                f"Loaded table '{table}': {len(frame):,} rows, "
                f"{len(frame.columns):,} columns."
            )
            st.rerun()
        except Exception as error:
            st.error(f"Could not load the table: {error}")


def _sidebar_mysql(state: SessionState) -> None:
    host = st.text_input(
        "Host", value=os.getenv("MYSQL_HOST", "localhost"), key="ui_mysql_host"
    )
    port = st.text_input(
        "Port", value=os.getenv("MYSQL_PORT", "3306"), key="ui_mysql_port"
    )
    user = st.text_input(
        "User", value=os.getenv("MYSQL_USER", ""), key="ui_mysql_user"
    )
    password = st.text_input(
        "Password",
        value=os.getenv("MYSQL_PASSWORD", ""),
        type="password",
        key="ui_mysql_password",
    )
    database = st.text_input(
        "Database",
        value=os.getenv("MYSQL_DATABASE", ""),
        key="ui_mysql_database",
    )

    if st.button("List tables", key="ui_mysql_list"):
        try:
            st.session_state[MYSQL_TABLES_KEY] = list_mysql_tables(
                host, port, user, password, database
            )
        except Exception as error:
            st.session_state[MYSQL_TABLES_KEY] = []
            st.error(f"Could not connect: {error}")

    tables = st.session_state.get(MYSQL_TABLES_KEY, [])
    if not tables:
        return

    table = st.selectbox("Table", tables, key="ui_mysql_table")
    if st.button("Load table", type="primary", key="ui_mysql_load"):
        try:
            frame = load_mysql(
                host, port, user, password, database, table
            )
            state.set_dataset(
                frame, f"{database}:{table}", "mysql"
            )
            _clear_profile_widgets()
            _clear_issue_widgets()
            _notice(
                f"Loaded table '{table}': {len(frame):,} rows, "
                f"{len(frame.columns):,} columns."
            )
            st.rerun()
        except Exception as error:
            st.error(f"Could not load the table: {error}")


# TASK 5: Stage 2 - profiling options and the data check.
def _render_profiling_stage(state: SessionState) -> None:
    st.header("2. Check the data")

    with st.expander(
        "Data check options",
        expanded=(state.phase == "loaded"),
        key="ui_options_expander",
    ):
        columns = state.column_names
        primary_key = st.selectbox(
            "Primary key (optional)",
            ["(none)"] + columns,
            key="ui_primary_key",
            help="Duplicate keys are checked only when a primary key is chosen.",
        )
        date_columns = st.multiselect(
            "Date columns (leave empty to auto-detect)",
            columns,
            key="ui_date_columns",
        )
        non_negative = st.multiselect(
            "Columns that must not be negative (leave empty to auto-detect)",
            columns,
            key="ui_non_negative",
        )
        tokens_text = st.text_input(
            "Placeholder tokens (comma-separated)",
            value=PLACEHOLDER_DEFAULT,
            key="ui_tokens",
            help="Values like N/A and ? are treated as fake blanks.",
        )
        factor = st.number_input(
            "Outlier IQR factor",
            min_value=1.0,
            max_value=10.0,
            value=3.0,
            step=0.5,
            key="ui_factor",
            help="3.0 flags only extreme outliers; 1.5 is the textbook default.",
        )

        if st.button(
            "Run data check",
            type="primary",
            key="ui_profile",
            help="Re-running discards the decisions currently on screen.",
        ):
            tokens = {
                token.strip()
                for token in tokens_text.split(",")
                if token.strip()
            }
            options = {
                "primary_key": None if primary_key == "(none)" else primary_key,
                "date_columns": date_columns or None,
                "non_negative_columns": non_negative or None,
                "placeholder_tokens": tokens,
                "outlier_factor": float(factor),
                # Freeze the reference date so a re-check gives the same answer.
                "today": str(pd.Timestamp.today().date()),
            }
            try:
                issues = detect_issues(state.current_df, **options)
                state.set_profile(issues, options)
                _clear_issue_widgets()
                _notice(f"Data check complete: {len(issues)} issue group(s).")
                st.rerun()
            except Exception as error:
                st.error(f"Data check failed: {error}")

    if state.phase != "profiled":
        return

    st.subheader("Detected issues")
    issues = state.before_issues

    if not issues:
        st.success("No data issues were detected.")
        if st.button(
            "Continue to analysis",
            type="primary",
            key="ui_continue_no_issues",
        ):
            after, error = _reprofile(state.current_df, state.profile_options)
            state.set_cleaning_result(state.current_df, [], after)
            _clear_issue_widgets()
            if error:
                _notice(f"Cleaning applied, but the re-check failed: {error}")
            st.rerun()
        return

    st.caption(
        "Every issue needs a decision before analysis unlocks. "
        "'Leave it unchanged' is a valid decision."
    )

    for issue in issues:
        with st.expander(
            f"{issue.issue_id}  -  {issue.message}",
            expanded=False,
            key=f"ui_expander_{issue.issue_id}",
        ):
            _render_issue_details(issue, state)

    undecided = state.undecided_issues()
    if undecided:
        st.warning(
            f"{len(undecided)} issue(s) still need a decision: "
            + ", ".join(issue.issue_id for issue in undecided)
        )
    else:
        st.success("All issues have a decision.")

    if st.button(
        "Apply cleaning",
        type="primary",
        disabled=not state.can_clean,
        key="ui_apply_cleaning",
    ):
        try:
            cleaned, log = apply_decisions(
                state.current_df,
                state.before_issues,
                state.ordered_decisions(),
            )
            after, error = _reprofile(cleaned, state.profile_options)
            state.set_cleaning_result(cleaned, log, after)
            _clear_issue_widgets()

            message = (
                f"Cleaning applied: {len(state.before_issues)} decision(s), "
                f"{state.rows_before:,} -> {state.rows_after:,} rows."
            )
            if error:
                message += f" Post-clean check failed: {error}"
            _notice(message)
            st.rerun()
        except Exception as error:
            st.error(f"Cleaning failed: {error}")


def _render_issue_details(issue: Issue, state: SessionState) -> None:
    """Draw the samples and the action selector for one issue."""
    frame = state.current_df
    st.caption(
        f"Kind: `{issue.kind}`  |  Severity: `{issue.severity}`  |  "
        f"Rows affected: **{issue.count}**  |  "
        f"Columns: `{', '.join(issue.columns) if issue.columns else '(whole row)'}`"
    )
    rule = issue.detection_params.get("rule")
    if rule:
        st.caption(f"Rule: {rule}")

    if issue.sample_rows:
        st.dataframe(
            pd.DataFrame(issue.sample_rows),
            width="stretch",
            hide_index=True,
        )

    actions = issue.suggested_actions or ["skip"]
    labels = ["(choose an action)"] + [ACTION_LABELS.get(a, a) for a in actions]
    choice = st.selectbox(
        "What should happen?",
        labels,
        index=0,
        key=f"ui_action_{issue.issue_id}",
    )

    if choice == labels[0]:
        # Keep the gate honest: an undecided issue is not a decision.
        state.clear_decision(issue.issue_id)
        return

    action = actions[labels.index(choice) - 1]
    st.caption(ACTION_HELP.get(action, ""))

    params: dict = {}
    if action == "impute_constant":
        column = issue.columns[0] if issue.columns else None
        default = _default_constant(issue, frame)
        raw = st.text_input(
            "Constant value",
            value=str(default),
            key=f"ui_constant_{issue.issue_id}",
        )
        is_numeric = (
            column in frame.columns
            and pd.api.types.is_numeric_dtype(frame[column])
        )
        if is_numeric:
            try:
                value = float(raw)
                if not math.isfinite(value):
                    raise ValueError
            except ValueError:
                st.error("Enter a finite number for this numeric column.")
                state.clear_decision(issue.issue_id)
                return
            params["value"] = value
        else:
            if not raw.strip():
                st.error("Enter a value.")
                state.clear_decision(issue.issue_id)
                return
            params["value"] = raw

    state.record_decision(
        CleaningDecision(
            issue_id=issue.issue_id,
            action=action,
            params=params,
        )
    )


def _reprofile(
    frame: pd.DataFrame,
    options: dict,
) -> tuple[list[Issue] | None, str | None]:
    """
    Re-run detection after cleaning.

    Internal flag_ columns are dropped first: they are audit bookkeeping, and
    including them in duplicate checks would create phantom issues.
    Returns (issues_or_none, error_message_or_none).
    """
    visible = frame.drop(
        columns=[
            column
            for column in frame.columns
            if str(column).startswith("flag_")
        ],
        errors="ignore",
    )
    try:
        return detect_issues(visible, **options), None
    except Exception as error:
        return None, str(error)


# TASK 6: Stage 3 - what cleaning did.
def _render_cleaning_summary(state: SessionState) -> None:
    st.header("3. Cleaning summary")

    removed = state.rows_before - state.rows_after
    col1, col2, col3 = st.columns(3)
    col1.metric("Rows before", f"{state.rows_before:,}")
    col2.metric("Rows after", f"{state.rows_after:,}", delta=f"{-removed:,}")
    col3.metric(
        "Remaining issue groups",
        "not re-checked"
        if state.after_issues is None
        else f"{len(state.after_issues)}",
    )

    if state.cleaning_log:
        st.subheader("Audit log")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Step": entry.step,
                        "Action": entry.action,
                        "Issue": entry.issue_id,
                        "Rows affected": entry.rows_affected,
                        "Message": entry.message,
                        "Your note": entry.user_note,
                    }
                    for entry in state.cleaning_log
                ]
            ),
            width="stretch",
            hide_index=True,
        )
    else:
        st.info("No changes were applied; every issue was skipped.")

    if state.after_issues is None:
        st.warning(
            "The post-clean data check did not run, so remaining issues are "
            "unknown. The report will say so."
        )
    elif state.after_issues:
        st.warning(
            f"{len(state.after_issues)} issue group(s) remain after cleaning. "
            "They will be listed in the report."
        )
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Issue": issue.issue_id,
                        "Kind": issue.kind,
                        "Severity": issue.severity,
                        "Columns": ", ".join(issue.columns),
                        "Rows": issue.count,
                        "Message": issue.message,
                    }
                    for issue in state.after_issues
                ]
            ),
            width="stretch",
            hide_index=True,
        )
    else:
        st.success("No issues remain after cleaning.")


def _ensure_insights(state: SessionState, force: bool = False) -> DatasetInsights:
    """Compute and cache automated insights once per cleaned dataset."""
    if not force and state.insights is not None:
        return state.insights
    insights = extract_insights(
        state.current_df,
        dataset_name=state.source_name or "dataset",
        rows_before=state.rows_before,
        before_issues=state.before_issues,
        cleaning_log=state.cleaning_log,
        after_issues=state.after_issues,
    )
    state.set_insights(insights)
    return insights


# TASK 6b: Stage 4 - automated exploratory data insights.
def _render_insights_stage(state: SessionState) -> None:
    col_head, col_btn = st.columns([4, 1])
    col_head.header("4. Automated data insights")
    if col_btn.button("Refresh insights", key="ui_refresh_insights"):
        _ensure_insights(state, force=True)
        st.rerun()

    try:
        insights = _ensure_insights(state)
    except Exception as error:
        st.error(f"Could not extract data insights: {error}")
        return

    st.info(insights.headline)

    if insights.summary_bullets:
        st.subheader("Key findings")
        for bullet in insights.summary_bullets:
            st.markdown(f"- {bullet}")

    for idx, item in enumerate(insights.items, start=1):
        if item.category == "data_quality" and not item.figure_paths:
            continue
        with st.container(border=True):
            st.markdown(f"**{item.title}**")
            st.write(item.finding)

            rendered_plotly = False
            if item.table_rows:
                frame = table_to_frame(item.table_rows)
                spec = suggest_chart(frame, item.table_name or item.title)
                if spec is not None:
                    try:
                        fig = build_figure(frame, spec)
                        st.plotly_chart(
                            fig,
                            width="stretch",
                            key=f"ui_insight_plotly_{idx}_{item.insight_id}",
                        )
                        rendered_plotly = True
                    except Exception:
                        rendered_plotly = False
                st.dataframe(frame, width="stretch", hide_index=True)

            if not rendered_plotly:
                for path in item.figure_paths:
                    fig_path = Path(path)
                    if fig_path.exists():
                        st.image(str(fig_path), caption=item.title)

    if insights.recommendations:
        st.subheader("Recommended actions")
        for rec in insights.recommendations:
            st.markdown(f"- {rec}")


# TASK 7: Stage 5 - ask questions and show the evidence.
def _render_analysis_stage(state: SessionState) -> None:
    st.header("5. Ask questions")
    st.caption(
        "The LLM sees column metadata and 3 sample rows, never your full data. "
        "Pandas computes every number; the model only narrates the result."
    )

    with st.form("ask_form", clear_on_submit=True):
        question = st.text_input(
            "Your question",
            placeholder="What is the total revenue by region?",
        )
        submitted = st.form_submit_button("Ask", type="primary")

    if submitted:
        if not question.strip():
            st.warning("Enter a question first.")
        else:
            with st.spinner("Generating code, running it, and narrating..."):
                try:
                    record = answer_question(question.strip(), state.current_df)
                    if record.result is not None and record.result.ok and not record.result.figure_paths:
                        record.result.figure_paths = ensure_result_charts(
                            record.result,
                            prefix=f"q{len(state.qa_records) + 1}",
                        )
                    state.add_qa_record(record)
                    st.rerun()
                except Exception as error:
                    st.error(f"The question failed: {error}")

    for index, record in enumerate(state.qa_records, start=1):
        with st.container(border=True):
            st.markdown(f"**Q{index}. {record.question}**")
            st.write(record.answer)

            result = record.result
            if result is not None:
                if result.scalars:
                    st.markdown("**Computed values**")
                    for line in format_scalars(result.scalars):
                        st.write(f"- {line}")

                for table_name, rows in result.tables.items():
                    st.markdown(f"**Table: `{table_name}`**")
                    if rows:
                        st.dataframe(
                            table_to_frame(rows),
                            width="stretch",
                            hide_index=True,
                        )
                    else:
                        st.caption("(empty table)")

                try:
                    figures = build_figures(result)
                except Exception as error:
                    figures = {}
                    st.caption(f"Auto-chart skipped: {error}")
                for table_name, figure in figures.items():
                    st.plotly_chart(
                        figure,
                        width="stretch",
                        key=f"ui_fig_{index}_{table_name}",
                    )

                for path in result.figure_paths:
                    figure_path = Path(path)
                    if figure_path.exists():
                        st.image(str(figure_path), caption=figure_path.name)

                if record.code.strip():
                    with st.expander(
                        "Generated analysis code",
                        key=f"ui_code_expander_{index}",
                    ):
                        st.code(record.code, language="python")


# TASK 8: Stage 6 - export report & storytelling doc.
def _render_report_stage(state: SessionState) -> None:
    st.header("6. Export report & storytelling doc")
    use_llm_story = st.checkbox(
        "Use local LLM to polish storytelling prose (falls back automatically if offline)",
        value=True,
        key="ui_use_llm_story",
    )

    if st.button(
        "Generate Report + Storytelling Doc",
        type="primary",
        key="ui_report",
    ):
        with st.spinner("Building insights report and storytelling document..."):
            try:
                insights = _ensure_insights(state)
                data = state.to_report_data()
                llm_story = None
                if use_llm_story:
                    llm_story = generate_story_narrative(
                        insights,
                        state.summary(),
                        state.qa_records,
                    )
                story_doc = build_story_document(
                    data, insights, llm_story=llm_story
                )
                state.set_story_document(story_doc)

                stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                markdown_path = write_markdown(
                    data, REPORTS_DIR / f"report_{stamp}.md"
                )
                pdf_path = build_pdf(
                    data, REPORTS_DIR / f"report_{stamp}.pdf"
                )
                story_md_path = write_story_markdown(
                    story_doc, REPORTS_DIR / f"story_{stamp}.md"
                )
                story_pdf_path = build_story_pdf(
                    story_doc, REPORTS_DIR / f"story_{stamp}.pdf"
                )
                state.set_report_paths(
                    markdown_path,
                    pdf_path,
                    story_markdown_path=story_md_path,
                    story_pdf_path=story_pdf_path,
                )
                _notice(
                    f"Built {Path(pdf_path).name} and {Path(story_pdf_path).name}"
                )
                st.rerun()
            except Exception as error:
                st.error(f"Report generation failed: {error}")

    paths = state.report_paths
    if not paths:
        st.caption(
            "Generates both the technical Analysis Report (overview, cleaning log, "
            "data insights, Q&A, charts) and a narrative Storytelling Document in "
            "Markdown and PDF."
        )
        return

    markdown_file = Path(paths.get("markdown", ""))
    pdf_file = Path(paths.get("pdf", ""))
    story_md_file = Path(paths.get("story_markdown", ""))
    story_pdf_file = Path(paths.get("story_pdf", ""))

    col_a, col_b, col_c, col_d = st.columns(4)
    if markdown_file.exists():
        col_a.download_button(
            "Report (.md)",
            data=markdown_file.read_bytes(),
            file_name=markdown_file.name,
            mime="text/markdown",
            key="ui_download_md",
            width="stretch",
        )
    if pdf_file.exists():
        col_b.download_button(
            "Report (.pdf)",
            data=pdf_file.read_bytes(),
            file_name=pdf_file.name,
            mime="application/pdf",
            key="ui_download_pdf",
            width="stretch",
        )
    if story_md_file.exists():
        col_c.download_button(
            "Story Doc (.md)",
            data=story_md_file.read_bytes(),
            file_name=story_md_file.name,
            mime="text/markdown",
            key="ui_download_story_md",
            width="stretch",
        )
    if story_pdf_file.exists():
        col_d.download_button(
            "Story Doc (.pdf)",
            data=story_pdf_file.read_bytes(),
            file_name=story_pdf_file.name,
            mime="application/pdf",
            key="ui_download_story_pdf",
            width="stretch",
        )

    if state.story_document is not None:
        story_doc = state.story_document
        with st.expander("Preview Storytelling Document", expanded=True):
            st.subheader(story_doc.title)
            if story_doc.subtitle:
                st.caption(story_doc.subtitle)
            st.info(story_doc.executive_hook)
            for chapter in story_doc.chapters:
                st.markdown(f"#### {chapter.heading}")
                st.write(chapter.narrative)
                for bullet in chapter.highlights:
                    st.markdown(f"- {bullet}")
                for fig_path in chapter.figure_paths:
                    if Path(fig_path).exists():
                        st.image(fig_path, caption=Path(fig_path).name)
                if chapter.table_rows:
                    st.dataframe(
                        table_to_frame(chapter.table_rows),
                        width="stretch",
                        hide_index=True,
                    )
            if story_doc.recommendations:
                st.markdown("#### Recommendations & Next Steps")
                for idx, rec in enumerate(story_doc.recommendations, start=1):
                    st.markdown(f"{idx}. {rec}")
            if story_doc.closing_note:
                st.caption(story_doc.closing_note)


# TASK 9: Welcome screen.
def _render_welcome() -> None:
    st.info(
        "Start in the sidebar: upload a CSV/Excel file, or connect to a "
        "SQLite or MySQL database."
    )
    st.markdown(
        """
### How this works

1. **Load** a dataset. CSV and Excel encodings are detected automatically.
2. **Check** the data. Missing values, duplicates, placeholders, negative
   numbers, bad dates, future dates, and extreme outliers are reported.
3. **Decide** what to do with each issue. Nothing is cleaned without a
   decision, and "leave it unchanged" is allowed.
4. **Discover insights** automatically with charts, segment drivers, trends,
   correlations, and recommendations.
5. **Ask** questions. A local LLM writes pandas code, pandas computes the
   numbers, and the model narrates only those numbers.
6. **Export** a technical Report and a narrative Storytelling Document in
   Markdown and PDF.

Your rows never go to the LLM. Only column metadata and three sample rows do.
        """
    )


# TASK 10: Main layout.
def main() -> None:
    st.set_page_config(
        page_title="AI Data Analyst",
        page_icon="📊",
        layout="wide",
    )

    state = SessionState(st.session_state)
    _apply_pending_clears()
    _render_sidebar(state)

    st.title("AI Data Analyst")
    st.caption(
        "Human-in-the-loop cleaning, automated insights, grounded answers, "
        "and exportable reports & storytelling docs."
    )
    _show_notice()

    if not state.has_data:
        _render_welcome()
        return

    st.subheader("Data preview")
    _dataframe_preview(state.current_df, key="preview")

    if state.phase in {"loaded", "profiled"}:
        st.divider()
        _render_profiling_stage(state)

    if state.phase == "cleaned":
        st.divider()
        _render_cleaning_summary(state)
        st.divider()
        _render_insights_stage(state)
        st.divider()
        _render_analysis_stage(state)
        st.divider()
        _render_report_stage(state)

    st.divider()
    st.caption(
        "Local prototype. Data stays on this machine unless you configure a "
        "remote LLM endpoint."
    )


if __name__ == "__main__":
    main()
