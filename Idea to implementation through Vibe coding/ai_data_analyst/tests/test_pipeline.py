"""
test_pipeline.py
================
TASK: Prove that the modules work together on the real 1,000-row sample.

This is an INTEGRATION test, not a unit test. It runs the same path the
Streamlit app runs:

    load_csv -> detect_issues -> choose actions -> apply_decisions
             -> re-profile -> SessionState gates -> Markdown + PDF report

Two deliberate choices:
1. No LLM is called. The Q&A record is built from a pre-computed result, so
   the test is deterministic and does not need Ollama running.
2. Assertions describe the measured data, not the injection plan. The truth
   JSON is only used for the detection counts; everything after cleaning is
   checked against the actual DataFrame.

Run from the project root:
    python -m pytest tests -q
"""

from pathlib import Path

import pandas as pd
import pytest

from src.cleaner import apply_decisions
from src.executor import run_analysis
from src.insights import build_story_document, extract_insights
from src.loaders import load_csv
from src.profiler import detect_issues
from src.reporter import (
    build_pdf,
    build_story_pdf,
    write_markdown,
    write_story_markdown,
)
from src.schemas import AnalysisResult, CleaningDecision, QARecord
from src.state import SessionState
from src.visualizer import (
    build_figure,
    build_figures,
    ensure_result_charts,
    suggest_chart,
)

# TASK 1: Fixed inputs.
# The reference "today" is frozen to the sample's creation date. Without this,
# the future-date rule would change as the calendar moves.
SAMPLE_CSV = (
    Path(__file__).resolve().parents[1]
    / "sample_data"
    / "messy_sales_1000.csv"
)
TODAY = "2026-12-09"

PROFILE_OPTIONS = {
    "primary_key": "order_id",
    "today": TODAY,
    "outlier_factor": 3.0,
}

# Tokens the profiler treats as fake blanks. Duplicated here so the test can
# check the cleaned frame directly without importing profiler internals.
PLACEHOLDER_TOKENS = {
    "N/A", "n/a", "NA", "na", "?", "??",
    "null", "NULL", "None", "none", "-", "--",
}


# TASK 2: Shared, read-only fixtures.
# A module-scoped fixture profiles and cleans the sample only once, which keeps
# the suite fast while still exercising the real data.
@pytest.fixture(scope="module")
def sample_frame() -> pd.DataFrame:
    frame = load_csv(SAMPLE_CSV)
    assert len(frame) == 1000
    return frame


@pytest.fixture(scope="module")
def profiled(sample_frame: pd.DataFrame):
    return detect_issues(sample_frame, **PROFILE_OPTIONS)


# TASK 3: One readable helper chooses a sensible action per issue kind.
# These are the actions a careful user would pick, not just the first item in
# the suggestion list.
def choose_action(issue, frame: pd.DataFrame) -> str:
    column = issue.columns[0] if issue.columns else None
    numeric = (
        column is not None
        and column in frame.columns
        and pd.api.types.is_numeric_dtype(frame[column])
    )

    if issue.kind == "missing":
        # Medians resist skew; modes work for text columns.
        return "impute_median" if numeric else "impute_mode"
    if issue.kind == "placeholder":
        # impute_mode replaces the token with a real category and, unlike
        # replace_with_nan, does not create a new missing-value issue.
        return "impute_mode"
    if issue.kind == "duplicate":
        return "keep_first"
    if issue.kind == "negative_value":
        return "clip"
    if issue.kind in {"invalid_date", "future_date"}:
        # Replace a bad date with the most common valid date.
        return "impute_mode"
    if issue.kind == "outlier":
        # Keep the values and add an audit flag; clipping would hide them.
        return "flag_only"
    return "skip"


def decisions_for(issues, frame: pd.DataFrame) -> list[CleaningDecision]:
    return [
        CleaningDecision(issue_id=issue.issue_id, action=choose_action(issue, frame))
        for issue in issues
    ]


def visible_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Drop audit flag columns, exactly like the app does before re-profiling."""
    flags = [name for name in frame.columns if str(name).startswith("flag_")]
    return frame.drop(columns=flags, errors="ignore")


@pytest.fixture(scope="module")
def cleaned(sample_frame: pd.DataFrame, profiled):
    decisions = decisions_for(profiled, sample_frame)
    frame, log = apply_decisions(sample_frame, profiled, decisions)
    after = detect_issues(visible_columns(frame), **PROFILE_OPTIONS)
    return frame, log, after


# TASK 4: Detection counts must match the authoritative sample truth.
def test_profiler_counts_match_truth(profiled):
    by_id = {issue.issue_id: issue for issue in profiled}

    # Every issue id the sample was designed to produce is present.
    expected_ids = {
        "NULL-customer-id",
        "NULL-region",
        "NULL-category",
        "NULL-quantity",
        "NULL-unit-price",
        "NULL-payment-method",
        "NULL-revenue",
        "PLACEHOLDER-region",
        "PLACEHOLDER-category",
        "PLACEHOLDER-payment-method",
        "DUP-exact",
        "DUP-key-order-id",
        "NEGATIVE-quantity",
        "NEGATIVE-unit-price",
        "NEGATIVE-revenue",
        "DATE-INVALID-order-date",
        "DATE-FUTURE-order-date",
        "OUTLIER-quantity",
        "OUTLIER-revenue",
    }
    assert set(by_id) == expected_ids

    # Spot-check the counts that the truth JSON declares.
    assert by_id["DUP-exact"].count == 8
    assert by_id["DUP-key-order-id"].count == 15
    assert by_id["DATE-INVALID-order-date"].count == 3
    assert by_id["DATE-FUTURE-order-date"].count == 4

    placeholder_total = sum(
        issue.count for issue in profiled if issue.kind == "placeholder"
    )
    assert placeholder_total == 15

    negatives = {
        issue.columns[0]: issue.count
        for issue in profiled
        if issue.kind == "negative_value"
    }
    assert negatives == {"quantity": 5, "unit_price": 5, "revenue": 10}


# TASK 5: Cleaning must actually fix every non-outlier issue kind.
def test_cleaning_fixes_the_data(sample_frame, profiled, cleaned):
    frame, log, after = cleaned

    # 5a: The audit log has one entry per issue and numbered steps.
    # The log follows execution order (drops, then normalization, then
    # imputation, then flags), NOT profiler order, so compare as a set.
    assert len(log) == len(profiled)
    assert {entry.issue_id for entry in log} == {
        issue.issue_id for issue in profiled
    }
    assert [entry.step for entry in log] == list(range(1, len(profiled) + 1))

    # The two structural duplicate fixes are always applied first.
    assert [entry.issue_id for entry in log[:2]] == [
        "DUP-exact",
        "DUP-key-order-id",
    ]

    # 5b: Exactly 15 rows are removed: 8 exact duplicates plus the 7 remaining
    # key duplicates. The overlap proves the two duplicate rules cooperate.
    assert len(sample_frame) == 1000
    assert len(frame) == 985
    assert len(sample_frame) - len(frame) == 15

    # 5c: The identifiers are now unique and no fully duplicated row remains.
    assert frame["order_id"].is_unique
    assert visible_columns(frame).duplicated().sum() == 0

    # 5d: Clipping removed every negative measurement.
    for column in ("quantity", "unit_price", "revenue"):
        assert (frame[column] >= 0).all()

    # 5e: No placeholder token survives in any text column.
    for column in ("region", "category", "payment_method"):
        assert not frame[column].isin(PLACEHOLDER_TOKENS).any()

    # 5f: Every date now parses and none is in the future.
    parsed = pd.to_datetime(frame["order_date"], errors="coerce", format="mixed")
    assert parsed.notna().all()
    assert (parsed <= pd.Timestamp(TODAY)).all()

    # 5g: After re-profiling, the only remaining issues are the outliers we
    # deliberately chose to flag instead of change.
    remaining_kinds = {issue.kind for issue in after}
    assert remaining_kinds <= {"outlier"}
    assert {issue.issue_id for issue in after} == {
        "OUTLIER-quantity",
        "OUTLIER-revenue",
    }

    # 5h: flag_only is additive, not destructive.
    assert "flag_outlier_quantity" in frame.columns
    assert "flag_outlier_revenue" in frame.columns


# TASK 6: The session state must block analytics until cleaning is applied,
# and the report must be buildable from state alone.
def test_state_gates_and_report(sample_frame, profiled, tmp_path):
    state = SessionState({})

    # 6a: Load and profile.
    state.set_dataset(sample_frame, "messy_sales_1000.csv", "csv")
    state.set_profile(profiled, PROFILE_OPTIONS)
    assert state.phase == "profiled"
    assert state.can_analyze is False

    # 6b: Analytics is locked before cleaning; this is the human-in-the-loop
    # pause, so it must raise rather than silently return.
    locked_record = QARecord(question="What is the total revenue?", answer="?")
    with pytest.raises(RuntimeError):
        state.add_qa_record(locked_record)

    # 6c: Cleaning is locked until every issue has a decision.
    assert state.can_clean is False
    for decision in decisions_for(profiled, sample_frame):
        state.record_decision(decision)
        if decision.issue_id != profiled[-1].issue_id:
            assert state.can_clean is False
    assert state.undecided_issues() == []
    assert state.can_clean is True

    # 6d: Apply through the same public API the app uses.
    frame, log = apply_decisions(
        state.current_df, state.before_issues, state.ordered_decisions()
    )
    after = detect_issues(visible_columns(frame), **PROFILE_OPTIONS)
    state.set_cleaning_result(frame, log, after)

    assert state.phase == "cleaned"
    assert state.can_analyze is True
    assert state.rows_before == 1000
    assert state.rows_after == 985
    assert len(state.cleaning_log) == len(profiled)

    # 6e: Now a grounded answer can be attached. The numbers are pre-computed;
    # no model is involved in this test.
    result = AnalysisResult(
        ok=True,
        code=(
            "result = {'scalars': {'total_revenue': 123456.0}, "
            "'tables': {'revenue_by_region': "
            "[{'region': 'East', 'revenue': 1000.0}]}}"
        ),
        scalars={"total_revenue": 123456.0},
        tables={
            "revenue_by_region": [{"region": "East", "revenue": 1000.0}]
        },
    )
    record = QARecord(
        question="What is the total revenue by region?",
        answer="The total revenue is 123,456.",
        code=result.code,
        result=result,
    )
    state.add_qa_record(record)
    assert len(state.qa_records) == 1

    # 6f: State converts to the reporter contract with the right counts.
    data = state.to_report_data()
    assert data.dataset_name == "messy_sales_1000.csv"
    assert data.rows_before == 1000
    assert data.rows_after == 985
    assert data.column_count == 11
    assert len(data.before_issues) == len(profiled)
    assert len(data.cleaning_log) == len(profiled)
    assert len(data.qa_records) == 1
    assert data.after_issues is not None

    # 6g: Markdown report.
    markdown_path = tmp_path / "report.md"
    write_markdown(data, markdown_path)
    assert markdown_path.exists()
    text = markdown_path.read_text(encoding="utf-8")
    for heading in (
        "# Data Analysis Report",
        "## Dataset overview",
        "## Detected data issues (before cleaning)",
        "## Cleaning decisions applied",
        "## Issues remaining after cleaning",
        "## Questions and answers",
    ):
        assert heading in text
    assert "What is the total revenue by region?" in text
    assert "The total revenue is 123,456." in text
    assert "123,456" in text
    # The remaining outliers are reported, not hidden.
    assert "OUTLIER-quantity" in text

    # 6h: PDF report is a valid PDF and non-trivial in size.
    pdf_path = tmp_path / "report.pdf"
    build_pdf(data, pdf_path)
    assert pdf_path.exists()
    assert pdf_path.read_bytes()[:5] == b"%PDF-"
    assert pdf_path.stat().st_size > 1000


def test_insights_and_storytelling_outputs(sample_frame, profiled, cleaned, tmp_path):
    frame, log, after = cleaned
    charts_dir = tmp_path / "charts"

    state = SessionState({})
    state.set_dataset(sample_frame, "messy_sales_1000.csv", "csv")
    state.set_profile(profiled, PROFILE_OPTIONS)
    for decision in decisions_for(profiled, sample_frame):
        state.record_decision(decision)
    state.set_cleaning_result(frame, log, after)

    insights = extract_insights(
        state.current_df,
        dataset_name="messy_sales_1000.csv",
        rows_before=state.rows_before,
        before_issues=state.before_issues,
        cleaning_log=state.cleaning_log,
        after_issues=state.after_issues,
        charts_dir=charts_dir,
    )
    state.set_insights(insights)

    assert insights.headline
    assert len(insights.summary_bullets) >= 3
    assert len(insights.items) >= 4
    categories = {item.category for item in insights.items}
    assert {"data_quality", "metric_summary", "segment_driver", "time_trend"} <= categories
    saved_charts = [Path(p) for item in insights.items for p in item.figure_paths]
    assert saved_charts
    assert all(p.exists() and p.stat().st_size > 500 for p in saved_charts)

    # Attach a chartable Q&A table without pre-built PNGs and auto-render PNGs.
    qa_result = AnalysisResult(
        ok=True,
        scalars={"total_revenue": 123456.0},
        tables={
            "revenue_by_region": [
                {"region": "East", "revenue": 40000.0},
                {"region": "West", "revenue": 83456.0},
            ]
        },
    )
    qa_result.figure_paths = ensure_result_charts(
        qa_result, charts_dir=charts_dir, prefix="q1"
    )
    assert len(qa_result.figure_paths) == 1
    assert Path(qa_result.figure_paths[0]).exists()

    state.add_qa_record(
        QARecord(
            question="What is the revenue by region?",
            answer="West leads with 83,456 and East has 40,000.",
            result=qa_result,
        )
    )

    report_data = state.to_report_data()
    assert report_data.insights is not None

    report_md = tmp_path / "reports" / "report.md"
    report_pdf = tmp_path / "reports" / "report.pdf"
    write_markdown(report_data, report_md)
    build_pdf(report_data, report_pdf)
    report_text = report_md.read_text(encoding="utf-8")
    assert "## Key data insights" in report_text
    assert "../charts/" in report_text
    assert report_pdf.read_bytes()[:5] == b"%PDF-"

    story = build_story_document(report_data, insights)
    state.set_story_document(story)
    story_md = tmp_path / "reports" / "story.md"
    story_pdf = tmp_path / "reports" / "story.pdf"
    write_story_markdown(story, story_md)
    build_story_pdf(story, story_pdf)

    story_text = story_md.read_text(encoding="utf-8")
    assert "## Executive Summary" in story_text
    assert "## Recommendations & Next Steps" in story_text
    assert "Chapter 1:" in story_text
    assert "../charts/" in story_text
    assert story_pdf.exists()
    assert story_pdf.read_bytes()[:5] == b"%PDF-"
    assert story_pdf.stat().st_size > 2000


def test_bug_fixes_regression(cleaned, monkeypatch, tmp_path):
    frame, _, _ = cleaned

    # 1. order_date imputed via impute_mode remains consistently typed and sortable.
    sorted_dates = frame["order_date"].sort_values()
    assert len(sorted_dates) == len(frame)

    # 2. Cleaner handles int64 columns without dtype errors & prevents flag collisions.
    int_df = pd.DataFrame(
        {
            "id": list(range(15)),
            "qty": [2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, -4, 999, 2],
            "flag_outlier_qty": ["user_col"] * 15,
        }
    )
    int_issues = detect_issues(int_df, primary_key="id", outlier_factor=1.5)
    int_decisions = [
        CleaningDecision(
            issue_id=i.issue_id,
            action="flag_only" if i.kind == "outlier" else "replace_with_nan",
        )
        for i in int_issues
    ]
    cleaned_int, _ = apply_decisions(int_df, int_issues, int_decisions)
    assert cleaned_int["flag_outlier_qty"].iloc[0] == "user_col"
    assert "flag_outlier_qty_2" in cleaned_int.columns
    assert cleaned_int["qty"].isna().sum() == 1

    # 3. Profiler handles timezone-aware datetime columns cleanly.
    tz_df = pd.DataFrame(
        {
            "created_at": pd.date_range("2025-01-01", periods=10, tz="UTC"),
            "val": list(range(10)),
        }
    )
    tz_issues = detect_issues(tz_df, today="2026-12-09")
    assert tz_issues == []

    # 4. Executor preserves Series groupby labels, supports Periods, and auto-saves plots.
    monkeypatch.setattr("src.executor.CHARTS_DIR", tmp_path / "charts")
    code = """
df["order_date"] = pd.to_datetime(df["order_date"], errors="coerce")
grouped = df.groupby(df["order_date"].dt.to_period("M"))["order_id"].count()
result = {"scalars": {"total": int(grouped.sum())}, "tables": {"monthly": grouped}}
fig, ax = plt.subplots()
ax.plot(grouped.index.astype(str), grouped.values)
"""
    exec_res = run_analysis(code, frame)
    assert exec_res.ok, exec_res.error
    assert len(exec_res.tables["monthly"]) > 0
    assert "order_date" in exec_res.tables["monthly"][0]
    assert len(exec_res.figure_paths) == 1
    assert Path(exec_res.figure_paths[0]).exists()

    # 5. Visualizer handles YYYY-MM line charts, grouped bars, and 1-row records.
    monthly_df = pd.DataFrame(
        {"month": ["2025-02", "2025-01", "2025-03"], "orders": [20, 10, 30]}
    )
    monthly_spec = suggest_chart(monthly_df, "monthly_orders")
    assert monthly_spec is not None and monthly_spec.kind == "line"
    monthly_fig = build_figure(monthly_df, monthly_spec)
    assert list(monthly_fig.data[0].y) == [10, 20, 30]

    grouped_df = pd.DataFrame(
        {
            "region": ["East", "East", "West", "West"],
            "category": ["Tech", "Office", "Tech", "Office"],
            "revenue": [100.0, 50.0, 200.0, 80.0],
        }
    )
    grouped_spec = suggest_chart(grouped_df, "rev_by_region_cat")
    assert grouped_spec is not None and grouped_spec.group_by == "category"
    grouped_figs = build_figures(
        AnalysisResult(ok=True, tables={"rev": grouped_df.to_dict(orient="records")})
    )
    assert len(grouped_figs["rev"].data) == 2

    one_row_df = pd.DataFrame(
        [{"Model": "300E", "Price": 56.6, "Horsepower": 217, "MPG": 19}]
    )
    assert suggest_chart(one_row_df, "best_car") is None

