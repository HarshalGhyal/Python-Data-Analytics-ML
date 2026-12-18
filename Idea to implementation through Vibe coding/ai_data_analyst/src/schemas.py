"""
schemas.py
==========
TASK: Define the shared data contracts used by every other module.

Think of these classes as the shapes of Lego blocks:
- profiler.py produces `Issue` blocks.
- The UI turns user choices into `CleaningDecision` blocks.
- cleaner.py applies decisions and writes `CleaningLogEntry` blocks.
- executor.py returns `AnalysisResult` blocks.
- reporter.py reads all of them to build the final report.

Because every module speaks these same shapes, each module can be tested alone.
"""

# TASK 1: Import the standard-library pieces and Pydantic.
# `Literal` restricts a field to a fixed list of allowed strings.
# Pydantic validates data when an object is created and raises a clear error
# instead of letting a typo travel silently through the app.
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

# TASK 2: Define the allowed "words" for each field.
# If you type "medain" instead of "median", Pydantic rejects it immediately.
IssueKind = Literal[
    "missing",
    "duplicate",
    "placeholder",
    "negative_value",
    "invalid_date",
    "future_date",
    "outlier",
    "other",
]
Severity = Literal["low", "medium", "high"]
ActionType = Literal[
    "drop_rows",
    "impute_median",
    "impute_mean",
    "impute_mode",
    "impute_constant",   # e.g. fill a text column with "Unknown"
    "keep_first",
    "keep_last",
    "replace_with_nan",
    "clip",
    "flag_only",
    "skip",
]


# TASK 3: Describe one detected problem.
class Issue(BaseModel):
    # A stable ID such as "NULL-001". Decisions refer back to this ID,
    # so an issue and its fix can always be matched in the report.
    issue_id: str

    kind: IssueKind
    severity: Severity

    # Columns involved. An empty list means the whole row (exact duplicate).
    columns: list[str] = Field(default_factory=list)

    # DataFrame index labels of affected rows.
    # IMPORTANT: loaders.py will call df.reset_index(drop=True) so these labels
    # are unique integers. A duplicated index label makes "drop row 7" ambiguous.
    row_labels: list[int] = Field(default_factory=list)

    # At most 5 rows, converted to plain dicts, for display only.
    sample_rows: list[dict[str, Any]] = Field(default_factory=list)

    suggested_actions: list[ActionType] = Field(default_factory=list)

    # Why the row was flagged, e.g. {"rule": "price < 0"}.
    # Saved so the report can explain the detection, not just the fix.
    detection_params: dict[str, Any] = Field(default_factory=dict)

    message: str = ""

    @property
    def count(self) -> int:
        # TASK: Report how many rows are affected without storing a second copy.
        # Beginner trap: keeping both `count` and `row_labels` lets them disagree.
        # A property always computes from the single source of truth.
        return len(self.row_labels)


# TASK 4: Record what the human chose for one issue.
class CleaningDecision(BaseModel):
    issue_id: str
    action: ActionType

    # For column-specific actions. Empty means "use the issue's columns".
    columns: list[str] = Field(default_factory=list)

    # Extra values the action needs, e.g. {"value": "Unknown"} or
    # {"lower": 0, "upper": 1000}. A dict keeps the decision flexible.
    params: dict[str, Any] = Field(default_factory=dict)

    user_note: str = ""
    decided_at: datetime = Field(default_factory=datetime.now)


# TASK 5: Record what the cleaner ACTUALLY did.
# A decision says "please impute the median". A log entry proves the result.
class CleaningLogEntry(BaseModel):
    # 1, 2, 3... so the report shows the exact order of operations.
    step: int
    issue_id: str
    issue_kind: IssueKind
    action: ActionType
    columns: list[str] = Field(default_factory=list)
    params: dict[str, Any] = Field(default_factory=dict)

    # Row counts before and after this step.
    rows_before: int
    rows_affected: int
    rows_after: int

    message: str = ""
    user_note: str = ""
    timestamp: datetime = Field(default_factory=datetime.now)


# TASK 6: Describe the output of one LLM-generated analysis.
class AnalysisResult(BaseModel):
    ok: bool
    code: str = ""

    # Small computed answers, e.g. {"total_revenue": 12345.6}.
    scalars: dict[str, Any] = Field(default_factory=dict)

    # Named tables, e.g.
    # {"revenue_by_region": [{"region": "East", "revenue": 10.5}]}.
    # Plain dicts keep results JSON-friendly: DataFrames never cross module borders.
    tables: dict[str, list[dict[str, Any]]] = Field(default_factory=dict)

    # Paths of saved PNGs, e.g. ["outputs/charts/q1_bar.png"].
    figure_paths: list[str] = Field(default_factory=list)

    error: str = ""
    duration_ms: int = 0


# TASK 7: Keep one question, its answer, and the evidence together.
# The reporter reads these records to build the Q&A section of the report.
class QARecord(BaseModel):
    question: str
    answer: str
    code: str = ""
    result: AnalysisResult | None = None
    created_at: datetime = Field(default_factory=datetime.now)


InsightCategory = Literal[
    "data_quality",
    "metric_summary",
    "segment_driver",
    "time_trend",
    "correlation",
    "anomaly",
]


# TASK 7b: Describe one automated data insight and its supporting evidence.
class InsightItem(BaseModel):
    insight_id: str
    category: InsightCategory
    title: str
    finding: str
    metrics: dict[str, Any] = Field(default_factory=dict)
    table_name: str = ""
    table_rows: list[dict[str, Any]] = Field(default_factory=list)
    figure_paths: list[str] = Field(default_factory=list)


class DatasetInsights(BaseModel):
    headline: str
    summary_bullets: list[str] = Field(default_factory=list)
    items: list[InsightItem] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)
    generated_at: datetime = Field(default_factory=datetime.now)


# TASK 7c: Describe the narrative storytelling document built from insights & Q&A.
class StoryChapter(BaseModel):
    heading: str
    narrative: str
    highlights: list[str] = Field(default_factory=list)
    table_name: str = ""
    table_rows: list[dict[str, Any]] = Field(default_factory=list)
    figure_paths: list[str] = Field(default_factory=list)


class StoryDocument(BaseModel):
    title: str
    subtitle: str = ""
    executive_hook: str
    chapters: list[StoryChapter] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)
    closing_note: str = ""
    generated_by: Literal["deterministic", "llm_grounded"] = "deterministic"
    generated_at: datetime = Field(default_factory=datetime.now)


# TASK 8: A tiny self-test. Run `python -m src.schemas` from the project root.
# If it prints JSON and "self-test passed", the contracts are valid.
if __name__ == "__main__":
    issue = Issue(
        issue_id="NULL-001",
        kind="missing",
        severity="medium",
        columns=["price"],
        row_labels=[3, 17, 42],
        sample_rows=[{"order_id": 1003, "price": None}],
        suggested_actions=["drop_rows", "impute_median", "flag_only", "skip"],
        detection_params={"rule": "isna"},
        message="3 rows have a missing price",
    )
    print(issue.model_dump_json(indent=2))
    print("issue.count =", issue.count)

    decision = CleaningDecision(
        issue_id="NULL-001",
        action="impute_median",
        columns=["price"],
        user_note="Median is safer than mean for skewed prices",
    )
    print(decision.model_dump_json(indent=2))

    log = CleaningLogEntry(
        step=1,
        issue_id=decision.issue_id,
        issue_kind=issue.kind,
        action=decision.action,
        columns=decision.columns,
        rows_before=1000,
        rows_affected=3,
        rows_after=1000,
        message="Filled 3 missing prices with the median",
    )
    print(log.model_dump_json(indent=2))

    result = AnalysisResult(
        ok=True,
        code="result = {'scalars': {'total': 10}}",
        scalars={"total": 10},
        tables={"by_region": [{"region": "East", "total": 10}]},
        duration_ms=12,
    )
    print(result.model_dump_json(indent=2))

    qa = QARecord(
        question="What is the total?",
        answer="The total is 10.",
        code=result.code,
        result=result,
    )
    print(qa.model_dump_json(indent=2))

    insight = InsightItem(
        insight_id="INS-001",
        category="segment_driver",
        title="East leads revenue",
        finding="East accounts for 100% of total revenue (10).",
        metrics={"top_region": "East", "revenue": 10.0},
    )
    insights = DatasetInsights(
        headline="East drives total revenue of 10",
        summary_bullets=["Total revenue is 10 across 1 region."],
        items=[insight],
        recommendations=["Expand coverage in under-represented regions."],
    )
    story = StoryDocument(
        title="Sales Story",
        executive_hook="East leads the business with 10 in revenue.",
        chapters=[
            StoryChapter(
                heading="Chapter 1: Regional Drivers",
                narrative="East contributed 10 in revenue.",
                highlights=["Top region: East (10)"],
            )
        ],
        recommendations=insights.recommendations,
    )
    assert len(insights.items) == 1
    assert len(story.chapters) == 1

    print("schemas.py self-test passed")
