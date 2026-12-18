"""
state.py
========
TASK: Own the application's memory.

Streamlit reruns the whole script on every widget interaction. Without a
persistent store, the uploaded DataFrame and every cleaning decision would
disappear between clicks. `st.session_state` is that store.

Why this module exists:
- app.py should describe the screen, not remember twenty separate keys.
- Every key lives in one place, so a typo like "clened_df" is found at import
  time instead of silently breaking the UI.
- The class depends on a generic MutableMapping, NOT on Streamlit. That lets
  the self-test run with a plain dict, and it keeps state logic unit-testable.

The flow the phase field enforces:
    empty -> loaded -> profiled -> cleaned
Analytics (Q&A) is only allowed after "cleaned". That is the human-in-the-loop
pause: no LLM question can be asked until the user has reviewed the issues and
applied decisions.
"""

# TASK 1: Imports.
# `MutableMapping` is the interface: dict and st.session_state both implement it.
from collections.abc import MutableMapping
from typing import Any

import pandas as pd

from src.schemas import (
    CleaningDecision,
    CleaningLogEntry,
    DatasetInsights,
    Issue,
    QARecord,
    StoryDocument,
)

# TASK 2: All storage keys share a prefix.
# Streamlit's session_state is shared with widgets, so a plain key like "phase"
# could collide with something else. The prefix makes ownership obvious.
KEY_PREFIX = "ada_"

# The four valid phases. A string Literal would be ideal, but a simple constant
# tuple is enough here and gives a clear error if a typo slips through.
PHASES = ("empty", "loaded", "profiled", "cleaned")


def _defaults() -> dict[str, Any]:
    """
    Return a FRESH set of default values.

    This must be a function, not a module-level dict. A shared dict would let
    two app sessions append to the same list, which is a classic bug.
    """
    return {
        "phase": "empty",
        "source_name": None,
        "source_kind": None,
        "original_df": None,
        "current_df": None,
        "column_names": [],
        "before_issues": [],
        "after_issues": None,
        "decisions": {},
        "cleaning_log": [],
        "qa_records": [],
        "insights": None,
        "story_document": None,
        "profile_options": {},
        "report_paths": {},
    }


class SessionState:
    """
    A typed view over a MutableMapping.

    In app.py:      state = SessionState(st.session_state)
    In a test:      state = SessionState({})
    """

    # TASK 3: Initialization.
    def __init__(self, store: MutableMapping | None = None):
        self._store: MutableMapping = store if store is not None else {}
        self._ensure_defaults()

    def _key(self, name: str) -> str:
        return KEY_PREFIX + name

    def _get(self, name: str):
        return self._store[self._key(name)]

    def _set(self, name: str, value) -> None:
        self._store[self._key(name)] = value

    def _ensure_defaults(self) -> None:
        """Add any missing keys without touching values that already exist."""
        for name, value in _defaults().items():
            full = self._key(name)
            if full not in self._store:
                self._store[full] = value

    # TASK 4: Read-only properties.
    # DataFrames are returned directly because copying 1,000 rows on every
    # widget rerun would be wasteful. Treat them as read-only.
    @property
    def phase(self) -> str:
        return self._get("phase")

    @property
    def has_data(self) -> bool:
        frame = self._get("current_df")
        return isinstance(frame, pd.DataFrame) and not frame.empty

    @property
    def source_name(self) -> str | None:
        return self._get("source_name")

    @property
    def source_kind(self) -> str | None:
        return self._get("source_kind")

    @property
    def original_df(self) -> pd.DataFrame | None:
        return self._get("original_df")

    @property
    def current_df(self) -> pd.DataFrame | None:
        return self._get("current_df")

    @property
    def column_names(self) -> list[str]:
        return list(self._get("column_names"))

    @property
    def before_issues(self) -> list[Issue]:
        return list(self._get("before_issues"))

    @property
    def after_issues(self) -> list[Issue] | None:
        value = self._get("after_issues")
        return None if value is None else list(value)

    @property
    def decisions(self) -> dict[str, CleaningDecision]:
        return dict(self._get("decisions"))

    @property
    def cleaning_log(self) -> list[CleaningLogEntry]:
        return list(self._get("cleaning_log"))

    @property
    def qa_records(self) -> list[QARecord]:
        return list(self._get("qa_records"))

    @property
    def profile_options(self) -> dict:
        return dict(self._get("profile_options"))

    @property
    def report_paths(self) -> dict[str, str]:
        return dict(self._get("report_paths"))

    @property
    def insights(self) -> DatasetInsights | None:
        return self._get("insights")

    @property
    def story_document(self) -> StoryDocument | None:
        return self._get("story_document")

    @property
    def rows_before(self) -> int:
        frame = self.original_df
        return len(frame) if isinstance(frame, pd.DataFrame) else 0

    @property
    def rows_after(self) -> int:
        frame = self.current_df
        return len(frame) if isinstance(frame, pd.DataFrame) else 0

    @property
    def column_count(self) -> int:
        return len(self.column_names)

    # TASK 5: Phase gates.
    def undecided_issues(self) -> list[Issue]:
        """Issues the user has not answered yet, in profiler order."""
        decided = set(self._get("decisions").keys())
        return [
            issue for issue in self._get("before_issues")
            if issue.issue_id not in decided
        ]

    def all_issues_decided(self) -> bool:
        return len(self.undecided_issues()) == 0

    @property
    def can_clean(self) -> bool:
        """
        Cleaning is allowed only after a profile and only when every issue has
        a decision. A 'skip' decision counts, so nothing is forced.
        """
        return self.phase == "profiled" and self.all_issues_decided()

    @property
    def can_analyze(self) -> bool:
        """The human-in-the-loop gate: no Q&A before cleaning is applied."""
        return self.phase == "cleaned" and self.has_data

    def ordered_decisions(self) -> list[CleaningDecision]:
        """
        Return decisions in issue order, not dictionary insertion order.

        cleaner.py applies actions in fixed phases, but building the list in
        profiler order keeps logs and reports stable and reproducible.
        """
        decisions = self._get("decisions")
        return [
            decisions[issue.issue_id]
            for issue in self._get("before_issues")
            if issue.issue_id in decisions
        ]

    # TASK 6: Transitions.
    def set_dataset(
        self,
        df: pd.DataFrame,
        source_name: str,
        source_kind: str = "",
    ) -> None:
        """Start a new session from the freshly loaded DataFrame."""
        if not isinstance(df, pd.DataFrame):
            raise TypeError("df must be a pandas DataFrame")
        if df.empty:
            raise ValueError("The dataset is empty")

        # Deep copy the input so later edits to the caller's frame cannot
        # silently change what the app is analyzing.
        stored = df.copy(deep=True)

        self._set("phase", "loaded")
        self._set("source_name", source_name or "dataset")
        self._set("source_kind", source_kind or "")
        self._set("original_df", stored.copy(deep=True))
        self._set("current_df", stored)
        self._set("column_names", [str(column) for column in df.columns])

        # A new dataset invalidates every downstream result.
        self._set("before_issues", [])
        self._set("after_issues", None)
        self._set("decisions", {})
        self._set("cleaning_log", [])
        self._set("qa_records", [])
        self._set("insights", None)
        self._set("story_document", None)
        self._set("profile_options", {})
        self._set("report_paths", {})

    def set_profile(
        self,
        issues: list[Issue],
        options: dict | None = None,
    ) -> None:
        """
        Store the initial profiler result.

        `options` should be the arguments used for detect_issues() (primary key,
        date columns, and so on) so a post-cleaning re-profile can use the same
        rules.
        """
        if not self.has_data:
            raise RuntimeError("Load a dataset before profiling it")

        issues = list(issues)
        seen: set[str] = set()
        for issue in issues:
            if not isinstance(issue, Issue):
                raise TypeError("issues must contain Issue objects")
            if issue.issue_id in seen:
                raise ValueError(f"Duplicate issue_id '{issue.issue_id}'")
            seen.add(issue.issue_id)

        self._set("before_issues", issues)
        self._set("after_issues", None)
        self._set("decisions", {})
        self._set("profile_options", dict(options or {}))
        self._set("phase", "profiled")
        # A fresh profile invalidates earlier answers and exports.
        self._set("qa_records", [])
        self._set("insights", None)
        self._set("story_document", None)
        self._set("report_paths", {})

    def record_decision(self, decision: CleaningDecision) -> CleaningDecision:
        """Store (or replace) the user's choice for one issue."""
        if self.phase != "profiled":
            raise RuntimeError(
                "Decisions can only be recorded while the dataset is profiled"
            )
        if not isinstance(decision, CleaningDecision):
            raise TypeError("decision must be a CleaningDecision")

        known = {issue.issue_id for issue in self._get("before_issues")}
        if decision.issue_id not in known:
            raise ValueError(
                f"Unknown issue_id '{decision.issue_id}'"
            )

        decisions = self._get("decisions")
        decisions[decision.issue_id] = decision
        return decision

    def clear_decision(self, issue_id: str) -> None:
        self._get("decisions").pop(issue_id, None)

    def set_cleaning_result(
        self,
        cleaned_df: pd.DataFrame,
        log: list[CleaningLogEntry],
        after_issues: list[Issue] | None = None,
    ) -> None:
        """
        Store the output of cleaner.apply_decisions().

        `after_issues` is the re-profile of the cleaned frame. Pass None if no
        re-profile was run; pass [] if it was run and nothing remains.
        """
        if self.phase != "profiled":
            raise RuntimeError("Profile the dataset before applying cleaning")
        if not self.all_issues_decided():
            raise RuntimeError(
                "Every issue needs a decision before cleaning can be applied"
            )
        if not isinstance(cleaned_df, pd.DataFrame) or cleaned_df.empty:
            raise ValueError("cleaned_df must be a non-empty DataFrame")

        self._set("current_df", cleaned_df.copy(deep=True))
        self._set("cleaning_log", list(log))
        self._set(
            "after_issues",
            None if after_issues is None else list(after_issues),
        )
        self._set("phase", "cleaned")
        # Cleaning changes the data, so old answers and exports are stale.
        self._set("qa_records", [])
        self._set("insights", None)
        self._set("story_document", None)
        self._set("report_paths", {})

    def set_after_profile(self, issues: list[Issue]) -> None:
        """
        Update the post-cleaning profile without re-running cleaning.

        Useful for a 'Re-check issues' button after cleaning. It does not touch
        the Q&A history because the underlying data has not changed.
        """
        if self.phase != "cleaned":
            raise RuntimeError(
                "A post-cleaning profile requires a cleaned dataset"
            )
        self._set("after_issues", list(issues))

    def add_qa_record(self, record: QARecord) -> QARecord:
        """Append one grounded answer, but only after cleaning."""
        if not self.can_analyze:
            raise RuntimeError(
                "Analytics is locked until cleaning is applied"
            )
        if not isinstance(record, QARecord):
            raise TypeError("record must be a QARecord")

        records = self._get("qa_records")
        records.append(record)
        self._set("story_document", None)
        return record

    def clear_qa_records(self) -> None:
        self._set("qa_records", [])
        self._set("story_document", None)
        self._set("report_paths", {})

    def set_insights(self, insights: DatasetInsights) -> None:
        if not self.can_analyze:
            raise RuntimeError(
                "Insights require a cleaned dataset"
            )
        if not isinstance(insights, DatasetInsights):
            raise TypeError("insights must be a DatasetInsights")
        self._set("insights", insights)
        self._set("story_document", None)

    def set_story_document(self, story: StoryDocument) -> None:
        if not self.can_analyze:
            raise RuntimeError(
                "Storytelling requires a cleaned dataset"
            )
        if not isinstance(story, StoryDocument):
            raise TypeError("story must be a StoryDocument")
        self._set("story_document", story)

    def set_report_paths(
        self,
        markdown_path: str,
        pdf_path: str,
        story_markdown_path: str | None = None,
        story_pdf_path: str | None = None,
    ) -> None:
        paths = {"markdown": markdown_path, "pdf": pdf_path}
        if story_markdown_path:
            paths["story_markdown"] = story_markdown_path
        if story_pdf_path:
            paths["story_pdf"] = story_pdf_path
        self._set("report_paths", paths)

    # TASK 7: Convert state into the reporter's input.
    def to_report_data(self):
        """
        Build a reporter.ReportData from the current session.

        The import is local so importing state.py does not pull in ReportLab
        and Matplotlib at app startup.
        """
        if not self.has_data:
            raise RuntimeError("There is no dataset to report on")

        from src.reporter import ReportData

        return ReportData(
            dataset_name=self.source_name or "dataset",
            rows_before=self.rows_before,
            rows_after=self.rows_after,
            column_count=self.column_count,
            before_issues=self.before_issues,
            cleaning_log=self.cleaning_log,
            qa_records=self.qa_records,
            after_issues=self.after_issues,
            column_names=self.column_names,
            insights=self.insights,
        )

    # TASK 8: Utility.
    def summary(self) -> dict:
        """Small dictionary for a sidebar status panel."""
        return {
            "phase": self.phase,
            "source": self.source_name,
            "rows_before": self.rows_before,
            "rows_after": self.rows_after,
            "columns": self.column_count,
            "issues_before": len(self.before_issues),
            "issues_after": (
                None if self.after_issues is None else len(self.after_issues)
            ),
            "qa_records": len(self.qa_records),
        }

    def reset(self) -> None:
        """Clear every key this class owns, keeping the store object."""
        for name, value in _defaults().items():
            self._store[self._key(name)] = value


# TASK 9: Self-test. Run: python -m src.state
if __name__ == "__main__":
    import sys

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    # 9a: A fresh state is empty and locked.
    store: dict = {}
    state = SessionState(store)
    assert state.phase == "empty"
    assert state.has_data is False
    assert state.can_clean is False
    assert state.can_analyze is False
    print("fresh :", state.summary())

    # 9b: Loading a dataset stores deep copies.
    frame = pd.DataFrame(
        {
            "order_id": [1, 2, 3],
            "region": ["East", "West", "East"],
            "revenue": [10.0, 20.0, 30.0],
        }
    )
    state.set_dataset(frame, "sales.csv", "csv")
    assert state.phase == "loaded"
    assert state.has_data is True
    assert state.rows_before == 3
    assert state.rows_after == 3
    assert state.column_names == ["order_id", "region", "revenue"]

    # Mutating the caller's frame must not change stored state.
    frame.loc[0, "revenue"] = 999.0
    assert state.current_df.loc[0, "revenue"] == 10.0
    print("loaded:", state.summary())

    # 9c: Profiling changes the phase and requires one decision per issue.
    issues = [
        Issue(
            issue_id="NULL-revenue",
            kind="missing",
            severity="high",
            columns=["revenue"],
            row_labels=[1],
            message="1 missing revenue",
        ),
        Issue(
            issue_id="DUP-exact",
            kind="duplicate",
            severity="medium",
            row_labels=[2],
            message="1 duplicate row",
        ),
    ]
    state.set_profile(issues, options={"primary_key": "order_id"})
    assert state.phase == "profiled"
    assert state.can_clean is False
    assert len(state.undecided_issues()) == 2
    assert state.profile_options["primary_key"] == "order_id"

    # Unknown issue IDs and wrong phases are rejected.
    try:
        state.record_decision(
            CleaningDecision(issue_id="NOT-REAL", action="skip")
        )
        raise AssertionError("unknown issue_id should have raised")
    except ValueError:
        pass

    # 9d: Record decisions and check ordering.
    state.record_decision(
        CleaningDecision(issue_id="NULL-revenue", action="impute_median")
    )
    assert state.can_clean is False  # one issue still undecided
    state.record_decision(
        CleaningDecision(issue_id="DUP-exact", action="keep_first")
    )
    assert state.can_clean is True
    assert state.all_issues_decided() is True
    assert [d.issue_id for d in state.ordered_decisions()] == [
        "NULL-revenue",
        "DUP-exact",
    ]

    # 9e: Replacing a decision keeps one entry per issue.
    state.record_decision(
        CleaningDecision(issue_id="NULL-revenue", action="flag_only")
    )
    assert len(state.decisions) == 2
    assert state.decisions["NULL-revenue"].action == "flag_only"
    state.record_decision(
        CleaningDecision(issue_id="NULL-revenue", action="impute_median")
    )

    # 9f: Cleaning result unlocks analytics.
    cleaned = frame.copy(deep=True)
    cleaned.loc[1, "revenue"] = cleaned["revenue"].median()
    log = [
        CleaningLogEntry(
            step=1,
            issue_id="DUP-exact",
            issue_kind="duplicate",
            action="keep_first",
            rows_before=3,
            rows_affected=1,
            rows_after=2,
            message="Dropped 1 duplicate row",
        )
    ]
    after = [
        Issue(
            issue_id="OUTLIER-revenue",
            kind="outlier",
            severity="low",
            columns=["revenue"],
            row_labels=[2],
            message="1 outlier remains",
        )
    ]
    state.set_cleaning_result(cleaned, log, after)
    assert state.phase == "cleaned"
    assert state.can_analyze is True
    assert state.rows_after == 3
    assert state.after_issues is not None
    assert len(state.after_issues) == 1
    print("cleaned:", state.summary())

    # 9g: Q&A is allowed only after cleaning.
    record = QARecord(
        question="What is the total revenue?",
        answer="The total revenue is 60.",
    )
    state.add_qa_record(record)
    assert len(state.qa_records) == 1

    locked = SessionState({})
    locked.set_dataset(frame, "sales.csv", "csv")
    try:
        locked.add_qa_record(record)
        raise AssertionError("Q&A before cleaning should have raised")
    except RuntimeError:
        pass

    # 9h: State persists across a simulated Streamlit rerun.
    rerun = SessionState(store)
    assert rerun.phase == "cleaned"
    assert rerun.source_name == "sales.csv"
    assert len(rerun.qa_records) == 1
    assert len(rerun.cleaning_log) == 1
    print("rerun :", rerun.summary())

    # 9i: Report data carries the right counts and the None-vs-[] distinction.
    report_data = rerun.to_report_data()
    assert report_data.dataset_name == "sales.csv"
    assert report_data.rows_before == 3
    assert report_data.rows_after == 3
    assert report_data.column_count == 3
    assert len(report_data.before_issues) == 2
    assert len(report_data.cleaning_log) == 1
    assert len(report_data.qa_records) == 1
    assert report_data.after_issues is not None
    assert len(report_data.after_issues) == 1
    assert report_data.column_names == ["order_id", "region", "revenue"]

    # A manual re-check can replace the after-profile without touching Q&A.
    rerun.set_after_profile([])
    assert rerun.after_issues == []
    assert len(rerun.qa_records) == 1

    # 9j: Defaults are isolated between sessions.
    other = SessionState({})
    assert other.phase == "empty"
    assert other.before_issues == []
    other.set_dataset(frame, "other.csv")
    assert rerun.source_name == "sales.csv"

    # 9k: Report paths and reset.
    rerun.set_report_paths("outputs/reports/r.md", "outputs/reports/r.pdf")
    assert rerun.report_paths["markdown"].endswith("r.md")
    rerun.reset()
    assert rerun.phase == "empty"
    assert rerun.has_data is False
    assert rerun.report_paths == {}

    # 9l: Duplicate profiler IDs are rejected.
    dup_state = SessionState({})
    dup_state.set_dataset(frame.copy(deep=True), "dup.csv")
    try:
        dup_state.set_profile([issues[0], issues[0]])
        raise AssertionError("duplicate issue_id should have raised")
    except ValueError:
        pass

    print("\nstate.py self-test passed")
