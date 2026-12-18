"""
cleaner.py
==========
TASK: Apply the human's decisions to the raw DataFrame and record exactly
what happened, in a CleaningLogEntry for every decision.

Core promises:
1. The input DataFrame is never modified. We work on a deep copy.
2. Every decision produces exactly one log entry, including "skip".
3. Rows that were already dropped are ignored safely and the log records that.
4. Imputation statistics are computed on the CURRENT data and the exact value
   used is stored in the log, so the report is reproducible.
5. Application order is fixed by action phase, not by the UI's widget order:
      phase 1: drop_rows / keep_first / keep_last
      phase 2: replace_with_nan / clip / placeholder imputation
      phase 3: impute median / mean / mode / constant
      phase 4: flag_only / skip
   This ordering matters. Dropping rows before imputing prevents the median
   from being calculated on rows that no longer exist. Normalizing placeholders
   before imputing prevents "N/A" from winning a mode vote.
"""

# TASK 1: Imports.
import re
from numbers import Number

import numpy as np
import pandas as pd
from pandas.api.types import is_datetime64_any_dtype, is_integer_dtype, is_numeric_dtype

from src.profiler import parse_dates_naive
from src.schemas import CleaningDecision, CleaningLogEntry, Issue


# TASK 2: Small helpers.

def _present_labels(df: pd.DataFrame, issue: Issue) -> list[int]:
    """Return the issue's row labels that still exist after earlier drops."""
    return [int(label) for label in issue.row_labels if label in df.index]


def _removed_note(removed: int) -> str:
    if removed <= 0:
        return ""
    return f" ({removed} target rows were already removed)"


def _json_safe(value):
    """Convert numpy scalars and Timestamps into values the log can store."""
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if hasattr(value, "item"):
        try:
            return value.item()
        except (ValueError, AttributeError):
            return value
    return value


def _resolve_columns(df: pd.DataFrame, issue: Issue, decision: CleaningDecision) -> list[str]:
    """
    Pick the columns to act on.

    If the decision names columns, they must be real columns and must belong to
    the issue. This prevents a stale UI from editing an unrelated column.
    """
    columns = list(decision.columns) if decision.columns else list(issue.columns)

    if not columns:
        raise ValueError(
            f"Action '{decision.action}' needs a column, but issue "
            f"'{issue.issue_id}' has none"
        )

    for column in columns:
        if column not in df.columns:
            raise ValueError(f"Column '{column}' no longer exists")
        if issue.columns and column not in issue.columns:
            raise ValueError(
                f"Column '{column}' is not part of issue '{issue.issue_id}'"
            )

    return columns


def _phase(issue: Issue, action: str) -> int:
    """Map an action to its fixed execution phase."""
    if action in {"drop_rows", "keep_first", "keep_last"}:
        return 1
    if action in {"replace_with_nan", "clip"}:
        return 2
    if action == "impute_constant" and issue.kind == "placeholder":
        # Resolve placeholders before any statistical imputation sees them.
        return 2
    if action in {"impute_median", "impute_mean", "impute_mode", "impute_constant"}:
        return 3
    return 4


def _flag_column_name(df: pd.DataFrame, issue_id: str) -> str:
    """Build a readable boolean column name such as flag_null_region."""
    base = "flag_" + re.sub(r"[^a-zA-Z0-9]+", "_", issue_id).strip("_").lower()

    if base not in df.columns:
        return base

    name = base
    counter = 2
    while name in df.columns:
        name = f"{base}_{counter}"
        counter += 1
    return name


def _promote_int_to_float(df: pd.DataFrame, column: str) -> None:
    """Promote numpy integer columns to float64 before storing floats/NaNs."""
    dtype = df[column].dtype
    if is_integer_dtype(dtype) and not isinstance(dtype, pd.api.extensions.ExtensionDtype):
        df[column] = df[column].astype("float64")


def _format_bound(value) -> str:
    if value is None:
        return "None"
    return f"{float(value):.6g}"


# TASK 3: Duplicate handling.
# The profiler marked the extra rows for keep='first'. If the user chooses
# keep='last', the rows to drop are different, so we recompute from the issue's
# subset instead of reusing the stale labels.
def _apply_duplicate_keep(df: pd.DataFrame, issue: Issue, keep: str) -> int:
    if issue.kind != "duplicate":
        raise ValueError(f"'{keep}' is only valid for duplicate issues")

    subset = issue.detection_params.get("subset") or list(df.columns)
    primary_key = issue.detection_params.get("primary_key")

    if primary_key:
        # Match the profiler: null keys were never considered duplicates.
        candidates = df[df[primary_key].notna()]
    else:
        candidates = df

    drop_mask = candidates.duplicated(subset=subset, keep=keep)
    drop_labels = [int(label) for label in candidates.index[drop_mask]]

    df.drop(index=drop_labels, inplace=True)
    return len(drop_labels)


# TASK 4: Value replacement.
def _apply_replace_with_nan(
    df: pd.DataFrame,
    issue: Issue,
    columns: list[str],
    present: list[int],
) -> int:
    changed_labels: set[int] = set()

    for column in columns:
        values = df.loc[present, column]

        if issue.kind == "placeholder":
            tokens = set(issue.detection_params.get("tokens", {}))
            mask = values.isin(tokens)
        elif issue.kind == "negative_value":
            mask = values < 0
        else:
            # Dates and outliers: the profile already identified these labels.
            mask = values.notna()

        target = mask[mask].index
        if len(target) > 0:
            if is_datetime64_any_dtype(df[column]):
                df.loc[target, column] = pd.NaT
            else:
                _promote_int_to_float(df, column)
                df.loc[target, column] = np.nan
        changed_labels.update(int(label) for label in target)

    return len(changed_labels)


# TASK 5: Clipping bounds.
def _clip_bounds(issue: Issue, decision: CleaningDecision) -> tuple:
    if "lower" in decision.params or "upper" in decision.params:
        lower = decision.params.get("lower")
        upper = decision.params.get("upper")
    elif issue.kind == "negative_value":
        lower, upper = 0, None
    elif issue.kind == "outlier":
        lower = issue.detection_params.get("lower_fence")
        upper = issue.detection_params.get("upper_fence")
    else:
        raise ValueError(
            f"'clip' is not supported for issue kind '{issue.kind}'. "
            "Pass explicit lower/upper in params if you really want it."
        )

    if lower is None and upper is None:
        raise ValueError("clip needs at least one bound (lower or upper)")

    return lower, upper


def _apply_clip(
    df: pd.DataFrame,
    issue: Issue,
    decision: CleaningDecision,
    columns: list[str],
    present: list[int],
    lower,
    upper,
) -> int:
    changed_labels: set[int] = set()

    for column in columns:
        if not is_numeric_dtype(df[column]):
            raise ValueError(f"Cannot clip non-numeric column '{column}'")

        before = df.loc[present, column]
        mask = pd.Series(False, index=before.index)
        if lower is not None:
            mask = mask | (before < lower)
        if upper is not None:
            mask = mask | (before > upper)
        mask = mask & before.notna()

        target = mask[mask].index
        if len(target) > 0:
            clipped = before.loc[target].clip(lower=lower, upper=upper)
            if not is_integer_dtype(clipped.dtype):
                _promote_int_to_float(df, column)
            df.loc[target, column] = clipped
        changed_labels.update(int(label) for label in target)

    return len(changed_labels)


# TASK 6: Imputation.
# Target cells differ by issue kind: a missing issue targets NaN, a placeholder
# issue targets the placeholder tokens, a date issue targets the bad dates.
def _impute_target_labels(
    df: pd.DataFrame,
    issue: Issue,
    column: str,
    present: list[int],
) -> pd.Index:
    values = df.loc[present, column]

    if issue.kind == "missing":
        mask = values.isna()
    elif issue.kind == "placeholder":
        tokens = set(issue.detection_params.get("tokens", {}))
        mask = values.isin(tokens)
    elif issue.kind in {"invalid_date", "future_date"}:
        mask = values.notna()
    elif issue.kind == "negative_value":
        mask = values < 0
    elif issue.kind == "outlier":
        lower = issue.detection_params.get("lower_fence")
        upper = issue.detection_params.get("upper_fence")
        mask = pd.Series(False, index=values.index)
        if lower is not None:
            mask = mask | (values < lower)
        if upper is not None:
            mask = mask | (values > upper)
        mask = mask & values.notna()
    else:
        mask = values.isna()

    return mask[mask].index


def _stat_source(df: pd.DataFrame, issue: Issue, column: str) -> pd.Series:
    """
    Select the "good" values used to compute a median/mean/mode.

    For example, do not let placeholder strings or negative prices drag the
    statistic in the wrong direction.
    """
    series = df[column]

    if issue.kind == "placeholder":
        tokens = set(issue.detection_params.get("tokens", {}))
        return series[~series.isin(tokens)]

    if issue.kind == "negative_value":
        return series[series >= 0]

    if issue.kind == "outlier":
        lower = issue.detection_params.get("lower_fence")
        upper = issue.detection_params.get("upper_fence")
        good = series.notna()
        if lower is not None:
            good = good & (series >= lower)
        if upper is not None:
            good = good & (series <= upper)
        return series[good]

    if issue.kind == "invalid_date":
        parsed = parse_dates_naive(series)
        return parsed.dropna()

    if issue.kind == "future_date":
        parsed = parse_dates_naive(series)
        today = pd.Timestamp(issue.detection_params["today"])
        if today.tzinfo is not None:
            today = today.tz_localize(None)
        return parsed[parsed <= today].dropna()

    return series


def _is_number(value) -> bool:
    return isinstance(value, Number) and not isinstance(value, bool)


def _compute_fill_value(
    df: pd.DataFrame,
    issue: Issue,
    decision: CleaningDecision,
    column: str,
):
    if decision.action == "impute_constant":
        if "value" not in decision.params:
            raise ValueError("impute_constant requires params={'value': ...}")

        value = decision.params["value"]
        if value is None:
            raise ValueError("impute_constant value cannot be None")
        if isinstance(value, (list, dict, set, tuple)):
            raise ValueError("impute_constant value must be a single scalar")

        if is_numeric_dtype(df[column]) and not _is_number(value):
            raise ValueError(
                f"Cannot put non-numeric constant {value!r} into numeric "
                f"column '{column}'"
            )
        return value

    source = _stat_source(df, issue, column)

    if decision.action == "impute_median":
        if not is_numeric_dtype(source):
            raise ValueError(f"median is only valid for numeric columns ('{column}')")
        value = source.median()

    elif decision.action == "impute_mean":
        if not is_numeric_dtype(source):
            raise ValueError(f"mean is only valid for numeric columns ('{column}')")
        value = source.mean()

    elif decision.action == "impute_mode":
        value_counts = source.value_counts(dropna=True)
        if value_counts.empty:
            raise ValueError(f"Cannot compute a mode for '{column}'")
        value = value_counts.index[0]

    else:
        raise ValueError(f"Unknown imputation action '{decision.action}'")

    if pd.isna(value):
        raise ValueError(f"Cannot impute '{column}': no usable values")

    return value


def _apply_impute(
    df: pd.DataFrame,
    issue: Issue,
    decision: CleaningDecision,
    columns: list[str],
    present: list[int],
) -> tuple[int, dict[str, object]]:
    changed_labels: set[int] = set()
    fill_values: dict[str, object] = {}

    for column in columns:
        value = _compute_fill_value(df, issue, decision, column)
        target = _impute_target_labels(df, issue, column, present)

        if is_datetime64_any_dtype(df[column]):
            if isinstance(value, str):
                value = pd.Timestamp(value)
        elif isinstance(value, pd.Timestamp):
            if (
                value.hour == 0
                and value.minute == 0
                and value.second == 0
                and value.microsecond == 0
            ):
                value = value.strftime("%Y-%m-%d")
            else:
                value = value.isoformat()

        if len(target) > 0:
            if isinstance(value, (float, np.floating)):
                _promote_int_to_float(df, column)
            df.loc[target, column] = value
        changed_labels.update(int(label) for label in target)
        fill_values[column] = _json_safe(value)

    return len(changed_labels), fill_values


# TASK 7: Flagging.
def _apply_flag(df: pd.DataFrame, issue: Issue, present: list[int]) -> tuple[int, str]:
    flag_column = _flag_column_name(df, issue.issue_id)

    if flag_column not in df.columns:
        df[flag_column] = False

    mask = df.index.isin(present)
    current = df[flag_column].to_numpy(dtype=bool)
    new_flags = mask & ~current

    df[flag_column] = current | mask
    return int(new_flags.sum()), flag_column


# TASK 8: Build one log entry.
def _make_entry(
    step: int,
    issue: Issue,
    decision: CleaningDecision,
    rows_before: int,
    rows_after: int,
    rows_affected: int,
    message: str,
    extra_params: dict | None = None,
    columns: list[str] | None = None,
) -> CleaningLogEntry:
    params = dict(decision.params)
    if extra_params:
        params.update(extra_params)

    used_columns = (
        list(columns)
        if columns is not None
        else list(decision.columns) if decision.columns else list(issue.columns)
    )

    return CleaningLogEntry(
        step=step,
        issue_id=issue.issue_id,
        issue_kind=issue.kind,
        action=decision.action,
        columns=used_columns,
        params=params,
        rows_before=rows_before,
        rows_affected=rows_affected,
        rows_after=rows_after,
        message=message,
        user_note=decision.user_note,
    )


# TASK 9: The public entry point.
def apply_decisions(
    raw_df: pd.DataFrame,
    issues: list[Issue],
    decisions: list[CleaningDecision],
) -> tuple[pd.DataFrame, list[CleaningLogEntry]]:
    """
    Apply decisions and return (cleaned_copy, cleaning_log).

    The returned DataFrame keeps the original row labels (minus dropped rows).
    We do not reset the index here, because that would break any later
    reference to the rows the user saw in the profiling table.
    """
    # TASK 9a: Validate the issue/decision mapping before touching data.
    issue_map: dict[str, Issue] = {}
    for issue in issues:
        if issue.issue_id in issue_map:
            raise ValueError(f"Duplicate issue_id '{issue.issue_id}'")
        issue_map[issue.issue_id] = issue

    decision_map: dict[str, CleaningDecision] = {}
    for decision in decisions:
        if decision.issue_id not in issue_map:
            raise ValueError(
                f"Decision refers to unknown issue_id '{decision.issue_id}'"
            )
        if decision.issue_id in decision_map:
            raise ValueError(
                f"Multiple decisions for issue_id '{decision.issue_id}'"
            )
        decision_map[decision.issue_id] = decision

    # TASK 9b: Work on a deep copy so raw_df cannot be mutated by accident.
    working = raw_df.copy(deep=True)
    log: list[CleaningLogEntry] = []

    # TASK 9c: Apply actions phase by phase, issues in profiler order.
    for phase in (1, 2, 3, 4):
        for issue in issues:
            decision = decision_map.get(issue.issue_id)
            if decision is None or _phase(issue, decision.action) != phase:
                continue

            rows_before = len(working)
            present = _present_labels(working, issue)
            already_removed = len(issue.row_labels) - len(present)

            action = decision.action
            extra_params: dict = {}
            log_columns: list[str] | None = None

            # --- Phase 1: structural changes ---
            if action in {"keep_first", "keep_last"}:
                keep = "first" if action == "keep_first" else "last"
                affected = _apply_duplicate_keep(working, issue, keep)
                extra_params = {
                    "kept": keep,
                    "subset": issue.detection_params.get("subset", []),
                }
                message = f"Dropped {affected} duplicate rows (kept {keep})"

            elif action == "drop_rows":
                affected = len(present)
                working.drop(index=present, inplace=True)
                message = f"Dropped {affected} rows" + _removed_note(already_removed)

            # --- Phase 2: normalization ---
            elif action == "replace_with_nan":
                columns = _resolve_columns(working, issue, decision)
                affected = _apply_replace_with_nan(
                    working, issue, columns, present
                )
                extra_params = {"rows_already_removed": already_removed}
                message = (
                    f"Replaced {affected} values with NaN in "
                    f"{', '.join(columns)}" + _removed_note(already_removed)
                )

            elif action == "clip":
                columns = _resolve_columns(working, issue, decision)
                lower, upper = _clip_bounds(issue, decision)
                affected = _apply_clip(
                    working, issue, decision, columns, present, lower, upper
                )
                extra_params = {
                    "lower": None if lower is None else float(lower),
                    "upper": None if upper is None else float(upper),
                    "rows_already_removed": already_removed,
                }
                message = (
                    f"Clipped {affected} values in {', '.join(columns)} "
                    f"to [lower={_format_bound(lower)}, upper={_format_bound(upper)}]"
                    + _removed_note(already_removed)
                )

            # --- Phase 3: imputation ---
            elif action.startswith("impute_"):
                columns = _resolve_columns(working, issue, decision)
                affected, fill_values = _apply_impute(
                    working, issue, decision, columns, present
                )
                extra_params = {
                    "fill_values": fill_values,
                    "rows_already_removed": already_removed,
                }
                detail = ""
                if len(fill_values) == 1:
                    only_column = next(iter(fill_values))
                    detail = f" (value {fill_values[only_column]!r})"

                statistic = action.replace("impute_", "")
                column_text = ", ".join(columns)

                if issue.kind == "missing":
                    message = (
                        f"Filled {affected} missing cells in {column_text} "
                        f"with {statistic}{detail}"
                    )
                elif issue.kind == "placeholder":
                    message = (
                        f"Replaced {affected} placeholder values in {column_text} "
                        f"with {statistic}{detail}"
                    )
                elif issue.kind in {"invalid_date", "future_date"}:
                    message = (
                        f"Replaced {affected} bad dates in {column_text} "
                        f"with {statistic}{detail}"
                    )
                elif issue.kind == "negative_value":
                    message = (
                        f"Replaced {affected} negative values in {column_text} "
                        f"with {statistic}{detail}"
                    )
                else:
                    message = (
                        f"Filled {affected} cells in {column_text} "
                        f"with {statistic}{detail}"
                    )

                message += _removed_note(already_removed)

            # --- Phase 4: flags and skips ---
            elif action == "flag_only":
                affected, flag_column = _apply_flag(working, issue, present)
                log_columns = [flag_column]
                extra_params = {"flag_column": flag_column}
                message = f"Flagged {affected} rows in '{flag_column}'"

            elif action == "skip":
                affected = 0
                message = "Skipped; no changes applied"

            else:
                raise ValueError(f"Unsupported action '{action}'")

            rows_after = len(working)
            log.append(
                _make_entry(
                    step=len(log) + 1,
                    issue=issue,
                    decision=decision,
                    rows_before=rows_before,
                    rows_after=rows_after,
                    rows_affected=affected,
                    message=message,
                    extra_params=extra_params,
                    columns=log_columns,
                )
            )

    # TASK 9d: Return the cleaned copy and the audit trail.
    return working, log


# TASK 10: Self-test. Run: python -m src.cleaner
if __name__ == "__main__":
    import json
    from pathlib import Path

    from src.loaders import load_csv
    from src.profiler import detect_issues

    root = Path(__file__).resolve().parents[1]
    raw = load_csv(root / "sample_data" / "messy_sales_1000.csv")
    truth = json.loads(
        (root / "sample_data" / "messy_sales_1000.truth.json").read_text(
            encoding="utf-8"
        )
    )

    original_shape = raw.shape
    original_nulls = int(raw.isna().sum().sum())

    issues = detect_issues(
        raw,
        primary_key="order_id",
        today=truth["generated_on"],
    )

    # TASK 10a: Turn every issue into a beginner-friendly decision.
    decisions: list[CleaningDecision] = []

    for issue in issues:
        column = issue.columns[0] if issue.columns else None
        params: dict = {}

        if issue.kind == "missing":
            if column in {"quantity", "unit_price", "revenue"}:
                action = "impute_median"
            elif column in {"region", "category", "payment_method"}:
                action = "impute_mode"
            else:
                action = "impute_constant"
                params = {"value": "Unknown"}

        elif issue.kind == "placeholder":
            action = "impute_constant"
            params = {"value": "Unknown"}

        elif issue.kind == "duplicate":
            action = "keep_first"

        elif issue.kind == "negative_value":
            action = "clip"

        elif issue.kind in {"invalid_date", "future_date"}:
            action = "replace_with_nan"

        elif issue.kind == "outlier":
            action = "clip" if column == "quantity" else "flag_only"

        else:
            action = "skip"

        decisions.append(
            CleaningDecision(
                issue_id=issue.issue_id,
                action=action,
                columns=[column] if column else [],
                params=params,
                user_note="cleaner self-test",
            )
        )

    # TASK 10b: Apply and inspect.
    cleaned, cleaning_log = apply_decisions(raw, issues, decisions)

    print(f"{'STEP':<6}{'ACTION':<20}{'ISSUE':<28}{'AFFECTED':>9}  MESSAGE")
    print("-" * 110)
    for entry in cleaning_log:
        print(
            f"{entry.step:<6}{entry.action:<20}{entry.issue_id:<28}"
            f"{entry.rows_affected:>9}  {entry.message}"
        )

    # TASK 10c: Assertions.
    assert raw.shape == original_shape, "raw_df was mutated"
    assert int(raw.isna().sum().sum()) == original_nulls, "raw_df values changed"
    assert len(cleaning_log) == len(decisions), "one log entry per decision expected"

    assert [entry.step for entry in cleaning_log] == list(
        range(1, len(cleaning_log) + 1)
    ), "log steps must be sequential"

    for entry in cleaning_log:
        if entry.action in {"drop_rows", "keep_first", "keep_last"}:
            assert entry.rows_after == entry.rows_before - entry.rows_affected, (
                f"row maths wrong at step {entry.step}"
            )
        else:
            assert entry.rows_after == entry.rows_before, (
                f"non-drop action changed row count at step {entry.step}"
            )

    for column in ["quantity", "unit_price", "revenue"]:
        assert not (cleaned[column] < 0).any(), f"negative values remain in {column}"

    for column in [
        "customer_id",
        "region",
        "category",
        "quantity",
        "unit_price",
        "payment_method",
        "revenue",
    ]:
        remaining_nulls = int(cleaned[column].isna().sum())
        assert remaining_nulls == 0, f"{remaining_nulls} nulls remain in {column}"

    assert int(cleaned.duplicated().sum()) == 0, "exact duplicates remain"
    assert int(cleaned.duplicated(subset=["order_id"]).sum()) == 0, (
        "order_id duplicates remain"
    )

    flag_columns = [column for column in cleaned.columns if column.startswith("flag_")]
    assert flag_columns, "flag_only did not create a flag column"
    assert bool(cleaned[flag_columns].to_numpy().any()), "flag column has no True values"

    impute_entries = [
        entry for entry in cleaning_log if entry.action.startswith("impute_")
    ]
    assert impute_entries, "no imputation happened"
    assert all("fill_values" in entry.params for entry in impute_entries), (
        "imputation log must store the exact values used"
    )

    # Re-profile the cleaned data: the fixed problem types must be gone.
    remaining_issues = detect_issues(
        cleaned,
        primary_key="order_id",
        today=truth["generated_on"],
    )
    forbidden_kinds = {
        "duplicate",
        "negative_value",
        "placeholder",
        "invalid_date",
        "future_date",
    }
    leftover = [
        issue for issue in remaining_issues if issue.kind in forbidden_kinds
    ]
    assert not leftover, [
        (issue.kind, issue.columns) for issue in leftover
    ]

    print("-" * 110)
    print("remaining issues after cleaning (the UI would ask about these next):")
    if not remaining_issues:
        print("  (none)")
    for issue in remaining_issues:
        print(f"  {issue.issue_id}: {issue.count} rows")

    print("-" * 110)
    print(f"rows: {original_shape[0]} -> {len(cleaned)}")
    print(f"flag columns: {flag_columns}")
    print("cleaner.py self-test passed")
