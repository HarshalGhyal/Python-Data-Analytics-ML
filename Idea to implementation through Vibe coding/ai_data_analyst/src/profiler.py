"""
profiler.py
===========
TASK: Read a DataFrame and report data-quality problems as Issue objects.

Hard rules:
1. READ-ONLY. This module never changes the DataFrame.
2. Deterministic issue IDs, so a CleaningDecision can point at the same issue
   after a Streamlit rerun.
3. Every issue stores the parameters that produced it, so the final report can
   explain WHY a row was flagged, not just that it was flagged.

What this module does NOT do:
- It does not decide what to do. That is the human's job in the UI.
- It does not parse or fill dates. It only reports rows that fail parsing.
"""

# TASK 1: Imports.
import json
import re
from pathlib import Path

import pandas as pd
from pandas.api.types import (
    is_bool_dtype,
    is_datetime64_any_dtype,
    is_numeric_dtype,
    is_object_dtype,
    is_string_dtype,
)

from src.schemas import ActionType, Issue

# TASK 2: Configuration defaults.
# These are symbols that almost always mean "no value" in a real dataset.
# "unknown" is deliberately NOT here: it can be a legitimate category.
DEFAULT_PLACEHOLDER_TOKENS = {
    "N/A",
    "n/a",
    "NA",
    "na",
    "?",
    "??",
    "null",
    "NULL",
    "None",
    "none",
    "-",
    "--",
}

# Column-name keywords that should never be negative.
# Names lie, so the user can override this list in detect_issues().
NEGATIVE_KEYWORDS = (
    "price",
    "quantity",
    "qty",
    "amount",
    "revenue",
    "cost",
    "total",
    "discount",
)


# TASK 3: Small helpers.

def _slug(text: str) -> str:
    """Turn 'unit price' or 'N/A' into a safe ID fragment like 'unit-price'."""
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "-", str(text)).strip("-").lower()
    return cleaned or "value"


def _labels(mask: pd.Series) -> list[int]:
    """Return the integer index labels where a boolean Series is True."""
    return [int(label) for label in mask[mask].index]


def _sample_rows(df: pd.DataFrame, labels: list[int], limit: int = 5) -> list[dict]:
    """
    Convert up to `limit` rows into plain JSON-safe dicts for the UI.

    Why to_json? It handles NaN -> null, numpy numbers, and Timestamps for us.
    A raw df.to_dict() can leave np.int64 / Timestamp objects that later fail
    JSON serialization in the report or the Streamlit state.
    """
    if not labels:
        return []
    sample = df.loc[labels[:limit]]
    return json.loads(sample.to_json(orient="records", date_format="iso"))


def _severity(ratio: float, base: str = "low") -> str:
    """Turn an affected-row ratio into low/medium/high."""
    if ratio >= 0.20:
        return "high"
    if ratio >= 0.05:
        return "medium"
    return base


def _null_actions(series: pd.Series) -> list[ActionType]:
    """Suggest actions that make sense for this column type."""
    if is_numeric_dtype(series) and not is_bool_dtype(series):
        return [
            "drop_rows",
            "impute_median",
            "impute_mean",
            "impute_mode",
            "flag_only",
            "skip",
        ]
    return [
        "drop_rows",
        "impute_mode",
        "impute_constant",
        "flag_only",
        "skip",
    ]


def _is_id_column(name: str) -> bool:
    """IDs are numbers but they are not measurements, so do not outlier-test them."""
    lowered = name.lower()
    return lowered in {"id", "index"} or lowered.endswith("_id")


def parse_dates_naive(series: pd.Series) -> pd.Series:
    """
    Parse a date series into timezone-naive datetime64[ns].

    Handling timezones here prevents TypeError when comparing parsed values
    against a timezone-naive reference date such as `today_ts`.
    """
    if is_datetime64_any_dtype(series):
        if getattr(series.dt, "tz", None) is not None:
            return series.dt.tz_convert("UTC").dt.tz_localize(None)
        return series

    parsed = pd.to_datetime(series, errors="coerce", format="mixed")
    if not is_datetime64_any_dtype(parsed):
        parsed = pd.to_datetime(series, errors="coerce", format="mixed", utc=True)
    if is_datetime64_any_dtype(parsed) and getattr(parsed.dt, "tz", None) is not None:
        parsed = parsed.dt.tz_convert("UTC").dt.tz_localize(None)
    return parsed


# TASK 4: Find date columns without trusting the dtype.
# A raw CSV stores dates as text, so "order_date" arrives as object dtype.
# We check two things: most values contain - / . separators, and most values
# parse successfully. "CUST-0264" has a separator but fails parsing, so it is
# correctly rejected.
def find_date_columns(df: pd.DataFrame) -> list[str]:
    found = []

    for column in df.columns:
        series = df[column]

        if is_datetime64_any_dtype(series):
            found.append(column)
            continue

        if not (is_object_dtype(series) or is_string_dtype(series)):
            continue

        sample = series.dropna().astype(str).head(200)
        if len(sample) < 5:
            continue

        separator_ratio = sample.str.contains(r"[-/.]", regex=True).mean()
        if separator_ratio < 0.80:
            continue

        parsed = parse_dates_naive(sample)
        if parsed.notna().mean() >= 0.80:
            found.append(column)

    return found


# TASK 5: The main entry point.
def detect_issues(
    df: pd.DataFrame,
    primary_key: str | None = None,
    today: str | pd.Timestamp | None = None,
    placeholder_tokens: set[str] | None = None,
    non_negative_columns: list[str] | None = None,
    date_columns: list[str] | None = None,
    outlier_factor: float = 3.0,
) -> list[Issue]:
    """
    Detect issues in df and return them in a deterministic order.

    primary_key:
        Optional column that should be unique (e.g. "order_id").
        Without it, key duplicates cannot be checked.

    today:
        Reference date for the "future date" rule. Tests pass the dataset's
        creation date so the result does not change when the test runs later.

    non_negative_columns:
        Columns where negative values are invalid. None = auto-detect by name.

    date_columns:
        Columns to treat as dates. None = auto-detect.

    outlier_factor:
        IQR multiplier. 3.0 means "extreme outliers only". The textbook 1.5
        flags too many values in skewed data such as revenue.
    """
    # TASK 5a: Validate the inputs before doing any work.
    if len(df) == 0:
        return []

    if not df.index.is_unique:
        raise ValueError(
            "df.index has duplicate labels. Load the file through src.loaders "
            "so the index is reset with reset_index(drop=True)."
        )

    if not pd.api.types.is_integer_dtype(df.index.dtype):
        raise ValueError(
            "df.index must contain integers, because Issue.row_labels is list[int]."
        )

    if primary_key is not None and primary_key not in df.columns:
        raise ValueError(f"primary_key '{primary_key}' is not a column in the data")

    today_ts = (
        pd.Timestamp.today().normalize()
        if today is None
        else pd.Timestamp(today).normalize()
    )

    tokens = set(placeholder_tokens) if placeholder_tokens is not None else set(
        DEFAULT_PLACEHOLDER_TOKENS
    )

    numeric_columns = [
        column
        for column in df.columns
        if is_numeric_dtype(df[column]) and not is_bool_dtype(df[column])
    ]

    # TASK 5b: Prepare unique issue IDs for this profiling run.
    used_ids: set[str] = set()

    def make_id(prefix: str, detail: str = "") -> str:
        base = f"{prefix}-{_slug(detail)}" if detail else prefix
        candidate = base
        counter = 2
        while candidate in used_ids:
            candidate = f"{base}-{counter}"
            counter += 1
        used_ids.add(candidate)
        return candidate

    issues: list[Issue] = []
    total_rows = len(df)

    # TASK 6: Missing values, one issue per column.
    for column in df.columns:
        series = df[column]
        mask = series.isna()
        count = int(mask.sum())
        if count == 0:
            continue

        labels = _labels(mask)
        ratio = count / total_rows

        issues.append(
            Issue(
                issue_id=make_id("NULL", column),
                kind="missing",
                severity=_severity(ratio),
                columns=[column],
                row_labels=labels,
                sample_rows=_sample_rows(df, labels),
                suggested_actions=_null_actions(series),
                detection_params={
                    "rule": "isna",
                    "null_count": count,
                    "null_ratio": round(ratio, 4),
                },
                message=f"{count} missing values in '{column}' "
                f"({ratio:.1%} of rows)",
            )
        )

    # TASK 7: Placeholder strings, one issue per column.
    # Only text columns are scanned; a numeric column cannot contain "N/A"
    # unless it was read as text, which is itself worth knowing.
    for column in df.columns:
        series = df[column]
        if not (is_object_dtype(series) or is_string_dtype(series)):
            continue

        token_counts: dict[str, int] = {}
        combined_mask = pd.Series(False, index=df.index)

        for token in sorted(tokens):
            token_mask = series == token
            amount = int(token_mask.sum())
            if amount > 0:
                token_counts[token] = amount
                combined_mask = combined_mask | token_mask

        if not token_counts:
            continue

        labels = _labels(combined_mask)
        count = len(labels)
        ratio = count / total_rows
        detail = ", ".join(f"{token!r}: {amount}" for token, amount in token_counts.items())

        issues.append(
            Issue(
                issue_id=make_id("PLACEHOLDER", column),
                kind="placeholder",
                severity=_severity(ratio),
                columns=[column],
                row_labels=labels,
                sample_rows=_sample_rows(df, labels),
                suggested_actions=[
                    "replace_with_nan",
                    "impute_constant",
                    "drop_rows",
                    "flag_only",
                    "skip",
                ],
                detection_params={
                    "rule": "value is a known placeholder token",
                    "tokens": token_counts,
                    "total": count,
                },
                message=f"{count} placeholder values in '{column}' ({detail})",
            )
        )

    # TASK 8: Exact duplicate rows.
    # row_labels are the extra rows that keep='first' would drop.
    # keep='last' may drop a different row; the cleaner recomputes that action.
    duplicate_mask = df.duplicated(keep="first")
    duplicate_count = int(duplicate_mask.sum())
    if duplicate_count > 0:
        labels = _labels(duplicate_mask)
        ratio = duplicate_count / total_rows

        issues.append(
            Issue(
                issue_id=make_id("DUP", "exact"),
                kind="duplicate",
                severity=_severity(ratio, base="medium"),
                columns=[],
                row_labels=labels,
                sample_rows=_sample_rows(df, labels),
                suggested_actions=["keep_first", "keep_last", "flag_only", "skip"],
                detection_params={
                    "rule": "duplicated on every column",
                    "subset": list(df.columns),
                    "keep": "first",
                    "extra_rows": duplicate_count,
                    "duplicate_ratio": round(ratio, 4),
                },
                message=f"{duplicate_count} exact duplicate rows "
                f"(every column matches an earlier row)",
            )
        )

    # TASK 9: Primary-key duplicates.
    # Rows with a missing key are ignored here; they belong to the missing-value
    # issue. Otherwise every null key would be reported twice.
    if primary_key is not None:
        key_present = df[primary_key].notna()
        key_duplicate_mask = df.duplicated(subset=[primary_key], keep="first") & key_present
        key_duplicate_count = int(key_duplicate_mask.sum())

        if key_duplicate_count > 0:
            labels = _labels(key_duplicate_mask)
            ratio = key_duplicate_count / total_rows
            null_keys = int((~key_present).sum())

            issues.append(
                Issue(
                    issue_id=make_id("DUP", f"key-{primary_key}"),
                    kind="duplicate",
                    severity=_severity(ratio, base="medium"),
                    columns=[primary_key],
                    row_labels=labels,
                    sample_rows=_sample_rows(df, labels),
                    suggested_actions=["keep_first", "keep_last", "flag_only", "skip"],
                    detection_params={
                        "rule": "duplicated on primary key",
                        "primary_key": primary_key,
                        "subset": [primary_key],
                        "keep": "first",
                        "extra_rows": key_duplicate_count,
                        "null_keys_ignored": null_keys,
                    },
                    message=f"{key_duplicate_count} rows repeat a value of "
                    f"primary key '{primary_key}'",
                )
            )

    # TASK 10: Negative values in columns where negatives are invalid.
    if non_negative_columns is None:
        negative_targets = [
            column
            for column in numeric_columns
            if any(keyword in column.lower() for keyword in NEGATIVE_KEYWORDS)
        ]
    else:
        missing_columns = [c for c in non_negative_columns if c not in df.columns]
        if missing_columns:
            raise ValueError(f"non_negative_columns not found: {missing_columns}")
        non_numeric = [c for c in non_negative_columns if c not in numeric_columns]
        if non_numeric:
            raise ValueError(f"non_negative_columns must be numeric: {non_numeric}")
        negative_targets = list(non_negative_columns)

    for column in negative_targets:
        series = df[column]
        mask = (series < 0).fillna(False)
        count = int(mask.sum())
        if count == 0:
            continue

        labels = _labels(mask)
        minimum = float(series.min())

        issues.append(
            Issue(
                issue_id=make_id("NEGATIVE", column),
                kind="negative_value",
                severity="high",
                columns=[column],
                row_labels=labels,
                sample_rows=_sample_rows(df, labels),
                suggested_actions=[
                    "clip",
                    "replace_with_nan",
                    "drop_rows",
                    "flag_only",
                    "skip",
                ],
                detection_params={
                    "rule": "value < 0",
                    "threshold": 0,
                    "min_value": minimum,
                },
                message=f"{count} negative values in '{column}' "
                f"(minimum {minimum:g})",
            )
        )

    # TASK 11: Invalid and future dates.
    if date_columns is None:
        date_targets = find_date_columns(df)
    else:
        missing_columns = [c for c in date_columns if c not in df.columns]
        if missing_columns:
            raise ValueError(f"date_columns not found: {missing_columns}")
        date_targets = list(date_columns)

    for column in date_targets:
        series = df[column]
        parsed = parse_dates_naive(series)

        # Invalid dates: the cell is not empty, but it cannot be parsed.
        # Real nulls are excluded here because the missing-value rule owns them.
        invalid_mask = series.notna() & parsed.isna()
        invalid_count = int(invalid_mask.sum())

        if invalid_count > 0:
            labels = _labels(invalid_mask)
            issues.append(
                Issue(
                    issue_id=make_id("DATE-INVALID", column),
                    kind="invalid_date",
                    severity="high",
                    columns=[column],
                    row_labels=labels,
                    sample_rows=_sample_rows(df, labels),
                    suggested_actions=[
                        "replace_with_nan",
                        "drop_rows",
                        "impute_mode",
                        "flag_only",
                        "skip",
                    ],
                    detection_params={
                        "rule": "pd.to_datetime(errors='coerce') returned NaT",
                        "parse_errors": invalid_count,
                    },
                    message=f"{invalid_count} unparseable dates in '{column}'",
                )
            )

        future_mask = parsed > today_ts
        future_count = int(future_mask.sum())

        if future_count > 0:
            labels = _labels(future_mask)
            latest = parsed.max()
            issues.append(
                Issue(
                    issue_id=make_id("DATE-FUTURE", column),
                    kind="future_date",
                    severity="medium",
                    columns=[column],
                    row_labels=labels,
                    sample_rows=_sample_rows(df, labels),
                    suggested_actions=[
                        "replace_with_nan",
                        "drop_rows",
                        "flag_only",
                        "skip",
                    ],
                    detection_params={
                        "rule": f"date > today ({today_ts.strftime('%Y-%m-%d')})",
                        "today": today_ts.strftime("%Y-%m-%d"),
                        "latest_value": latest.strftime("%Y-%m-%d"),
                    },
                    message=f"{future_count} future dates in '{column}' "
                    f"(latest {latest.strftime('%Y-%m-%d')})",
                )
            )

    # TASK 12: Extreme outliers (IQR method), one issue per numeric column.
    # Negatives in price/quantity/revenue are already handled by the negative
    # rule, so they are removed before computing the fences. This avoids
    # reporting the same row twice for two different reasons.
    for column in numeric_columns:
        if _is_id_column(column):
            continue

        series = df[column]
        working_values = series.dropna()
        if column in negative_targets:
            working_values = working_values[working_values >= 0]

        if len(working_values) < 10:
            continue

        q1 = float(working_values.quantile(0.25))
        q3 = float(working_values.quantile(0.75))
        iqr = q3 - q1
        if iqr <= 0:
            continue

        lower_fence = q1 - outlier_factor * iqr
        upper_fence = q3 + outlier_factor * iqr

        mask = ((series < lower_fence) | (series > upper_fence)).fillna(False)
        if column in negative_targets:
            mask = mask & (series >= 0).fillna(False)

        count = int(mask.sum())
        if count == 0:
            continue

        labels = _labels(mask)
        ratio = count / total_rows

        issues.append(
            Issue(
                issue_id=make_id("OUTLIER", column),
                kind="outlier",
                severity=_severity(ratio),
                columns=[column],
                row_labels=labels,
                sample_rows=_sample_rows(df, labels),
                suggested_actions=[
                    "clip",
                    "replace_with_nan",
                    "drop_rows",
                    "flag_only",
                    "skip",
                ],
                detection_params={
                    "rule": f"IQR fences with factor {outlier_factor}",
                    "method": "iqr",
                    "factor": outlier_factor,
                    "q1": q1,
                    "q3": q3,
                    "lower_fence": lower_fence,
                    "upper_fence": upper_fence,
                },
                message=f"{count} extreme values in '{column}' outside "
                f"[{lower_fence:.2f}, {upper_fence:.2f}]",
            )
        )

    # TASK 13: Return in creation order: missing, placeholder, duplicates,
    # negatives, dates, outliers. This order is deterministic across runs.
    return issues


# TASK 14: Self-test against the known truth file.
# Run: python -m src.profiler
if __name__ == "__main__":
    from src.loaders import load_csv

    root = Path(__file__).resolve().parents[1]
    frame = load_csv(root / "sample_data" / "messy_sales_1000.csv")
    truth = json.loads(
        (root / "sample_data" / "messy_sales_1000.truth.json").read_text(
            encoding="utf-8"
        )
    )

    detected = detect_issues(
        frame,
        primary_key="order_id",
        today=truth["generated_on"],
    )

    print(f"{'ID':<28}{'KIND':<18}{'COUNT':>6}  MESSAGE")
    print("-" * 100)
    for issue in detected:
        print(f"{issue.issue_id:<28}{issue.kind:<18}{issue.count:>6}  {issue.message}")

    failures: list[str] = []

    # Missing values.
    detected_nulls = {
        issue.columns[0]: issue.count for issue in detected if issue.kind == "missing"
    }
    for column, expected in truth["null_counts"].items():
        actual = detected_nulls.get(column, 0)
        if actual != expected:
            failures.append(f"nulls in {column}: expected {expected}, got {actual}")

    # Placeholders.
    detected_placeholders = {
        issue.columns[0]: issue.detection_params["tokens"]
        for issue in detected
        if issue.kind == "placeholder"
    }
    for column in ["region", "category", "payment_method"]:
        expected = truth["placeholder_counts"][column]
        actual = detected_placeholders.get(column, {})
        if actual != expected:
            failures.append(f"placeholders in {column}: expected {expected}, got {actual}")

    # Exact duplicates.
    exact_issues = [
        issue for issue in detected if issue.kind == "duplicate" and issue.columns == []
    ]
    exact_count = exact_issues[0].count if exact_issues else 0
    if exact_count != truth["exact_duplicate_rows"]:
        failures.append(
            f"exact duplicates: expected {truth['exact_duplicate_rows']}, got {exact_count}"
        )

    # Primary-key duplicates.
    key_issues = [
        issue
        for issue in detected
        if issue.kind == "duplicate" and issue.columns == ["order_id"]
    ]
    key_count = key_issues[0].count if key_issues else 0
    if key_count != truth["key_duplicate_rows"]:
        failures.append(
            f"key duplicates: expected {truth['key_duplicate_rows']}, got {key_count}"
        )

    # Negative values.
    negative_rows = {
        issue.columns[0]: set(issue.row_labels)
        for issue in detected
        if issue.kind == "negative_value"
    }
    for column, truth_key in [
        ("quantity", "negative_quantity_rows"),
        ("unit_price", "negative_price_rows"),
    ]:
        actual = negative_rows.get(column, set())
        expected = set(truth[truth_key])
        if actual != expected:
            failures.append(f"negatives in {column}: expected {sorted(expected)}, got {sorted(actual)}")

    # Dates.
    future_issues = [
        issue
        for issue in detected
        if issue.kind == "future_date" and issue.columns[0] == "order_date"
    ]
    future_rows = set(future_issues[0].row_labels) if future_issues else set()
    if future_rows != set(truth["future_date_rows"]):
        failures.append(
            f"future dates: expected {sorted(truth['future_date_rows'])}, "
            f"got {sorted(future_rows)}"
        )

    invalid_issues = [
        issue
        for issue in detected
        if issue.kind == "invalid_date" and issue.columns[0] == "order_date"
    ]
    invalid_rows = set(invalid_issues[0].row_labels) if invalid_issues else set()
    if invalid_rows != set(truth["invalid_date_rows"]):
        failures.append(
            f"invalid dates: expected {sorted(truth['invalid_date_rows'])}, "
            f"got {sorted(invalid_rows)}"
        )

    # Outliers: the 9999 values must be inside the quantity outlier issue.
    outlier_issues = [
        issue
        for issue in detected
        if issue.kind == "outlier" and issue.columns[0] == "quantity"
    ]
    outlier_rows = set(outlier_issues[0].row_labels) if outlier_issues else set()
    missing_outliers = set(truth["quantity_outlier_rows"]) - outlier_rows
    if missing_outliers:
        failures.append(f"quantity outliers not detected: {sorted(missing_outliers)}")

    print("-" * 100)
    if failures:
        print("PROFILER SELF-TEST FAILED:")
        for failure in failures:
            print(" -", failure)
        raise SystemExit(1)

    print("profiler.py self-test passed")
