"""
insights.py
===========
TASK: Automatically extract grounded exploratory insights, summary visuals,
and a stakeholder-ready storytelling document from the cleaned DataFrame.

Design principles:
- Privacy-preserving: all numbers, distributions, segment rankings, trends,
  correlations, and charts are computed locally by pandas/numpy/matplotlib.
- Zero hallucination: every finding cites exact computed values, and any
  optional LLM prose enhancement receives only aggregated insight summaries,
  never raw dataset rows.
- Works offline: runs deterministically even when Ollama is unavailable.
"""

from __future__ import annotations

import re
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype

from src.profiler import find_date_columns, parse_dates_naive
from src.schemas import (
    DatasetInsights,
    InsightItem,
    QARecord,
    StoryChapter,
    StoryDocument,
)

if TYPE_CHECKING:
    from src.reporter import ReportData

CHARTS_DIR = Path(__file__).resolve().parents[1] / "outputs" / "charts"

_ADDITIVE_HINTS = (
    "revenue",
    "sales",
    "amount",
    "profit",
    "total",
    "qty",
    "quantity",
    "units",
    "volume",
    "cost",
    "spend",
    "income",
    "count",
    "orders",
)

_METRIC_PRIORITY_HINTS = (
    "revenue",
    "sales",
    "profit",
    "amount",
    "total",
    "price",
    "value",
    "income",
    "cost",
    "score",
    "rating",
    "quantity",
    "qty",
    "mpg",
    "horsepower",
)

_RATE_OR_CODE_HINTS = ("pct", "percent", "ratio", "rate", "year", "zip", "code")


def _is_internal_column(name: str) -> bool:
    lowered = str(name)
    return lowered.startswith("flag_") or lowered.startswith("_")


def _is_id_column(name: str) -> bool:
    lowered = str(name).lower()
    return (
        lowered in {"id", "index"}
        or lowered.endswith("_id")
        or lowered.startswith("id_")
    )


def _fmt_num(value: float | int | None) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return str(value)
    val = float(value)
    if np.isnan(val) or np.isinf(val):
        return "n/a"
    if val.is_integer() and abs(val) < 1e15:
        return f"{int(val):,}"
    if abs(val) >= 100:
        return f"{val:,.2f}"
    return f"{val:,.3g}"


def _pretty_name(name: str) -> str:
    text = str(name).replace("_", " ").replace(".", " ").strip()
    if not text:
        return "Value"
    return text[0].upper() + text[1:]


def _chart_path(charts_dir: Path, stem: str) -> Path:
    charts_dir.mkdir(parents=True, exist_ok=True)
    safe = re.sub(r"[^a-zA-Z0-9_-]+", "_", stem).strip("_") or "insight"
    return charts_dir / f"{safe}_{uuid.uuid4().hex[:8]}.png"


def _is_additive_metric(name: str, series: pd.Series) -> bool:
    lowered = name.lower()
    if any(hint in lowered for hint in _RATE_OR_CODE_HINTS):
        return False
    if any(hint in lowered for hint in _ADDITIVE_HINTS):
        return bool((series.dropna() >= 0).all())
    return False


def _rank_numeric_columns(df: pd.DataFrame) -> list[str]:
    candidates: list[tuple[int, float, str]] = []
    for col in df.columns:
        series = df[col]
        if not (is_numeric_dtype(series) and not is_bool_dtype(series)):
            continue
        if _is_id_column(col):
            continue
        clean = series.dropna()
        if len(clean) < 2 or float(clean.std()) == 0.0:
            continue

        lowered = col.lower()
        score = 0
        for idx, hint in enumerate(_METRIC_PRIORITY_HINTS):
            if hint in lowered:
                score += 100 - idx * 3
                break
        if any(hint in lowered for hint in _RATE_OR_CODE_HINTS):
            score -= 25
        candidates.append((score, float(clean.nunique()), col))

    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [item[2] for item in candidates]


def _rank_category_columns(
    df: pd.DataFrame,
    date_columns: set[str],
    max_categories: int = 15,
) -> list[str]:
    candidates: list[tuple[int, str]] = []
    for col in df.columns:
        if col in date_columns or _is_id_column(col):
            continue
        series = df[col]
        if is_numeric_dtype(series) and not is_bool_dtype(series):
            continue
        try:
            nunique = int(series.nunique(dropna=True))
        except TypeError:
            continue
        if 2 <= nunique <= max_categories:
            # Prefer mid-cardinality columns (3-8 buckets) over pure binary flags.
            balance = abs(nunique - 5)
            candidates.append((balance, col))

    candidates.sort(key=lambda item: item[0])
    return [item[1] for item in candidates]


def _save_distribution_chart(
    series: pd.Series,
    metric_name: str,
    charts_dir: Path,
) -> str:
    clean = series.dropna().astype(float)
    out_path = _chart_path(charts_dir, f"insight_dist_{metric_name}")
    fig, ax = plt.subplots(figsize=(7.0, 3.8))
    try:
        bins = min(30, max(8, int(np.sqrt(len(clean)))))
        ax.hist(
            clean.to_numpy(),
            bins=bins,
            color="#2E86AB",
            edgecolor="white",
            alpha=0.88,
        )
        mean_val = float(clean.mean())
        median_val = float(clean.median())
        ax.axvline(
            mean_val,
            color="#C73E1D",
            linestyle="--",
            linewidth=1.8,
            label=f"Mean: {_fmt_num(mean_val)}",
        )
        ax.axvline(
            median_val,
            color="#2A9D8F",
            linestyle="-",
            linewidth=1.8,
            label=f"Median: {_fmt_num(median_val)}",
        )
        ax.set_title(
            f"Distribution of {_pretty_name(metric_name)}",
            fontsize=11,
            fontweight="bold",
            pad=10,
        )
        ax.set_xlabel(_pretty_name(metric_name))
        ax.set_ylabel("Row count")
        ax.legend(frameon=False)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        fig.tight_layout()
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
    finally:
        plt.close(fig)
    return out_path.as_posix()


def _save_segment_chart(
    grouped: pd.DataFrame,
    cat_col: str,
    val_col: str,
    agg_label: str,
    charts_dir: Path,
) -> str:
    out_path = _chart_path(charts_dir, f"insight_{cat_col}_{val_col}")
    ordered = grouped.sort_values(val_col, ascending=True)
    labels = ordered[cat_col].astype(str).tolist()
    values = ordered[val_col].astype(float).tolist()

    fig, ax = plt.subplots(figsize=(7.2, max(3.4, 0.42 * len(labels) + 1.4)))
    try:
        colors = ["#2E86AB"] * len(labels)
        if colors:
            colors[-1] = "#F18F01"
        bars = ax.barh(labels, values, color=colors, height=0.62)
        max_val = max(abs(v) for v in values) if values else 1.0
        for bar, val in zip(bars, values):
            ax.text(
                val + max_val * 0.015,
                bar.get_y() + bar.get_height() / 2.0,
                _fmt_num(val),
                va="center",
                ha="left",
                fontsize=8.5,
            )
        ax.set_xlim(right=max_val * 1.18 if max_val > 0 else 1.0)
        ax.set_title(
            f"{_pretty_name(agg_label)} by {_pretty_name(cat_col)}",
            fontsize=11,
            fontweight="bold",
            pad=10,
        )
        ax.set_xlabel(_pretty_name(agg_label))
        ax.grid(axis="x", linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        fig.tight_layout()
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
    finally:
        plt.close(fig)
    return out_path.as_posix()


def _save_trend_chart(
    trend_df: pd.DataFrame,
    period_col: str,
    val_col: str,
    agg_label: str,
    charts_dir: Path,
) -> str:
    out_path = _chart_path(charts_dir, f"insight_trend_{val_col}")
    fig, ax = plt.subplots(figsize=(7.4, 3.8))
    try:
        x_labels = trend_df[period_col].astype(str).tolist()
        y_vals = trend_df[val_col].astype(float).tolist()
        positions = np.arange(len(x_labels))
        ax.plot(
            positions,
            y_vals,
            marker="o",
            linewidth=2.2,
            color="#2E86AB",
        )
        ax.fill_between(positions, y_vals, alpha=0.12, color="#2E86AB")
        if len(x_labels) > 12:
            step = max(1, len(x_labels) // 10)
            ax.set_xticks(positions[::step])
            ax.set_xticklabels(x_labels[::step], rotation=30, ha="right")
        else:
            ax.set_xticks(positions)
            ax.set_xticklabels(x_labels, rotation=30, ha="right")
        ax.set_title(
            f"{_pretty_name(agg_label)} Over Time",
            fontsize=11,
            fontweight="bold",
            pad=10,
        )
        ax.set_ylabel(_pretty_name(agg_label))
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        fig.tight_layout()
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
    finally:
        plt.close(fig)
    return out_path.as_posix()


def _save_correlation_chart(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    corr: float,
    charts_dir: Path,
) -> str:
    out_path = _chart_path(charts_dir, f"insight_corr_{x_col}_{y_col}")
    pair = df[[x_col, y_col]].dropna().astype(float)
    if len(pair) > 2000:
        pair = pair.sample(2000, random_state=42)

    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    try:
        x_vals = pair[x_col].to_numpy()
        y_vals = pair[y_col].to_numpy()
        ax.scatter(x_vals, y_vals, alpha=0.55, color="#2E86AB", edgecolors="none")
        if len(pair) >= 2 and float(np.std(x_vals)) > 0:
            slope, intercept = np.polyfit(x_vals, y_vals, 1)
            xs = np.linspace(float(x_vals.min()), float(x_vals.max()), 50)
            ax.plot(xs, slope * xs + intercept, color="#C73E1D", linewidth=1.8)
        ax.set_title(
            f"{_pretty_name(x_col)} vs {_pretty_name(y_col)} (r = {corr:.2f})",
            fontsize=11,
            fontweight="bold",
            pad=10,
        )
        ax.set_xlabel(_pretty_name(x_col))
        ax.set_ylabel(_pretty_name(y_col))
        ax.grid(True, linestyle="--", alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        fig.tight_layout()
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
    finally:
        plt.close(fig)
    return out_path.as_posix()


def _find_best_date_column(df: pd.DataFrame) -> str | None:
    found = find_date_columns(df)
    if found:
        return found[0]
    # Fallback for tiny (<5 rows) datasets with ISO dates.
    for col in df.columns:
        if _is_id_column(col):
            continue
        series = df[col].dropna()
        if series.empty:
            continue
        if series.astype(str).str.match(r"^\d{4}[-/]\d{2}[-/]\d{2}").mean() >= 0.8:
            parsed = parse_dates_naive(series)
            if parsed.notna().mean() >= 0.8:
                return col
    return None


def _build_quality_insight(
    df: pd.DataFrame,
    rows_before: int | None,
    before_issues: list | None,
    cleaning_log: list | None,
    after_issues: list | None,
) -> InsightItem:
    rows_after = len(df)
    orig_rows = rows_before if rows_before is not None else rows_after
    removed = max(orig_rows - rows_after, 0)
    retention = (rows_after / orig_rows * 100.0) if orig_rows > 0 else 100.0

    flag_cols = [c for c in df.columns if str(c).startswith("flag_")]
    flagged_rows = 0
    if flag_cols:
        flagged_mask = df[flag_cols].fillna(False).astype(bool).any(axis=1)
        flagged_rows = int(flagged_mask.sum())

    n_before = len(before_issues) if before_issues is not None else 0
    n_steps = len(cleaning_log) if cleaning_log is not None else 0
    n_after = len(after_issues) if after_issues is not None else None

    parts = [
        f"Dataset contains {rows_after:,} analysis-ready rows across "
        f"{len([c for c in df.columns if not _is_internal_column(c)])} columns"
    ]
    if orig_rows != rows_after:
        parts.append(
            f"({retention:.1f}% retained from {orig_rows:,} raw rows; "
            f"{removed:,} removed)"
        )
    if n_before > 0:
        parts.append(
            f"Resolved {n_before} detected issue group(s) across {n_steps} cleaning step(s)"
        )
    if n_after is not None:
        if n_after == 0:
            parts.append("with zero remaining post-cleaning issues")
        else:
            parts.append(f"with {n_after} remaining issue group(s) noted for transparency")
    if flagged_rows > 0:
        parts.append(
            f"and {flagged_rows:,} row(s) audit-flagged via {len(flag_cols)} flag column(s)"
        )

    finding = "; ".join(parts) + "."
    return InsightItem(
        insight_id="INS-QUALITY",
        category="data_quality",
        title="Data readiness and cleaning impact",
        finding=finding,
        metrics={
            "rows_before": orig_rows,
            "rows_after": rows_after,
            "rows_removed": removed,
            "retention_pct": round(retention, 2),
            "issues_before": n_before,
            "cleaning_steps": n_steps,
            "issues_after": n_after,
            "flagged_rows": flagged_rows,
        },
    )


def _json_safe_records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    records = frame.to_dict(orient="records")
    safe_rows: list[dict[str, Any]] = []
    for row in records:
        clean_row: dict[str, Any] = {}
        for k, v in row.items():
            if pd.isna(v):
                clean_row[str(k)] = None
            elif hasattr(v, "item"):
                clean_row[str(k)] = v.item()
            else:
                clean_row[str(k)] = v
        safe_rows.append(clean_row)
    return safe_rows


def extract_insights(
    df: pd.DataFrame,
    dataset_name: str = "dataset",
    rows_before: int | None = None,
    before_issues: list | None = None,
    cleaning_log: list | None = None,
    after_issues: list | None = None,
    charts_dir: str | Path | None = None,
) -> DatasetInsights:
    """
    Compute deterministic exploratory insights and PNG charts from `df`.

    `df` may contain internal `flag_*` audit columns; they are counted in the
    data quality insight and excluded from analytical metrics/charts.
    """
    if not isinstance(df, pd.DataFrame) or df.empty:
        raise ValueError("Cannot extract insights from an empty DataFrame")

    target_charts_dir = Path(charts_dir) if charts_dir is not None else CHARTS_DIR
    visible_cols = [c for c in df.columns if not _is_internal_column(c)]
    visible_df = df[visible_cols].copy()

    items: list[InsightItem] = []
    summary_bullets: list[str] = []
    recommendations: list[str] = []

    # 1. Data quality & readiness
    quality_item = _build_quality_insight(
        df, rows_before, before_issues, cleaning_log, after_issues
    )
    items.append(quality_item)
    summary_bullets.append(quality_item.finding)

    # Identify column roles
    date_col = _find_best_date_column(visible_df)
    date_cols = {date_col} if date_col else set()
    numeric_cols = _rank_numeric_columns(visible_df)
    category_cols = _rank_category_columns(visible_df, date_cols)

    primary_metric = numeric_cols[0] if numeric_cols else None

    # 2. Primary numeric metric baseline & distribution
    if primary_metric is not None:
        series = visible_df[primary_metric].dropna().astype(float)
        additive = _is_additive_metric(primary_metric, series)
        total_val = float(series.sum())
        mean_val = float(series.mean())
        median_val = float(series.median())
        min_val = float(series.min())
        max_val = float(series.max())
        std_val = float(series.std()) if len(series) > 1 else 0.0

        skew_note = ""
        if median_val > 0 and mean_val > median_val * 1.25:
            skew_note = (
                f" Mean ({_fmt_num(mean_val)}) exceeds median ({_fmt_num(median_val)}), "
                "indicating right-skewed high-value records."
            )
        elif median_val > 0 and mean_val < median_val * 0.80:
            skew_note = (
                f" Mean ({_fmt_num(mean_val)}) sits below median ({_fmt_num(median_val)}), "
                "indicating low-end tail values."
            )

        if additive:
            finding = (
                f"Total {_pretty_name(primary_metric)} is {_fmt_num(total_val)} across "
                f"{len(series):,} valid rows (mean {_fmt_num(mean_val)}, median "
                f"{_fmt_num(median_val)}, range {_fmt_num(min_val)} to {_fmt_num(max_val)})."
                + skew_note
            )
        else:
            finding = (
                f"{_pretty_name(primary_metric)} averages {_fmt_num(mean_val)} "
                f"(median {_fmt_num(median_val)}, range {_fmt_num(min_val)} to "
                f"{_fmt_num(max_val)} across {len(series):,} rows)." + skew_note
            )

        chart_paths: list[str] = []
        if len(series) >= 5:
            chart_paths.append(
                _save_distribution_chart(series, primary_metric, target_charts_dir)
            )

        metric_table_rows = [
            {
                "metric": col,
                "count": int(visible_df[col].dropna().shape[0]),
                "total": round(float(visible_df[col].dropna().sum()), 2)
                if _is_additive_metric(col, visible_df[col])
                else None,
                "mean": round(float(visible_df[col].dropna().mean()), 2),
                "median": round(float(visible_df[col].dropna().median()), 2),
                "min": round(float(visible_df[col].dropna().min()), 2),
                "max": round(float(visible_df[col].dropna().max()), 2),
            }
            for col in numeric_cols[:5]
        ]

        items.append(
            InsightItem(
                insight_id="INS-METRIC-BASE",
                category="metric_summary",
                title=f"Core metric profile: {_pretty_name(primary_metric)}",
                finding=finding,
                metrics={
                    "primary_metric": primary_metric,
                    "additive": additive,
                    "total": round(total_val, 4) if additive else None,
                    "mean": round(mean_val, 4),
                    "median": round(median_val, 4),
                    "std": round(std_val, 4),
                    "min": round(min_val, 4),
                    "max": round(max_val, 4),
                },
                table_name="numeric_summary",
                table_rows=metric_table_rows,
                figure_paths=chart_paths,
            )
        )
        summary_bullets.append(finding)

    # 3. Segment / category drivers (up to 2 informative categories)
    top_segment_headline = ""
    for cat_idx, cat_col in enumerate(category_cols[:2]):
        sub = visible_df[[cat_col] + ([primary_metric] if primary_metric else [])].dropna(
            subset=[cat_col]
        )
        if sub.empty:
            continue

        if primary_metric is not None:
            additive = _is_additive_metric(primary_metric, visible_df[primary_metric])
            agg_fn = "sum" if additive else "mean"
            val_col = f"{agg_fn}_{primary_metric}" if not additive else primary_metric
            agg_label = (
                f"total_{primary_metric}" if additive else f"avg_{primary_metric}"
            )
            grouped = (
                sub.groupby(cat_col, as_index=False)
                .agg(
                    row_count=(primary_metric, "count"),
                    **{val_col: (primary_metric, agg_fn)},
                )
                .sort_values(val_col, ascending=False)
            )
            if additive:
                denom = float(grouped[val_col].sum())
                grouped["share_pct"] = (
                    (grouped[val_col] / denom * 100.0).round(2) if denom > 0 else 0.0
                )
        else:
            val_col = "row_count"
            agg_label = "row_count"
            grouped = (
                sub.groupby(cat_col, as_index=False)
                .size()
                .rename(columns={"size": "row_count"})
                .sort_values("row_count", ascending=False)
            )
            denom = float(grouped["row_count"].sum())
            grouped["share_pct"] = (
                (grouped["row_count"] / denom * 100.0).round(2) if denom > 0 else 0.0
            )

        if len(grouped) < 2:
            continue

        top_row = grouped.iloc[0]
        bottom_row = grouped.iloc[-1]
        top_name = str(top_row[cat_col])
        bottom_name = str(bottom_row[cat_col])
        top_val = float(top_row[val_col])
        bottom_val = float(bottom_row[val_col])
        share_text = (
            f" ({float(top_row['share_pct']):.1f}% share)"
            if "share_pct" in grouped.columns
            else ""
        )
        ratio_text = ""
        if bottom_val > 0:
            ratio_text = f", {top_val / bottom_val:.1f}x higher than '{bottom_name}' ({_fmt_num(bottom_val)})"
        else:
            ratio_text = f" vs '{bottom_name}' ({_fmt_num(bottom_val)})"

        finding = (
            f"Across {len(grouped)} '{cat_col}' segments, '{top_name}' leads "
            f"{_pretty_name(agg_label)} at {_fmt_num(top_val)}{share_text}{ratio_text}."
        )
        if cat_idx == 0:
            headline_share = (
                f", {float(top_row['share_pct']):.1f}% share"
                if "share_pct" in grouped.columns
                else ""
            )
            top_segment_headline = (
                f"'{top_name}' leads {cat_col} ({_fmt_num(top_val)}{headline_share})"
            )

        chart_png = _save_segment_chart(
            grouped.head(12),
            cat_col,
            val_col,
            agg_label,
            target_charts_dir,
        )
        items.append(
            InsightItem(
                insight_id=f"INS-SEG-{cat_idx + 1}",
                category="segment_driver",
                title=f"Segment breakdown by {_pretty_name(cat_col)}",
                finding=finding,
                metrics={
                    "category": cat_col,
                    "metric": val_col,
                    "top_segment": top_name,
                    "top_value": round(top_val, 4),
                    "bottom_segment": bottom_name,
                    "bottom_value": round(bottom_val, 4),
                    "segment_count": int(len(grouped)),
                },
                table_name=f"{agg_label}_by_{cat_col}",
                table_rows=_json_safe_records(grouped),
                figure_paths=[chart_png],
            )
        )
        summary_bullets.append(finding)

        if "share_pct" in grouped.columns and float(top_row["share_pct"]) >= 40.0:
            recommendations.append(
                f"Monitor concentration in '{cat_col}': '{top_name}' alone contributes "
                f"{float(top_row['share_pct']):.1f}% of {_pretty_name(val_col)}; evaluate "
                f"growth opportunities in '{bottom_name}'."
            )
        elif bottom_val > 0 and top_val / bottom_val >= 1.5:
            recommendations.append(
                f"Benchmark '{top_name}' practices across underperforming '{cat_col}' "
                f"segments such as '{bottom_name}' ({top_val / bottom_val:.1f}x gap)."
            )

    # 4. Time-series trend (when date column exists)
    if date_col is not None:
        parsed_dates = parse_dates_naive(visible_df[date_col])
        valid_mask = parsed_dates.notna()
        if int(valid_mask.sum()) >= 3:
            dt_series = parsed_dates[valid_mask]
            span_days = int((dt_series.max() - dt_series.min()).days)
            use_monthly = span_days > 45
            period_label = "month" if use_monthly else "date"
            period_values = (
                dt_series.dt.strftime("%Y-%m")
                if use_monthly
                else dt_series.dt.strftime("%Y-%m-%d")
            )

            tmp = visible_df.loc[valid_mask].copy()
            tmp[period_label] = period_values.values

            if primary_metric is not None:
                additive = _is_additive_metric(primary_metric, visible_df[primary_metric])
                agg_fn = "sum" if additive else "mean"
                val_col = primary_metric if additive else f"avg_{primary_metric}"
                agg_label = (
                    f"total_{primary_metric}" if additive else f"avg_{primary_metric}"
                )
                trend = (
                    tmp.groupby(period_label, as_index=False)
                    .agg(
                        row_count=(period_label, "count"),
                        **{val_col: (primary_metric, agg_fn)},
                    )
                    .sort_values(period_label)
                )
            else:
                val_col = "row_count"
                agg_label = "row_count"
                trend = (
                    tmp.groupby(period_label, as_index=False)
                    .size()
                    .rename(columns={"size": "row_count"})
                    .sort_values(period_label)
                )

            if len(trend) >= 2:
                peak = trend.loc[trend[val_col].idxmax()]
                trough = trend.loc[trend[val_col].idxmin()]

                mid = len(trend) // 2
                first_half = float(trend.iloc[:mid][val_col].mean())
                second_half = float(trend.iloc[mid:][val_col].mean())
                direction_text = ""
                if first_half > 0:
                    pct_change = (second_half - first_half) / first_half * 100.0
                    verb = "grew" if pct_change >= 3 else ("declined" if pct_change <= -3 else "stayed relatively flat")
                    direction_text = (
                        f" Second-half average {verb} ({pct_change:+.1f}% vs first half)."
                    )

                finding = (
                    f"Covering {dt_series.min():%Y-%m-%d} to {dt_series.max():%Y-%m-%d} "
                    f"({len(trend)} {period_label}s), {_pretty_name(agg_label)} peaked in "
                    f"{peak[period_label]} ({_fmt_num(peak[val_col])}) and hit its lowest "
                    f"point in {trough[period_label]} ({_fmt_num(trough[val_col])})."
                    + direction_text
                )
                chart_png = _save_trend_chart(
                    trend, period_label, val_col, agg_label, target_charts_dir
                )
                items.append(
                    InsightItem(
                        insight_id="INS-TREND",
                        category="time_trend",
                        title=f"Temporal trend by {period_label}",
                        finding=finding,
                        metrics={
                            "date_column": date_col,
                            "granularity": period_label,
                            "start_date": f"{dt_series.min():%Y-%m-%d}",
                            "end_date": f"{dt_series.max():%Y-%m-%d}",
                            "peak_period": str(peak[period_label]),
                            "peak_value": round(float(peak[val_col]), 4),
                            "low_period": str(trough[period_label]),
                            "low_value": round(float(trough[val_col]), 4),
                        },
                        table_name=f"{agg_label}_by_{period_label}",
                        table_rows=_json_safe_records(trend),
                        figure_paths=[chart_png],
                    )
                )
                summary_bullets.append(finding)
                recommendations.append(
                    f"Investigate what drove peak performance in {peak[period_label]} "
                    f"({_fmt_num(peak[val_col])}) versus {trough[period_label]} "
                    f"({_fmt_num(trough[val_col])}) to replicate successful conditions."
                )

    # 5. Numeric correlations (if 2+ numeric columns & >= 8 rows)
    if len(numeric_cols) >= 2 and len(visible_df) >= 8:
        corr_frame = visible_df[numeric_cols[:6]].corr(numeric_only=True)
        best_pair: tuple[str, str, float] | None = None
        for idx_a in range(len(corr_frame.columns)):
            for idx_b in range(idx_a + 1, len(corr_frame.columns)):
                col_a = corr_frame.columns[idx_a]
                col_b = corr_frame.columns[idx_b]
                r_val = corr_frame.iloc[idx_a, idx_b]
                if pd.isna(r_val):
                    continue
                r_float = float(r_val)
                if best_pair is None or abs(r_float) > abs(best_pair[2]):
                    best_pair = (col_a, col_b, r_float)

        if best_pair is not None and abs(best_pair[2]) >= 0.30:
            col_a, col_b, r_float = best_pair
            strength = "strong" if abs(r_float) >= 0.70 else "moderate"
            sign = "positive" if r_float > 0 else "negative"
            finding = (
                f"'{col_a}' and '{col_b}' show a {strength} {sign} linear "
                f"relationship (Pearson r = {r_float:.2f})."
            )
            chart_png = _save_correlation_chart(
                visible_df, col_a, col_b, r_float, target_charts_dir
            )
            items.append(
                InsightItem(
                    insight_id="INS-CORR",
                    category="correlation",
                    title=f"Relationship: {_pretty_name(col_a)} vs {_pretty_name(col_b)}",
                    finding=finding,
                    metrics={
                        "x_column": col_a,
                        "y_column": col_b,
                        "pearson_r": round(r_float, 4),
                    },
                    figure_paths=[chart_png],
                )
            )
            summary_bullets.append(finding)

    # 6. Concentration / flagged anomalies
    if primary_metric is not None:
        pos_series = visible_df[primary_metric].dropna().astype(float)
        if (
            _is_additive_metric(primary_metric, pos_series)
            and len(pos_series) >= 10
            and float(pos_series.sum()) > 0
        ):
            top_n = max(1, int(np.ceil(len(pos_series) * 0.10)))
            top_share = (
                float(pos_series.nlargest(top_n).sum()) / float(pos_series.sum()) * 100.0
            )
            flag_cols = [c for c in df.columns if str(c).startswith("flag_")]
            flagged_n = (
                int(df[flag_cols].fillna(False).astype(bool).any(axis=1).sum())
                if flag_cols
                else 0
            )
            if top_share >= 30.0 or flagged_n > 0:
                finding = (
                    f"The top 10% of records ({top_n:,} rows) account for "
                    f"{top_share:.1f}% of total {_pretty_name(primary_metric)}."
                )
                if flagged_n > 0:
                    finding += (
                        f" Additionally, {flagged_n:,} extreme record(s) carry cleaning "
                        "audit flags and should be verified separately from baseline averages."
                    )
                items.append(
                    InsightItem(
                        insight_id="INS-CONC",
                        category="anomaly",
                        title="Concentration and extreme values",
                        finding=finding,
                        metrics={
                            "top_10_pct_rows": top_n,
                            "top_10_pct_share": round(top_share, 2),
                            "flagged_rows": flagged_n,
                        },
                    )
                )
                if flagged_n > 0:
                    recommendations.append(
                        f"Audit the {flagged_n:,} flagged outlier record(s) to confirm "
                        "whether they represent legitimate bulk orders or upstream entry errors."
                    )

    if after_issues:
        recommendations.append(
            f"Review the {len(after_issues)} post-cleaning issue group(s) flagged in the "
            "audit report before using affected columns for automated forecasting."
        )
    if not recommendations:
        recommendations.append(
            "Use the Q&A assistant to drill down into specific segment combinations or "
            "time windows highlighted in the baseline insights."
        )

    clean_name = str(dataset_name or "dataset")
    if top_segment_headline:
        headline = f"{clean_name}: {len(visible_df):,} clean rows — {top_segment_headline}"
    elif primary_metric:
        headline = (
            f"{clean_name}: {len(visible_df):,} clean rows analyzed across "
            f"{_pretty_name(primary_metric)} and {len(visible_cols)} columns"
        )
    else:
        headline = (
            f"{clean_name}: {len(visible_df):,} clean rows analyzed across "
            f"{len(visible_cols)} columns"
        )

    return DatasetInsights(
        headline=headline,
        summary_bullets=summary_bullets[:5],
        items=items,
        recommendations=recommendations[:5],
    )


def build_story_document(
    report_data: ReportData,
    insights: DatasetInsights,
    llm_story: dict[str, Any] | None = None,
) -> StoryDocument:
    """
    Assemble a narrative Storytelling Document from `report_data` and `insights`.

    If `llm_story` (grounded prose from `llm_engine.generate_story_narrative`)
    is provided, its title, hook, chapter narratives, and closing note are used
    while preserving all computed highlights, tables, and chart PNG paths.
    """
    dataset = report_data.dataset_name or "dataset"
    llm_chapters = (llm_story or {}).get("chapters") or {}
    used_llm = bool(llm_story)

    by_category: dict[str, list[InsightItem]] = {}
    for item in insights.items:
        by_category.setdefault(item.category, []).append(item)

    chapters: list[StoryChapter] = []

    # Chapter 1: Data Trust & Foundation
    quality_items = by_category.get("data_quality", [])
    quality_default = (
        quality_items[0].finding
        if quality_items
        else (
            f"This analysis examines {report_data.rows_after:,} records across "
            f"{report_data.column_count:,} columns from {dataset}."
        )
    )
    quality_highlights = [item.finding for item in quality_items]
    if report_data.cleaning_log:
        quality_highlights.append(
            f"{len(report_data.cleaning_log)} explicit cleaning decision(s) were logged and audited."
        )
    chapters.append(
        StoryChapter(
            heading="Chapter 1: Setting the Scene — Data Quality & Trust",
            narrative=str(llm_chapters.get("data_foundation") or quality_default),
            highlights=quality_highlights,
        )
    )

    # Chapter 2: The Big Picture (Metrics & Distribution)
    metric_items = by_category.get("metric_summary", [])
    if metric_items:
        m_item = metric_items[0]
        chapters.append(
            StoryChapter(
                heading="Chapter 2: The Big Picture — Baseline Performance",
                narrative=str(llm_chapters.get("big_picture") or m_item.finding),
                highlights=[m_item.finding],
                table_name=m_item.table_name,
                table_rows=m_item.table_rows,
                figure_paths=list(m_item.figure_paths),
            )
        )

    # Chapter 3: Key Drivers (Segments)
    seg_items = by_category.get("segment_driver", [])
    if seg_items:
        seg_narrative = str(
            llm_chapters.get("key_drivers")
            or " ".join(item.finding for item in seg_items)
        )
        seg_figs: list[str] = []
        for item in seg_items:
            seg_figs.extend(item.figure_paths)
        chapters.append(
            StoryChapter(
                heading="Chapter 3: What Moves the Needle — Segment Drivers",
                narrative=seg_narrative,
                highlights=[item.finding for item in seg_items],
                table_name=seg_items[0].table_name,
                table_rows=seg_items[0].table_rows,
                figure_paths=seg_figs,
            )
        )

    # Chapter 4: Trends, Relationships & Anomalies
    dynamics_items = (
        by_category.get("time_trend", [])
        + by_category.get("correlation", [])
        + by_category.get("anomaly", [])
    )
    if dynamics_items:
        dyn_narrative = str(
            llm_chapters.get("trends_and_patterns")
            or " ".join(item.finding for item in dynamics_items)
        )
        dyn_figs: list[str] = []
        trend_table_name = ""
        trend_table_rows: list[dict[str, Any]] = []
        for item in dynamics_items:
            dyn_figs.extend(item.figure_paths)
            if item.table_rows and not trend_table_rows:
                trend_table_name = item.table_name
                trend_table_rows = item.table_rows
        chapters.append(
            StoryChapter(
                heading="Chapter 4: Dynamics, Correlations & Watchouts",
                narrative=dyn_narrative,
                highlights=[item.finding for item in dynamics_items],
                table_name=trend_table_name,
                table_rows=trend_table_rows,
                figure_paths=dyn_figs,
            )
        )

    # Chapter 5: Deep-Dive Questions Explored
    answered_qas: list[QARecord] = [
        qa for qa in report_data.qa_records if qa.result is None or qa.result.ok
    ]
    if answered_qas:
        qa_highlights = [f"{qa.question} -> {qa.answer}" for qa in answered_qas]
        qa_figs: list[str] = []
        qa_table_name = ""
        qa_table_rows: list[dict[str, Any]] = []
        for qa in answered_qas:
            if qa.result:
                qa_figs.extend(qa.result.figure_paths)
                if qa.result.tables and not qa_table_rows:
                    first_name = next(iter(qa.result.tables))
                    qa_table_name = first_name
                    qa_table_rows = qa.result.tables[first_name]
        qa_default = " ".join(
            f"When asked '{qa.question}', the data showed: {qa.answer}"
            for qa in answered_qas
        )
        chapters.append(
            StoryChapter(
                heading="Chapter 5: Deep-Dive Questions & Answers",
                narrative=str(llm_chapters.get("deep_dive_qa") or qa_default),
                highlights=qa_highlights,
                table_name=qa_table_name,
                table_rows=qa_table_rows,
                figure_paths=qa_figs,
            )
        )

    default_hook = (
        f"{insights.headline}. Across {report_data.rows_after:,} verified records, "
        + (" ".join(insights.summary_bullets[:2]))
    ).strip()

    title = str((llm_story or {}).get("title") or f"Data Story: {dataset}")
    subtitle = str(
        (llm_story or {}).get("subtitle")
        or (
            f"Insights and narrative summary from {report_data.rows_after:,} "
            f"cleaned records ({report_data.column_count} columns)"
        )
    )
    executive_hook = str((llm_story or {}).get("executive_hook") or default_hook)

    llm_recs = (llm_story or {}).get("recommendations")
    recommendations = (
        [str(r) for r in llm_recs if str(r).strip()]
        if isinstance(llm_recs, list) and llm_recs
        else list(insights.recommendations)
    )
    closing_note = str(
        (llm_story or {}).get("closing_note")
        or (
            "All metrics, tables, and charts in this story were computed directly "
            "from the cleaned dataset and audited against the session cleaning log."
        )
    )

    return StoryDocument(
        title=title,
        subtitle=subtitle,
        executive_hook=executive_hook,
        chapters=chapters,
        recommendations=recommendations,
        closing_note=closing_note,
        generated_by="llm_grounded" if used_llm else "deterministic",
    )


if __name__ == "__main__":
    import sys
    import tempfile

    from src.cleaner import apply_decisions
    from src.loaders import load_csv
    from src.profiler import detect_issues
    from src.reporter import ReportData
    from src.schemas import CleaningDecision

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    root = Path(__file__).resolve().parents[1]
    raw = load_csv(root / "sample_data" / "messy_sales_1000.csv")
    issues = detect_issues(raw, primary_key="order_id", today="2026-12-09")
    decisions = []
    for issue in issues:
        col = issue.columns[0] if issue.columns else None
        is_num = col is not None and pd.api.types.is_numeric_dtype(raw[col])
        if issue.kind == "missing":
            act = "impute_median" if is_num else "impute_mode"
        elif issue.kind in {"placeholder", "invalid_date", "future_date"}:
            act = "impute_mode"
        elif issue.kind == "duplicate":
            act = "keep_first"
        elif issue.kind == "negative_value":
            act = "clip"
        elif issue.kind == "outlier":
            act = "flag_only"
        else:
            act = "skip"
        decisions.append(CleaningDecision(issue_id=issue.issue_id, action=act))

    cleaned, log = apply_decisions(raw, issues, decisions)
    visible = cleaned.drop(
        columns=[c for c in cleaned.columns if str(c).startswith("flag_")],
        errors="ignore",
    )
    after = detect_issues(visible, primary_key="order_id", today="2026-12-09")

    with tempfile.TemporaryDirectory() as tmp:
        insights = extract_insights(
            cleaned,
            dataset_name="messy_sales_1000.csv",
            rows_before=len(raw),
            before_issues=issues,
            cleaning_log=log,
            after_issues=after,
            charts_dir=Path(tmp) / "charts",
        )
        print("HEADLINE:", insights.headline)
        for item in insights.items:
            print(f" - [{item.category}] {item.title}: {item.finding}")
            for fp in item.figure_paths:
                assert Path(fp).exists(), f"Missing insight chart: {fp}"

        assert len(insights.items) >= 4
        assert any(i.category == "segment_driver" for i in insights.items)
        assert any(i.category == "time_trend" for i in insights.items)
        assert any(i.category == "correlation" for i in insights.items)

        rdata = ReportData(
            dataset_name="messy_sales_1000.csv",
            rows_before=len(raw),
            rows_after=len(cleaned),
            column_count=len(visible.columns),
            before_issues=issues,
            cleaning_log=log,
            after_issues=after,
            insights=insights,
        )
        story = build_story_document(rdata, insights)
        print("STORY CHAPTERS:", [c.heading for c in story.chapters])
        assert len(story.chapters) >= 3
        assert story.generated_by == "deterministic"

    print("\ninsights.py self-test passed")
