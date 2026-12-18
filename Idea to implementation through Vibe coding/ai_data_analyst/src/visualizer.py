"""
visualizer.py
=============
TASK: Turn the JSON tables inside an AnalysisResult into something a human can
read: a pandas DataFrame for display and an automatic Plotly chart when the
shape of the table makes one obvious.

Why a separate module?
- executor.py must stay free of Streamlit and reporting code.
- The LLM's own Matplotlib chart is saved as a PNG by executor.py.
- This module is the *second* layer: even when the LLM returns only numbers,
  the app can still show a sensible chart of the result table.

Design rule: this module never imports Streamlit. It returns DataFrames and
Plotly figures, and app.py decides how to draw them. That keeps it testable
from the command line and reusable in the PDF report later.

One honest limitation, stated up front:
- Plotly figures are interactive and ideal for Streamlit.
- ReportLab cannot embed a Plotly figure directly. To put a *auto-generated*
  Plotly chart into the PDF we would need `kaleido` to export a PNG, which is
  not in requirements.txt. The reporter will therefore use the LLM's saved
  Matplotlib PNGs for the PDF and this module's Plotly figures on screen.
"""

# TASK 1: Imports.
# `dataclass` keeps a small, immutable chart decision object.
# `re` is used for the date-looking text check.
import re
import sys
import uuid
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from pandas.api.types import is_bool_dtype, is_numeric_dtype

from src.schemas import AnalysisResult

# TASK 2: Constants that control automatic chart selection.
# A text column with more than this many distinct values is treated as an ID,
# not as a category axis. Twenty-eight bars on one chart is already busy.
DEFAULT_MAX_CATEGORIES = 30

# Do not draw more than this many points. A 1,000-row dataset is fine; a huge
# accidental table should not freeze the browser.
DEFAULT_MAX_ROWS = 5000

# ISO-date-looking strings (YYYY-MM or YYYY-MM-DD, optionally with time).
# A regex keeps numeric strings such as "12345" from being mistaken for dates.
_DATE_PATTERN = re.compile(
    r"^\d{4}[-/]\d{2}(?:[-/]\d{2})?(?:[T ]\d{2}:\d{2}.*)?$"
)


# TASK 3: The chart decision.
# `frozen=True` means a ChartSpec cannot be changed after it is created, so the
# reason shown in the UI always matches the chart that was built.
@dataclass(frozen=True)
class ChartSpec:
    kind: str                 # "bar", "line", or "scatter"
    x: str | None             # column for the x-axis; None means row number
    y: list[str]              # one or more numeric columns for the y-axis
    title: str                # human-friendly chart title
    reason: str               # why this chart type was chosen
    group_by: str | None = None  # optional secondary category for grouped bars


# TASK 4: Build a DataFrame from the executor's JSON records.
def table_to_frame(rows: list[dict]) -> pd.DataFrame:
    """
    Convert result['tables'][name] (a list of dicts) into a DataFrame.

    The executor already guarantees JSON-safe values: numbers, strings,
    booleans, None, and ISO date strings. We do not re-parse anything here,
    because display should show exactly what was computed.
    """
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows)


# TASK 5: Small column-role helpers.
def _prettify(table_name: str) -> str:
    """Turn 'revenue_by_region' into 'Revenue by region'."""
    text = str(table_name).replace("_", " ").strip()
    if not text:
        return "Result"
    return text[0].upper() + text[1:]


def _name_suggests_id(column: str) -> bool:
    """Names like 'id', 'order_id', or 'customer_id' are identifiers."""
    lowered = str(column).lower()
    return lowered in {"id", "index"} or lowered.endswith("_id")


def _looks_like_dates(series: pd.Series) -> bool:
    """
    Decide whether an object column holds date-like text.

    A column qualifies only if:
    - it is not numeric or boolean,
    - at least 80% of non-null sample values start like YYYY-MM-DD,
    - pandas can actually parse at least 80% of them.

    The two checks together avoid the classic bug where an ID column such as
    "20240115" is silently treated as a date.
    """
    if is_numeric_dtype(series) or is_bool_dtype(series):
        return False

    sample = series.dropna().astype(str).head(50)
    if sample.empty:
        return False

    looks_right = sample.str.match(_DATE_PATTERN).mean() >= 0.8
    if not looks_right:
        return False

    parsed = pd.to_datetime(series, errors="coerce", format="mixed")
    return parsed.notna().mean() >= 0.8


# TASK 6: Sort every column into a role.
# The order matters: numeric -> date -> boolean -> category -> other.
def classify_columns(
    df: pd.DataFrame,
    max_categories: int = DEFAULT_MAX_CATEGORIES,
) -> dict[str, list[str]]:
    """
    Return {'numeric': [...], 'date': [...], 'category': [...], 'other': [...]}.

    - numeric: usable as a y-axis measurement.
    - date: usable as a time-series x-axis.
    - category: low-cardinality text or boolean, usable as a bar x-axis.
    - other: IDs, free text, and anything too high-cardinality to chart.
    """
    numeric: list[str] = []
    date: list[str] = []
    category: list[str] = []
    other: list[str] = []

    for column in df.columns:
        series = df[column]

        if is_bool_dtype(series):
            category.append(column)
            continue

        if is_numeric_dtype(series):
            # A numeric column whose name is an ID is not a measurement.
            if _name_suggests_id(column):
                other.append(column)
            else:
                numeric.append(column)
            continue

        if _looks_like_dates(series):
            date.append(column)
            continue

        try:
            distinct = int(series.nunique(dropna=True))
        except TypeError:
            # Unhashable values (rare) cannot be categories.
            other.append(column)
            continue

        if 1 <= distinct <= max_categories:
            category.append(column)
        else:
            other.append(column)

    return {
        "numeric": numeric,
        "date": date,
        "category": category,
        "other": other,
    }


# TASK 7: Choose a chart from the table's shape.
# The rules are deliberately simple and explainable. A 3B LLM is not involved:
# this is deterministic code, so the same table always gets the same chart.
def suggest_chart(
    df: pd.DataFrame,
    table_name: str = "table",
    max_categories: int = DEFAULT_MAX_CATEGORIES,
    max_rows: int = DEFAULT_MAX_ROWS,
) -> ChartSpec | None:
    """
    Pick a chart type, or return None when a plain table is the honest choice.

    Priority:
    1. date + numeric  -> line chart (time series)
    2. category + numeric -> bar chart
    3. two or more numeric -> scatter chart
    4. one numeric -> bar chart over row numbers
    5. otherwise -> None (show the table only)
    """
    if df is None or df.empty or len(df.columns) == 0:
        return None

    # Work on a bounded copy so a giant table cannot stall figure building.
    if len(df) > max_rows:
        df = df.head(max_rows)

    roles = classify_columns(df, max_categories=max_categories)
    numeric = roles["numeric"]
    dates = roles["date"]
    categories = roles["category"]
    title = _prettify(table_name)

    if dates and numeric:
        x = dates[0]
        y = numeric[:4]
        return ChartSpec(
            kind="line",
            x=x,
            y=y,
            title=title,
            reason=f"time series: '{x}' over {', '.join(repr(c) for c in y)}",
        )

    # A 1-row multi-metric record (e.g. "best car") reads better as a table
    # than a grouped bar chart mixing incompatible numeric scales.
    if len(df) == 1 and len(numeric) >= 2:
        return None

    if categories and numeric:
        # Use the category with the fewest distinct values to keep bars legible.
        ordered_cats = sorted(
            categories, key=lambda c: int(df[c].nunique(dropna=True))
        )
        x = ordered_cats[0]
        y = numeric[:4]
        group_by: str | None = None
        if len(ordered_cats) >= 2 and len(y) == 1:
            candidate = ordered_cats[1]
            n_groups = int(df[candidate].nunique(dropna=True))
            if 2 <= n_groups <= 12 and df.duplicated(subset=[x]).any():
                group_by = candidate
        return ChartSpec(
            kind="bar",
            x=x,
            y=y,
            title=title,
            reason=f"category '{x}' over {', '.join(repr(c) for c in y)}",
            group_by=group_by,
        )

    if len(numeric) >= 2 and len(df) >= 2:
        x = numeric[0]
        y = [numeric[1]]
        return ChartSpec(
            kind="scatter",
            x=x,
            y=y,
            title=title,
            reason=f"two numeric columns: '{x}' vs '{y[0]}'",
        )

    if len(numeric) == 1:
        y = [numeric[0]]
        return ChartSpec(
            kind="bar",
            x=None,
            y=y,
            title=title,
            reason=f"single numeric column '{y[0]}' plotted by row",
        )

    return None


# TASK 8: Build the Plotly figure described by a ChartSpec.
def build_figure(df: pd.DataFrame, spec: ChartSpec) -> go.Figure:
    """
    Create a Plotly figure without mutating the caller's DataFrame.

    Sorting is a display choice:
    - line charts sort by x so the time order is correct;
    - bar charts sort by the first metric so the biggest bar is first;
    - scatter charts keep the original row order.
    """
    if df is None or df.empty:
        raise ValueError("Cannot build a chart from an empty table")

    columns = ([spec.x] if spec.x else []) + spec.y
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(f"Chart columns not found in table: {missing}")
    if not spec.y:
        raise ValueError("A chart needs at least one y column")

    # Copy before sorting so the caller's frame keeps its original order.
    data = df.copy()
    fig = go.Figure()

    if spec.kind == "line":
        if spec.x is None:
            raise ValueError("A line chart requires an x column")
        parsed_x = pd.to_datetime(data[spec.x], errors="coerce", format="mixed")
        data = data.assign(_parsed_x=parsed_x).dropna(subset=["_parsed_x"])
        data = data.sort_values("_parsed_x")
        x_values = data["_parsed_x"]
        for column in spec.y:
            fig.add_trace(
                go.Scatter(
                    x=x_values,
                    y=data[column],
                    mode="lines+markers",
                    name=str(column),
                )
            )
        fig.update_xaxes(title_text=str(spec.x))

    elif spec.kind == "bar":
        if spec.x is not None and spec.group_by and spec.group_by in data.columns:
            y_col = spec.y[0]
            pivoted = (
                data.groupby([spec.x, spec.group_by], dropna=False)[y_col]
                .sum()
                .unstack(fill_value=0)
            )
            order = pivoted.sum(axis=1).sort_values(ascending=False).index
            pivoted = pivoted.loc[order]
            x_values = [str(v) for v in pivoted.index]
            for group_val in pivoted.columns:
                fig.add_trace(
                    go.Bar(
                        x=x_values,
                        y=pivoted[group_val].tolist(),
                        name=str(group_val),
                    )
                )
            fig.update_layout(barmode="group")
            fig.update_xaxes(title_text=str(spec.x))
        else:
            if spec.x is not None:
                data = data.sort_values(
                    spec.y[0], ascending=False, na_position="last"
                )
                x_values = data[spec.x].astype(str)
                x_title = str(spec.x)
            else:
                x_values = data.index.astype(str)
                x_title = "row"

            for column in spec.y:
                fig.add_trace(
                    go.Bar(x=x_values, y=data[column], name=str(column))
                )
            fig.update_layout(barmode="group")
            fig.update_xaxes(title_text=x_title)

    elif spec.kind == "scatter":
        if spec.x is None:
            raise ValueError("A scatter chart requires an x column")
        for column in spec.y:
            fig.add_trace(
                go.Scatter(
                    x=data[spec.x],
                    y=data[column],
                    mode="markers",
                    name=f"{spec.x} vs {column}",
                )
            )
        fig.update_xaxes(title_text=str(spec.x))

    else:
        raise ValueError(f"Unknown chart kind: {spec.kind!r}")

    fig.update_layout(
        title=spec.title,
        template="plotly_white",
        legend_title_text="",
        margin=dict(l=40, r=20, t=60, b=40),
    )
    return fig


# TASK 9: Work on a whole AnalysisResult.
def suggest_charts(
    result: AnalysisResult,
    max_categories: int = DEFAULT_MAX_CATEGORIES,
) -> dict[str, ChartSpec]:
    """Return one ChartSpec per table that can be charted; skip the rest."""
    charts: dict[str, ChartSpec] = {}
    for name, rows in result.tables.items():
        frame = table_to_frame(rows)
        spec = suggest_chart(frame, name, max_categories=max_categories)
        if spec is not None:
            charts[name] = spec
    return charts


def build_figures(
    result: AnalysisResult,
    max_categories: int = DEFAULT_MAX_CATEGORIES,
) -> dict[str, go.Figure]:
    """Return {table_name: Plotly Figure} for every chartable table."""
    figures: dict[str, go.Figure] = {}
    for name, spec in suggest_charts(result, max_categories).items():
        frame = table_to_frame(result.tables[name])
        figures[name] = build_figure(frame, spec)
    return figures


def render_spec_png(
    df: pd.DataFrame,
    spec: ChartSpec,
    output_path: str | Path,
) -> str:
    """
    Render a ChartSpec to a clean Matplotlib PNG so reports and storytelling
    docs can always embed visuals even when no save_chart() call ran.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = df.copy()
    fig, ax = plt.subplots(figsize=(7.2, 4.0))

    try:
        palette = ["#2E86AB", "#F18F01", "#2A9D8F", "#C73E1D"]

        if spec.kind == "line" and spec.x is not None:
            parsed_x = pd.to_datetime(data[spec.x], errors="coerce", format="mixed")
            data = data.assign(_parsed_x=parsed_x).dropna(subset=["_parsed_x"])
            data = data.sort_values("_parsed_x")
            for idx, col in enumerate(spec.y):
                ax.plot(
                    data["_parsed_x"],
                    data[col],
                    marker="o",
                    linewidth=2,
                    color=palette[idx % len(palette)],
                    label=str(col),
                )
            ax.set_xlabel(str(spec.x))
            fig.autofmt_xdate(rotation=30)
            if len(spec.y) > 1:
                ax.legend(frameon=False)

        elif spec.kind == "bar":
            if spec.x is not None and spec.group_by and spec.group_by in data.columns:
                y_col = spec.y[0]
                pivoted = (
                    data.groupby([spec.x, spec.group_by], dropna=False)[y_col]
                    .sum()
                    .unstack(fill_value=0)
                )
                order = pivoted.sum(axis=1).sort_values(ascending=False).index
                pivoted = pivoted.loc[order]
                x_labels = [str(v) for v in pivoted.index]
                positions = np.arange(len(x_labels))
                n_groups = max(len(pivoted.columns), 1)
                width = 0.8 / n_groups
                for idx, group_val in enumerate(pivoted.columns):
                    offset = (idx - (n_groups - 1) / 2.0) * width
                    ax.bar(
                        positions + offset,
                        pivoted[group_val].to_numpy(),
                        width=width,
                        color=palette[idx % len(palette)],
                        label=str(group_val),
                    )
                ax.set_xticks(positions)
                ax.set_xticklabels(x_labels)
                ax.set_xlabel(str(spec.x))
                ax.legend(frameon=False)
            else:
                if spec.x is not None:
                    data = data.sort_values(
                        spec.y[0], ascending=False, na_position="last"
                    )
                    x_labels = data[spec.x].astype(str).tolist()
                    x_title = str(spec.x)
                else:
                    x_labels = data.index.astype(str).tolist()
                    x_title = "row"

                positions = np.arange(len(x_labels))
                n_series = len(spec.y)
                width = 0.8 / max(n_series, 1)
                for idx, col in enumerate(spec.y):
                    offset = (idx - (n_series - 1) / 2.0) * width
                    ax.bar(
                        positions + offset,
                        data[col].to_numpy(),
                        width=width,
                        color=palette[idx % len(palette)],
                        label=str(col),
                    )
                ax.set_xticks(positions)
                ax.set_xticklabels(x_labels)
                ax.set_xlabel(x_title)
                if n_series > 1:
                    ax.legend(frameon=False)

            if len(x_labels) >= 5 or any(len(lbl) > 10 for lbl in x_labels):
                ax.tick_params(axis="x", rotation=30)
                for tick in ax.get_xticklabels():
                    tick.set_horizontalalignment("right")

        elif spec.kind == "scatter" and spec.x is not None:
            for idx, col in enumerate(spec.y):
                ax.scatter(
                    data[spec.x],
                    data[col],
                    alpha=0.75,
                    color=palette[idx % len(palette)],
                    label=str(col),
                )
            ax.set_xlabel(str(spec.x))
            ax.set_ylabel(", ".join(str(c) for c in spec.y))
            if len(spec.y) > 1:
                ax.legend(frameon=False)

        ax.set_title(spec.title, fontsize=11, fontweight="bold", pad=10)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        fig.tight_layout()
        fig.savefig(path, dpi=150, bbox_inches="tight")
    finally:
        plt.close(fig)

    return path.as_posix()


def ensure_result_charts(
    result: AnalysisResult,
    charts_dir: str | Path | None = None,
    prefix: str = "qa",
    max_categories: int = DEFAULT_MAX_CATEGORIES,
) -> list[str]:
    """
    If a successful AnalysisResult has chartable tables but no saved PNG charts,
    render Matplotlib PNGs for them so reports/stories include the visuals.
    """
    if not result.ok or result.figure_paths or not result.tables:
        return list(result.figure_paths)

    target_dir = (
        Path(charts_dir)
        if charts_dir is not None
        else Path(__file__).resolve().parents[1] / "outputs" / "charts"
    )
    target_dir.mkdir(parents=True, exist_ok=True)

    saved: list[str] = []
    for name, spec in suggest_charts(result, max_categories=max_categories).items():
        frame = table_to_frame(result.tables[name])
        safe_name = re.sub(r"[^a-zA-Z0-9_-]+", "_", f"{prefix}_{name}").strip("_")
        if not safe_name:
            safe_name = "chart"
        out_path = target_dir / f"{safe_name}_{uuid.uuid4().hex[:8]}.png"
        saved.append(render_spec_png(frame, spec, out_path))
    return saved


# TASK 10: Format scalars for display without changing the stored values.
def format_scalar(name: str, value) -> str:
    """
    Render one scalar as 'name: value'.

    This is presentation only. The exact value stays in result.scalars; we
    never write these rounded strings back into the result.
    """
    if value is None:
        return f"{name}: n/a"

    # bool must be checked before int, because bool is a subclass of int.
    if isinstance(value, bool):
        return f"{name}: {value}"

    if isinstance(value, int):
        return f"{name}: {value:,}"

    if isinstance(value, float):
        if value != value:  # NaN check without importing math
            return f"{name}: n/a"
        if float(value).is_integer() and abs(value) < 1e15:
            return f"{name}: {int(value):,}"
        return f"{name}: {value:,.2f}"

    return f"{name}: {value}"


def format_scalars(scalars: dict) -> list[str]:
    """Format every scalar in the order the executor returned them."""
    return [format_scalar(name, value) for name, value in scalars.items()]


# TASK 11: Self-test. Run: python -m src.visualizer
if __name__ == "__main__":
    # The project path contains Japanese characters; keep console output safe.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    # 11a: A category and a measurement should become a bar chart.
    region_table = pd.DataFrame(
        {
            "region": ["East", "West", "North"],
            "revenue": [40.0, 70.0, 40.0],
        }
    )
    region_spec = suggest_chart(region_table, "revenue_by_region")
    assert region_spec is not None
    assert region_spec.kind == "bar"
    assert region_spec.x == "region"
    assert region_spec.y == ["revenue"]
    print("bar   :", region_spec)

    # 11b: A date and a measurement should become a line chart.
    date_table = pd.DataFrame(
        {
            "order_date": ["2024-01-01", "2024-01-02", "2024-01-03"],
            "revenue": [10.0, 20.0, 15.0],
        }
    )
    date_spec = suggest_chart(date_table, "revenue_by_date")
    assert date_spec is not None
    assert date_spec.kind == "line"
    assert date_spec.x == "order_date"
    print("line  :", date_spec)

    # 11c: Two measurements should become a scatter chart.
    scatter_table = pd.DataFrame(
        {"quantity": [1, 2, 3, 4], "revenue": [10.0, 22.0, 31.0, 45.0]}
    )
    scatter_spec = suggest_chart(scatter_table, "quantity_vs_revenue")
    assert scatter_spec is not None
    assert scatter_spec.kind == "scatter"
    assert scatter_spec.x == "quantity"
    assert scatter_spec.y == ["revenue"]
    print("scatter:", scatter_spec)

    # 11d: A single measurement should be plotted by row.
    single_table = pd.DataFrame({"revenue": [10.0, 20.0, 30.0]})
    single_spec = suggest_chart(single_table, "revenue")
    assert single_spec is not None
    assert single_spec.kind == "bar"
    assert single_spec.x is None
    assert single_spec.y == ["revenue"]
    print("single:", single_spec)

    # 11e: An ID column must not be used as a measurement or a category axis.
    id_table = pd.DataFrame(
        {"order_id": [1001, 1002, 1003], "revenue": [10.0, 20.0, 30.0]}
    )
    id_spec = suggest_chart(id_table, "orders")
    assert id_spec is not None
    assert id_spec.kind == "bar"
    assert id_spec.x is None, "order_id must not become the x-axis"
    assert id_spec.y == ["revenue"]
    print("id-col:", id_spec)

    # 11f: Text with no measurement cannot be charted honestly.
    text_only = pd.DataFrame({"region": ["East", "West"]})
    assert suggest_chart(text_only, "regions") is None

    # 11g: An empty table returns no chart.
    assert suggest_chart(pd.DataFrame(), "empty") is None
    assert suggest_chart(table_to_frame([]), "empty") is None

    # 11h: High-cardinality text is an ID, not a category axis.
    many = pd.DataFrame(
        {
            "label": [f"item_{i}" for i in range(100)],
            "value": list(range(100)),
        }
    )
    many_spec = suggest_chart(many, "many_labels", max_categories=30)
    assert many_spec is not None
    assert many_spec.kind == "bar"
    assert many_spec.x is None, "100 categories are too many for a bar axis"
    print("high-card:", many_spec)

    # 11i: Build real figures and check trace counts.
    region_fig = build_figure(region_table, region_spec)
    assert isinstance(region_fig, go.Figure)
    assert len(region_fig.data) == 1

    date_fig = build_figure(date_table, date_spec)
    assert isinstance(date_fig, go.Figure)
    assert len(date_fig.data) == 1

    # 11j: build_figure must not mutate the caller's DataFrame.
    snapshot = region_table.copy(deep=True)
    build_figure(region_table, region_spec)
    pd.testing.assert_frame_equal(region_table, snapshot)

    # 11k: The whole-result helpers skip tables that should not be charted.
    result = AnalysisResult(
        ok=True,
        scalars={"total_revenue": 150.0, "row_count": 5},
        tables={
            "revenue_by_region": region_table.to_dict("records"),
            "revenue_by_date": date_table.to_dict("records"),
            "region_lookup": [{"region": "East"}, {"region": "West"}],
        },
    )
    charts = suggest_charts(result)
    assert set(charts) == {"revenue_by_region", "revenue_by_date"}

    figures = build_figures(result)
    assert set(figures) == set(charts)
    for name, figure in figures.items():
        assert isinstance(figure, go.Figure), name

    # 11l: Scalar formatting is display-only and handles the common types.
    assert format_scalar("total", 150.0) == "total: 150"
    assert format_scalar("total", 150.5) == "total: 150.50"
    assert format_scalar("rows", 1234567) == "rows: 1,234,567"
    assert format_scalar("ok", True) == "ok: True"
    assert format_scalar("missing", None) == "missing: n/a"
    assert format_scalars({"a": 1, "b": 2.5}) == ["a: 1", "b: 2.50"]

    # 11m: This module must stay Streamlit-free so it can run anywhere.
    assert "streamlit" not in sys.modules, (
        "visualizer.py must not import Streamlit"
    )

    print("\nscalar lines:", format_scalars(result.scalars))
    print("chartable tables:", list(charts))
    print("\nvisualizer.py self-test passed")
