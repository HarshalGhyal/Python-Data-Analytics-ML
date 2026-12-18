"""
reporter.py
===========
TASK: Turn the whole session into a shareable artifact: one Markdown file and
one PDF with the same content.

The report contains:
- a dataset overview (rows before/after, columns, issue counts),
- every issue that was detected before cleaning,
- every cleaning decision that was actually applied,
- the issues that remain after cleaning (if a re-profile was done),
- each question, its grounded answer, the computed numbers, the tables,
  the chart images, and (optionally) the generated code.

Why two formats?
- Markdown is easy to copy, diff, and paste into chat or a wiki.
- PDF is what a non-technical reader expects to receive.

Design rule: this module takes plain data objects. It does not read the
cleaned DataFrame and it does not call the LLM. That means a report can be
rebuilt from saved records alone.
"""

# TASK 1: Imports.
# `escape` protects ReportLab's XML-like Paragraph markup.
import os
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    Preformatted,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from src.schemas import (
    AnalysisResult,
    CleaningLogEntry,
    DatasetInsights,
    Issue,
    QARecord,
    StoryDocument,
)

# TASK 2: Fixed locations and layout constants.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = PROJECT_ROOT / "outputs" / "reports"

# A4 is 210 x 297 mm. With an 18 mm margin on each side, usable width is 174 mm.
MARGIN = 18 * mm
USABLE_WIDTH = A4[0] - 2 * MARGIN

# These caps keep one pathological table from turning the report into 200 pages.
MAX_ISSUE_ROWS = 50
MAX_LOG_ROWS = 200
MAX_TABLE_ROWS = 12
MAX_TABLE_COLUMNS = 8
MAX_CODE_LINES = 120


# TASK 3: Bundle everything the report needs in one object.
# Using a dataclass means both build_markdown() and build_pdf() receive the
# same fields, so the two formats cannot drift apart.
@dataclass
class ReportData:
    dataset_name: str
    rows_before: int
    rows_after: int
    column_count: int
    before_issues: list[Issue] = field(default_factory=list)
    cleaning_log: list[CleaningLogEntry] = field(default_factory=list)
    qa_records: list[QARecord] = field(default_factory=list)
    # None means "no re-profile was run", which is different from an empty list
    # ("re-profiled and nothing remains"). The report says which one happened.
    after_issues: list[Issue] | None = None
    # Optional: the app can pass the cleaned column names for the summary.
    column_names: list[str] = field(default_factory=list)
    insights: DatasetInsights | None = None
    generated_at: datetime = field(default_factory=datetime.now)


# TASK 4: Text helpers.
# Every string that reaches Markdown or ReportLab passes through here, so a
# stray pipe, newline, or control character cannot break a table or a PDF.

def _clean_text(value, max_len: int | None = None) -> str:
    """Flatten any value to a single safe line of text."""
    if value is None:
        return ""
    text = str(value)
    # Control characters below ASCII 32 are illegal in ReportLab's XML parser.
    text = "".join(ch for ch in text if ch >= " " or ch in "\t\n\r")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\t", " ")
    # Collapse newlines for table cells; paragraphs keep their own newlines.
    text = text.replace("\n", " ")
    text = " ".join(text.split())
    if max_len is not None and len(text) > max_len:
        text = text[:max_len].rstrip() + "..."
    return text


def _md_text(value, max_len: int | None = 200) -> str:
    """Escape a value for a Markdown table cell."""
    return _clean_text(value, max_len).replace("|", "\\|")


def _xml(value, max_len: int | None = 300) -> str:
    """Escape a value for a ReportLab Paragraph."""
    return escape(_clean_text(value, max_len))


def _scalar_text(value) -> str:
    """Readable scalar value; the stored value is never changed."""
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        return f"{value:,}"
    if isinstance(value, float):
        if value != value:  # NaN
            return "n/a"
        if float(value).is_integer() and abs(value) < 1e15:
            return f"{int(value):,}"
        return f"{value:,.2f}"
    return _clean_text(value, 200)


def _columns_text(columns: list[str]) -> str:
    return ", ".join(str(column) for column in columns) if columns else "(whole row)"


# TASK 5: Markdown building blocks.
def _markdown_table(
    headers: list[str],
    rows: list[list],
    max_rows: int | None = None,
) -> str:
    total = len(rows)
    shown = rows if max_rows is None else rows[:max_rows]

    lines = [
        "| " + " | ".join(_md_text(header) for header in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in shown:
        lines.append("| " + " | ".join(_md_text(cell) for cell in row) + " |")

    if max_rows is not None and total > max_rows:
        lines.append("")
        lines.append(f"*Showing {len(shown)} of {total} rows.*")

    return "\n".join(lines)


def _qa_headers(rows: list[dict], max_columns: int) -> list[str]:
    """Ordered union of keys, capped so a wide table stays readable."""
    headers: list[str] = []
    for row in rows:
        for key in row:
            if key not in headers:
                headers.append(str(key))
    return headers[:max_columns]


def _markdown_qa_table(rows: list[dict]) -> str:
    if not rows:
        return "*(empty table)*"

    headers = _qa_headers(rows, MAX_TABLE_COLUMNS)
    body = [[row.get(header) for header in headers] for row in rows]
    return _markdown_table(headers, body, max_rows=MAX_TABLE_ROWS)


def _markdown_chart_link(
    figure_path: str | Path,
    chart_link_root: str | Path | None,
) -> str:
    path = Path(figure_path)
    if chart_link_root is not None:
        try:
            link = Path(
                os.path.relpath(path, start=Path(chart_link_root))
            ).as_posix()
        except ValueError:
            link = path.as_posix()
    else:
        link = path.as_posix()
    caption = _clean_text(path.name, 120)
    return f"![{caption}](<{link}>)"


# TASK 6: Markdown public builder.
def build_markdown(
    data: ReportData,
    include_code: bool = True,
    chart_link_root: str | Path | None = None,
) -> str:
    """
    Build the complete Markdown report as one string.

    `chart_link_root` controls how chart images are linked. When it is the
    folder the .md will be saved in, the links become portable relative paths
    such as `../charts/foo.png`. When it is None, the original paths are used.
    """
    name = _clean_text(data.dataset_name, 120) or "dataset"
    lines: list[str] = []

    lines.append(f"# Data Analysis Report: {name}")
    lines.append("")
    lines.append(f"*Generated {data.generated_at:%Y-%m-%d %H:%M}*")
    lines.append("")

    # TASK 6a: Dataset overview.
    removed = max(data.rows_before - data.rows_after, 0)
    affected_before = sum(issue.count for issue in data.before_issues)

    overview_rows = [
        ["Rows before cleaning", f"{data.rows_before:,}"],
        ["Rows after cleaning", f"{data.rows_after:,}"],
        ["Rows removed", f"{removed:,}"],
        ["Columns", f"{data.column_count:,}"],
        ["Issue groups detected", f"{len(data.before_issues):,}"],
        ["Affected row-instances (before)", f"{affected_before:,}"],
        ["Cleaning steps applied", f"{len(data.cleaning_log):,}"],
        ["Questions answered", f"{len(data.qa_records):,}"],
    ]
    if data.after_issues is not None:
        affected_after = sum(issue.count for issue in data.after_issues)
        overview_rows.append(
            ["Affected row-instances (after)", f"{affected_after:,}"]
        )
    if data.column_names:
        overview_rows.append(
            ["Column names", ", ".join(str(name) for name in data.column_names)]
        )

    lines.append("## Dataset overview")
    lines.append("")
    lines.append(_markdown_table(["Item", "Value"], overview_rows))
    lines.append("")

    # TASK 6b: Issues detected before cleaning.
    lines.append("## Detected data issues (before cleaning)")
    lines.append("")
    if not data.before_issues:
        lines.append("No data issues were detected.")
    else:
        rows = [
            [
                issue.issue_id,
                issue.kind,
                issue.severity,
                _columns_text(issue.columns),
                issue.count,
                issue.message,
            ]
            for issue in data.before_issues
        ]
        lines.append(
            _markdown_table(
                ["Issue ID", "Kind", "Severity", "Columns", "Rows", "Message"],
                rows,
                max_rows=MAX_ISSUE_ROWS,
            )
        )
    lines.append("")

    # TASK 6c: Cleaning actions actually applied.
    lines.append("## Cleaning decisions applied")
    lines.append("")
    if not data.cleaning_log:
        lines.append("No cleaning steps were applied.")
    else:
        rows = []
        for entry in data.cleaning_log:
            message = entry.message
            if entry.user_note:
                message = f"{message} (note: {entry.user_note})"
            rows.append(
                [
                    entry.step,
                    entry.action,
                    entry.issue_id,
                    entry.rows_affected,
                    message,
                ]
            )
        lines.append(
            _markdown_table(
                ["Step", "Action", "Issue", "Rows", "Message"],
                rows,
                max_rows=MAX_LOG_ROWS,
            )
        )
    lines.append("")

    # TASK 6d: What is left after cleaning.
    lines.append("## Issues remaining after cleaning")
    lines.append("")
    if data.after_issues is None:
        lines.append(
            "No post-cleaning profile was recorded for this report."
        )
    elif not data.after_issues:
        lines.append("No issues remain after cleaning.")
    else:
        rows = [
            [
                issue.issue_id,
                issue.kind,
                issue.severity,
                _columns_text(issue.columns),
                issue.count,
                issue.message,
            ]
            for issue in data.after_issues
        ]
        lines.append(
            _markdown_table(
                ["Issue ID", "Kind", "Severity", "Columns", "Rows", "Message"],
                rows,
                max_rows=MAX_ISSUE_ROWS,
            )
        )
    lines.append("")

    # TASK 6d2: Automated exploratory data insights (when computed).
    if data.insights is not None:
        lines.append("## Key data insights")
        lines.append("")
        lines.append(f"**{_clean_text(data.insights.headline, 300)}**")
        lines.append("")
        if data.insights.summary_bullets:
            for bullet in data.insights.summary_bullets:
                lines.append(f"- {_clean_text(bullet, 500)}")
            lines.append("")

        for item in data.insights.items:
            lines.append(f"### {_clean_text(item.title, 200)}")
            lines.append("")
            lines.append(_clean_text(item.finding, 1000))
            lines.append("")
            if item.table_rows:
                table_title = _clean_text(item.table_name or item.title, 100)
                lines.append(f"**Table: {table_title}**")
                lines.append("")
                lines.append(_markdown_qa_table(item.table_rows))
                lines.append("")
            for figure_path in item.figure_paths:
                lines.append(_markdown_chart_link(figure_path, chart_link_root))
                lines.append("")

        if data.insights.recommendations:
            lines.append("### Recommendations")
            lines.append("")
            for rec in data.insights.recommendations:
                lines.append(f"- {_clean_text(rec, 500)}")
            lines.append("")

    # TASK 6e: Questions, answers, and evidence.
    lines.append("## Questions and answers")
    lines.append("")
    if not data.qa_records:
        lines.append("No questions were answered.")
        lines.append("")

    for index, record in enumerate(data.qa_records, start=1):
        lines.append(f"### Q{index}: {_clean_text(record.question, 300)}")
        lines.append("")
        lines.append(_clean_text(record.answer, 2000))
        lines.append("")

        result = record.result
        if result is not None:
            if result.scalars:
                lines.append("**Computed values**")
                lines.append("")
                for key, value in result.scalars.items():
                    lines.append(f"- `{_clean_text(key, 80)}`: {_scalar_text(value)}")
                lines.append("")

            for table_name, rows in result.tables.items():
                lines.append(f"**Table: {_clean_text(table_name, 100)}**")
                lines.append("")
                lines.append(_markdown_qa_table(rows))
                lines.append("")

            for figure_path in result.figure_paths:
                lines.append(_markdown_chart_link(figure_path, chart_link_root))
                lines.append("")

            if include_code and record.code.strip():
                lines.append("<details>")
                lines.append("<summary>Generated analysis code</summary>")
                lines.append("")
                lines.append("```python")
                lines.append(record.code.strip())
                lines.append("```")
                lines.append("")
                lines.append("</details>")
                lines.append("")

        if index < len(data.qa_records):
            lines.append("---")
            lines.append("")

    lines.append("")
    lines.append("*This report was generated by the AI Data Analyst prototype.*")
    lines.append("")
    return "\n".join(lines)


# TASK 7: PDF styles.
def _make_styles() -> dict:
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            "ReportTitle",
            parent=styles["Title"],
            fontName="Helvetica-Bold",
            fontSize=20,
            leading=24,
            spaceAfter=4,
            textColor=colors.HexColor("#14304f"),
        )
    )
    styles.add(
        ParagraphStyle(
            "SectionHeading",
            parent=styles["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=13,
            leading=17,
            spaceBefore=14,
            spaceAfter=6,
            textColor=colors.HexColor("#14304f"),
        )
    )
    styles.add(
        ParagraphStyle(
            "SubHeading",
            parent=styles["Heading3"],
            fontName="Helvetica-Bold",
            fontSize=10.5,
            leading=14,
            spaceBefore=10,
            spaceAfter=3,
            textColor=colors.HexColor("#14304f"),
        )
    )
    styles.add(
        ParagraphStyle(
            "BodySmall",
            parent=styles["BodyText"],
            fontSize=9,
            leading=12,
            splitLongWords=1,
        )
    )
    styles.add(
        ParagraphStyle(
            "Cell",
            parent=styles["BodyText"],
            fontSize=7.5,
            leading=9.5,
            splitLongWords=1,
        )
    )
    styles.add(
        ParagraphStyle(
            "ReportCode",
            parent=styles["Code"],
            fontName="Courier",
            fontSize=7,
            leading=8.5,
        )
    )
    styles.add(
        ParagraphStyle(
            "Note",
            parent=styles["BodyText"],
            fontSize=7.5,
            leading=9.5,
            textColor=colors.grey,
        )
    )
    styles.add(
        ParagraphStyle(
            "Callout",
            parent=styles["BodyText"],
            fontSize=9.5,
            leading=13.5,
            textColor=colors.HexColor("#14304f"),
        )
    )
    return styles


# TASK 8: PDF building blocks.
def _footer(canvas, document) -> None:
    """Draw the footer on every page."""
    canvas.saveState()
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(colors.grey)
    canvas.drawString(MARGIN, 12 * mm, "AI Data Analyst")
    canvas.drawRightString(
        A4[0] - MARGIN, 12 * mm, f"Page {document.page}"
    )
    canvas.restoreState()


def _pdf_table(
    headers: list[str],
    rows: list[list],
    styles: dict,
    col_ratios: list[float] | None = None,
    max_rows: int = MAX_ISSUE_ROWS,
):
    """
    Build a Table plus an optional truncation note.

    Every cell becomes a Paragraph, so long text wraps instead of running off
    the page. Header cells are bold.
    """
    total = len(rows)
    shown = rows[:max_rows]

    data = [
        [
            Paragraph(f"<b>{_xml(header, 80)}</b>", styles["Cell"])
            for header in headers
        ]
    ]
    for row in shown:
        data.append(
            [
                Paragraph(_xml(cell, 400), styles["Cell"])
                for cell in row
            ]
        )

    if col_ratios is not None and len(col_ratios) == len(headers):
        widths = [USABLE_WIDTH * ratio for ratio in col_ratios]
    else:
        widths = [USABLE_WIDTH / max(len(headers), 1)] * len(headers)

    table = Table(data, colWidths=widths, repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8eef7")),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#b8c4d6")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 3),
                ("RIGHTPADDING", (0, 0), (-1, -1), 3),
                ("TOPPADDING", (0, 0), (-1, -1), 2),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
                (
                    "ROWBACKGROUNDS",
                    (0, 1),
                    (-1, -1),
                    [colors.white, colors.HexColor("#f7f9fc")],
                ),
            ]
        )
    )

    flowables = [table]
    if total > max_rows:
        flowables.append(
            Paragraph(
                f"<i>Showing {len(shown)} of {total} rows.</i>",
                styles["Note"],
            )
        )
    return flowables


def _wrap_code(code: str, width: int = 100) -> str:
    """Hard-wrap code lines so Preformatted cannot run off the page."""
    output: list[str] = []
    for line in code.splitlines()[:MAX_CODE_LINES]:
        while len(line) > width:
            output.append(line[:width])
            line = line[width:]
        output.append(line)
    if len(code.splitlines()) > MAX_CODE_LINES:
        output.append(f"... ({MAX_CODE_LINES} lines shown)")
    return "\n".join(output)


def _image_flowable(path: str, styles: dict):
    """Return an Image scaled to the page, or None if the file is unusable."""
    figure_path = Path(path)
    if not figure_path.exists():
        return None

    try:
        width_px, height_px = ImageReader(str(figure_path)).getSize()
    except Exception:
        return None

    if width_px <= 0 or height_px <= 0:
        return None

    width = USABLE_WIDTH
    height = width * height_px / width_px

    # Cap tall charts so one image does not consume a whole page.
    max_height = 115 * mm
    if height > max_height:
        height = max_height
        width = height * width_px / height_px

    try:
        return Image(str(figure_path), width=width, height=height)
    except Exception:
        return None


def _append_pdf_images(story: list, figure_paths: list[str], styles: dict) -> None:
    for figure_path in figure_paths:
        image = _image_flowable(figure_path, styles)
        if image is not None:
            story.append(Spacer(1, 2 * mm))
            story.append(image)
        else:
            story.append(
                Paragraph(
                    f"<i>Chart not available: "
                    f"{_xml(Path(figure_path).name, 100)}</i>",
                    styles["Note"],
                )
            )


def _append_pdf_record_table(
    story: list,
    table_name: str,
    rows: list[dict],
    styles: dict,
) -> None:
    story.append(Spacer(1, 3 * mm))
    story.append(
        Paragraph(f"Table: {_xml(table_name, 100)}", styles["BodySmall"])
    )
    if not rows:
        story.append(Paragraph("<i>(empty table)</i>", styles["Note"]))
        return
    headers = _qa_headers(rows, MAX_TABLE_COLUMNS)
    body = [[row.get(header) for header in headers] for row in rows]
    story.extend(
        _pdf_table(headers, body, styles, max_rows=MAX_TABLE_ROWS)
    )


# TASK 9: PDF public builder.
def build_pdf(
    data: ReportData,
    output_path: str | Path | None = None,
    include_code: bool = True,
) -> str:
    """Build the PDF and return its path as a string."""
    if output_path is None:
        stamp = data.generated_at.strftime("%Y%m%d_%H%M%S")
        output_path = REPORTS_DIR / f"report_{stamp}.pdf"
    else:
        output_path = Path(output_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    styles = _make_styles()

    document = SimpleDocTemplate(
        str(output_path),
        pagesize=A4,
        leftMargin=MARGIN,
        rightMargin=MARGIN,
        topMargin=MARGIN,
        bottomMargin=MARGIN,
        title=f"Data Analysis Report - {_clean_text(data.dataset_name, 80)}",
        author="AI Data Analyst",
    )

    story: list = []
    name = _clean_text(data.dataset_name, 120) or "dataset"

    story.append(Paragraph("Data Analysis Report", styles["ReportTitle"]))
    story.append(Paragraph(_xml(name, 120), styles["SubHeading"]))
    story.append(
        Paragraph(
            f"Generated {data.generated_at:%Y-%m-%d %H:%M}",
            styles["Note"],
        )
    )

    # TASK 9a: Overview.
    removed = max(data.rows_before - data.rows_after, 0)
    affected_before = sum(issue.count for issue in data.before_issues)

    overview_rows = [
        ["Rows before cleaning", f"{data.rows_before:,}"],
        ["Rows after cleaning", f"{data.rows_after:,}"],
        ["Rows removed", f"{removed:,}"],
        ["Columns", f"{data.column_count:,}"],
        ["Issue groups detected", f"{len(data.before_issues):,}"],
        ["Affected row-instances (before)", f"{affected_before:,}"],
        ["Cleaning steps applied", f"{len(data.cleaning_log):,}"],
        ["Questions answered", f"{len(data.qa_records):,}"],
    ]
    if data.after_issues is not None:
        affected_after = sum(issue.count for issue in data.after_issues)
        overview_rows.append(
            ["Affected row-instances (after)", f"{affected_after:,}"]
        )
    if data.column_names:
        overview_rows.append(
            ["Column names", ", ".join(str(name) for name in data.column_names)]
        )

    story.append(Paragraph("Dataset overview", styles["SectionHeading"]))
    story.extend(
        _pdf_table(
            ["Item", "Value"],
            overview_rows,
            styles,
            col_ratios=[0.6, 0.4],
            max_rows=20,
        )
    )

    # TASK 9b: Issues before cleaning.
    story.append(
        Paragraph("Detected data issues (before cleaning)", styles["SectionHeading"])
    )
    if not data.before_issues:
        story.append(Paragraph("No data issues were detected.", styles["BodySmall"]))
    else:
        rows = [
            [
                issue.issue_id,
                issue.kind,
                issue.severity,
                _columns_text(issue.columns),
                issue.count,
                issue.message,
            ]
            for issue in data.before_issues
        ]
        story.extend(
            _pdf_table(
                ["Issue ID", "Kind", "Severity", "Columns", "Rows", "Message"],
                rows,
                styles,
                col_ratios=[0.15, 0.12, 0.09, 0.16, 0.07, 0.41],
            )
        )

    # TASK 9c: Cleaning decisions.
    story.append(
        Paragraph("Cleaning decisions applied", styles["SectionHeading"])
    )
    if not data.cleaning_log:
        story.append(Paragraph("No cleaning steps were applied.", styles["BodySmall"]))
    else:
        rows = []
        for entry in data.cleaning_log:
            message = entry.message
            if entry.user_note:
                message = f"{message} (note: {entry.user_note})"
            rows.append(
                [
                    entry.step,
                    entry.action,
                    entry.issue_id,
                    entry.rows_affected,
                    message,
                ]
            )
        story.extend(
            _pdf_table(
                ["Step", "Action", "Issue", "Rows", "Message"],
                rows,
                styles,
                col_ratios=[0.06, 0.14, 0.18, 0.08, 0.54],
                max_rows=MAX_LOG_ROWS,
            )
        )

    # TASK 9d: Remaining issues.
    story.append(
        Paragraph("Issues remaining after cleaning", styles["SectionHeading"])
    )
    if data.after_issues is None:
        story.append(
            Paragraph(
                "No post-cleaning profile was recorded for this report.",
                styles["BodySmall"],
            )
        )
    elif not data.after_issues:
        story.append(
            Paragraph("No issues remain after cleaning.", styles["BodySmall"])
        )
    else:
        rows = [
            [
                issue.issue_id,
                issue.kind,
                issue.severity,
                _columns_text(issue.columns),
                issue.count,
                issue.message,
            ]
            for issue in data.after_issues
        ]
        story.extend(
            _pdf_table(
                ["Issue ID", "Kind", "Severity", "Columns", "Rows", "Message"],
                rows,
                styles,
                col_ratios=[0.15, 0.12, 0.09, 0.16, 0.07, 0.41],
            )
        )

    # TASK 9d2: Automated exploratory data insights (when computed).
    if data.insights is not None:
        story.append(PageBreak())
        story.append(Paragraph("Key data insights", styles["SectionHeading"]))
        story.append(
            Paragraph(
                f"<b>{_xml(data.insights.headline, 300)}</b>",
                styles["BodySmall"],
            )
        )
        story.append(Spacer(1, 2 * mm))
        for bullet in data.insights.summary_bullets:
            story.append(
                Paragraph(
                    f"&#8226; {_xml(bullet, 500)}",
                    styles["BodySmall"],
                )
            )

        for item in data.insights.items:
            story.append(
                Paragraph(_xml(item.title, 200), styles["SubHeading"])
            )
            story.append(
                Paragraph(_xml(item.finding, 1000), styles["BodySmall"])
            )
            _append_pdf_images(story, item.figure_paths, styles)
            if item.table_rows:
                _append_pdf_record_table(
                    story,
                    item.table_name or item.title,
                    item.table_rows,
                    styles,
                )

        if data.insights.recommendations:
            story.append(Paragraph("Recommendations", styles["SubHeading"]))
            for rec in data.insights.recommendations:
                story.append(
                    Paragraph(
                        f"&#8226; {_xml(rec, 500)}",
                        styles["BodySmall"],
                    )
                )

    # TASK 9e: Questions and answers.
    if data.qa_records:
        story.append(PageBreak())
    story.append(Paragraph("Questions and answers", styles["SectionHeading"]))
    if not data.qa_records:
        story.append(Paragraph("No questions were answered.", styles["BodySmall"]))

    for index, record in enumerate(data.qa_records, start=1):
        story.append(
            Paragraph(
                f"Q{index}: {_xml(record.question, 300)}",
                styles["SubHeading"],
            )
        )
        story.append(
            Paragraph(_xml(record.answer, 2000), styles["BodySmall"])
        )

        result = record.result
        if result is not None:
            if result.scalars:
                story.append(Spacer(1, 3 * mm))
                story.append(
                    Paragraph("Computed values", styles["BodySmall"])
                )
                for key, value in result.scalars.items():
                    story.append(
                        Paragraph(
                            f"&#8226; <b>{_xml(key, 80)}</b>: "
                            f"{_xml(_scalar_text(value), 120)}",
                            styles["BodySmall"],
                        )
                    )

            # Charts first: a reader sees the picture before the raw table.
            _append_pdf_images(story, result.figure_paths, styles)

            for table_name, rows in result.tables.items():
                _append_pdf_record_table(story, table_name, rows, styles)

            if include_code and record.code.strip():
                story.append(Spacer(1, 3 * mm))
                story.append(
                    Paragraph("Generated analysis code", styles["BodySmall"])
                )
                story.append(
                    Preformatted(_wrap_code(record.code), styles["ReportCode"])
                )

        if index < len(data.qa_records):
            story.append(PageBreak())

    document.build(
        story, onFirstPage=_footer, onLaterPages=_footer
    )
    return str(output_path)


# TASK 10: Convenience writer for Markdown.
def write_markdown(
    data: ReportData,
    output_path: str | Path | None = None,
    include_code: bool = True,
) -> str:
    """Write the Markdown report and return its path as a string."""
    if output_path is None:
        stamp = data.generated_at.strftime("%Y%m%d_%H%M%S")
        output_path = REPORTS_DIR / f"report_{stamp}.md"
    else:
        output_path = Path(output_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        build_markdown(
            data,
            include_code=include_code,
            chart_link_root=output_path.parent,
        ),
        encoding="utf-8",
    )
    return str(output_path)


# TASK 10b: Data Storytelling Document builders (Markdown + PDF).
def build_story_markdown(
    story: StoryDocument,
    chart_link_root: str | Path | None = None,
) -> str:
    """Render a narrative StoryDocument as stakeholder-ready Markdown."""
    lines: list[str] = [f"# {_clean_text(story.title, 200)}"]
    if story.subtitle.strip():
        lines.append("")
        lines.append(f"*{_clean_text(story.subtitle, 300)}*")
    lines.append("")
    lines.append(
        f"*Generated {story.generated_at:%Y-%m-%d %H:%M} "
        f"({story.generated_by.replace('_', ' ')})*"
    )
    lines.append("")
    lines.append("## Executive Summary")
    lines.append("")
    lines.append(f"> {_clean_text(story.executive_hook, 2000)}")
    lines.append("")

    for chapter in story.chapters:
        lines.append(f"## {_clean_text(chapter.heading, 200)}")
        lines.append("")
        lines.append(_clean_text(chapter.narrative, 4000))
        lines.append("")
        if chapter.highlights:
            lines.append("**Key takeaways**")
            lines.append("")
            for bullet in chapter.highlights:
                lines.append(f"- {_clean_text(bullet, 600)}")
            lines.append("")
        for figure_path in chapter.figure_paths:
            lines.append(_markdown_chart_link(figure_path, chart_link_root))
            lines.append("")
        if chapter.table_rows:
            table_title = _clean_text(chapter.table_name or chapter.heading, 100)
            lines.append(f"**Supporting table: {table_title}**")
            lines.append("")
            lines.append(_markdown_qa_table(chapter.table_rows))
            lines.append("")

    if story.recommendations:
        lines.append("## Recommendations & Next Steps")
        lines.append("")
        for idx, rec in enumerate(story.recommendations, start=1):
            lines.append(f"{idx}. {_clean_text(rec, 600)}")
        lines.append("")

    if story.closing_note.strip():
        lines.append("---")
        lines.append("")
        lines.append(f"*{_clean_text(story.closing_note, 1000)}*")
        lines.append("")

    return "\n".join(lines)


def write_story_markdown(
    story: StoryDocument,
    output_path: str | Path | None = None,
) -> str:
    """Write the Storytelling Markdown document and return its path."""
    if output_path is None:
        stamp = story.generated_at.strftime("%Y%m%d_%H%M%S")
        output_path = REPORTS_DIR / f"story_{stamp}.md"
    else:
        output_path = Path(output_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        build_story_markdown(story, chart_link_root=output_path.parent),
        encoding="utf-8",
    )
    return str(output_path)


def build_story_pdf(
    story_doc: StoryDocument,
    output_path: str | Path | None = None,
) -> str:
    """Build the narrative Storytelling PDF and return its path."""
    if output_path is None:
        stamp = story_doc.generated_at.strftime("%Y%m%d_%H%M%S")
        output_path = REPORTS_DIR / f"story_{stamp}.pdf"
    else:
        output_path = Path(output_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    styles = _make_styles()

    document = SimpleDocTemplate(
        str(output_path),
        pagesize=A4,
        leftMargin=MARGIN,
        rightMargin=MARGIN,
        topMargin=MARGIN,
        bottomMargin=MARGIN,
        title=_clean_text(story_doc.title, 100),
        author="AI Data Analyst",
    )

    flow: list = []
    flow.append(Paragraph(_xml(story_doc.title, 200), styles["ReportTitle"]))
    if story_doc.subtitle.strip():
        flow.append(Paragraph(_xml(story_doc.subtitle, 300), styles["SubHeading"]))
    flow.append(
        Paragraph(
            f"Generated {story_doc.generated_at:%Y-%m-%d %H:%M} "
            f"({story_doc.generated_by.replace('_', ' ')})",
            styles["Note"],
        )
    )
    flow.append(Spacer(1, 4 * mm))

    # Shaded executive callout box.
    hook_box = Table(
        [[Paragraph(_xml(story_doc.executive_hook, 2000), styles["Callout"])]],
        colWidths=[USABLE_WIDTH],
    )
    hook_box.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#eef4fb")),
                ("LINEBEFORE", (0, 0), (0, -1), 3, colors.HexColor("#2E86AB")),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    flow.append(hook_box)

    for chapter in story_doc.chapters:
        flow.append(
            Paragraph(_xml(chapter.heading, 200), styles["SectionHeading"])
        )
        flow.append(
            Paragraph(_xml(chapter.narrative, 4000), styles["BodySmall"])
        )
        if chapter.highlights:
            flow.append(Spacer(1, 2 * mm))
            for bullet in chapter.highlights:
                flow.append(
                    Paragraph(
                        f"&#8226; {_xml(bullet, 600)}",
                        styles["BodySmall"],
                    )
                )
        _append_pdf_images(flow, chapter.figure_paths, styles)
        if chapter.table_rows:
            _append_pdf_record_table(
                flow,
                chapter.table_name or chapter.heading,
                chapter.table_rows,
                styles,
            )

    if story_doc.recommendations:
        flow.append(
            Paragraph("Recommendations & Next Steps", styles["SectionHeading"])
        )
        for idx, rec in enumerate(story_doc.recommendations, start=1):
            flow.append(
                Paragraph(
                    f"<b>{idx}.</b> {_xml(rec, 600)}",
                    styles["BodySmall"],
                )
            )

    if story_doc.closing_note.strip():
        flow.append(Spacer(1, 5 * mm))
        flow.append(
            Paragraph(
                f"<i>{_xml(story_doc.closing_note, 1000)}</i>",
                styles["Note"],
            )
        )

    document.build(flow, onFirstPage=_footer, onLaterPages=_footer)
    return str(output_path)


# TASK 11: Self-test. Run: python -m src.reporter
if __name__ == "__main__":
    # The project path contains Japanese characters; keep console output safe.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    # 11a: Generate one real chart image so the PDF path is exercised.
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    charts_dir = PROJECT_ROOT / "outputs" / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)

    chart_path = charts_dir / "reporter_selftest_chart.png"
    figure, axes = plt.subplots(figsize=(5, 3))
    axes.bar(["East", "West", "North"], [40, 70, 40])
    axes.set_title("Revenue by region")
    axes.set_ylabel("Revenue")
    figure.tight_layout()
    figure.savefig(chart_path, dpi=80)
    plt.close(figure)

    # 11b: Build realistic records.
    before_issues = [
        Issue(
            issue_id="NULL-revenue",
            kind="missing",
            severity="high",
            columns=["revenue"],
            row_labels=[1, 2, 3],
            message="3 rows have a missing revenue",
        ),
        Issue(
            issue_id="DUP-exact",
            kind="duplicate",
            severity="medium",
            row_labels=[10, 11],
            message="2 exact duplicate rows",
        ),
    ]

    cleaning_log = [
        CleaningLogEntry(
            step=1,
            issue_id="DUP-exact",
            issue_kind="duplicate",
            action="keep_first",
            rows_before=1000,
            rows_affected=2,
            rows_after=998,
            message="Dropped 2 duplicate rows (kept first)",
        ),
        CleaningLogEntry(
            step=2,
            issue_id="NULL-revenue",
            issue_kind="missing",
            action="impute_median",
            columns=["revenue"],
            rows_before=998,
            rows_affected=3,
            rows_after=998,
            message="Filled 3 missing cells in revenue with median",
            user_note="median is safer for skewed revenue",
        ),
    ]

    result = AnalysisResult(
        ok=True,
        scalars={"total_revenue": 150.0, "row_count": 5},
        tables={
            "revenue_by_region": [
                {"region": "East", "revenue": 40.0},
                {"region": "West", "revenue": 70.0},
                {"region": "North", "revenue": 40.0},
            ]
        },
        figure_paths=[str(chart_path)],
    )

    qa_records = [
        QARecord(
            question="What is the total revenue by region?",
            answer=(
                "The total revenue is 150. East and North each contribute 40, "
                "and West contributes 70."
            ),
            code=(
                "grouped = df.groupby('region', as_index=False)['revenue'].sum()\n"
                "result = {'scalars': {'total_revenue': float(df['revenue'].sum())}, "
                "'tables': {'revenue_by_region': grouped.to_dict('records')}}"
            ),
            result=result,
        )
    ]

    data = ReportData(
        dataset_name="messy_sales_1000.csv",
        rows_before=1000,
        rows_after=985,
        column_count=8,
        before_issues=before_issues,
        cleaning_log=cleaning_log,
        qa_records=qa_records,
        after_issues=[],
        column_names=[
            "order_id",
            "order_date",
            "region",
            "revenue",
        ],
    )

    # 11c: Markdown content checks.
    markdown = build_markdown(data)
    assert "# Data Analysis Report: messy_sales_1000.csv" in markdown
    assert "## Dataset overview" in markdown
    assert "## Detected data issues (before cleaning)" in markdown
    assert "NULL-revenue" in markdown
    assert "Column names" in markdown
    assert "order_id" in markdown
    assert "Cleaning decisions applied" in markdown
    assert "impute_median" in markdown
    assert "No issues remain after cleaning." in markdown
    assert "What is the total revenue by region?" in markdown
    assert "total_revenue" in markdown
    assert "revenue_by_region" in markdown
    assert "Generated analysis code" in markdown
    assert "![reporter_selftest_chart.png]" in markdown

    # 11d: Write the Markdown file and the PDF.
    markdown_path = REPORTS_DIR / "reporter_selftest.md"
    pdf_path = REPORTS_DIR / "reporter_selftest.pdf"

    written_md = write_markdown(data, markdown_path)
    written_pdf = build_pdf(data, pdf_path)

    assert Path(written_md).exists(), "Markdown file was not written"
    assert Path(written_md).stat().st_size > 500, "Markdown file is too small"

    # The saved Markdown should link charts relative to outputs/reports.
    written_text = Path(written_md).read_text(encoding="utf-8")
    assert "../charts/reporter_selftest_chart.png" in written_text, (
        "Markdown chart links should be relative to the report folder"
    )

    pdf_file = Path(written_pdf)
    assert pdf_file.exists(), "PDF file was not written"
    assert pdf_file.stat().st_size > 2000, "PDF file is too small"

    # Every PDF starts with the same magic bytes.
    assert pdf_file.read_bytes()[:5] == b"%PDF-", "not a valid PDF header"

    print("markdown:", markdown_path.name)
    print("pdf     :", pdf_path.name)
    print("md size :", Path(written_md).stat().st_size, "bytes")
    print("pdf size:", pdf_file.stat().st_size, "bytes")

    # 11e: A report with no re-profile must say so, not claim success.
    no_after = ReportData(
        dataset_name="example",
        rows_before=10,
        rows_after=10,
        column_count=3,
        after_issues=None,
    )
    text = build_markdown(no_after)
    assert "No post-cleaning profile was recorded" in text
    assert "No questions were answered." in text

    # 11f: Escape a pipe so it cannot break a Markdown table.
    assert _md_text("a|b") == "a\\|b"

    # 11g: Clean up the artifacts created by this self-test.
    for path in (markdown_path, pdf_path, chart_path):
        try:
            Path(path).unlink()
        except OSError:
            pass

    print("\nreporter.py self-test passed")
