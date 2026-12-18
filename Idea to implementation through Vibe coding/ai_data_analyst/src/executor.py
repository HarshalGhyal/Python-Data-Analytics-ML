"""
executor.py
===========
TASK: Validate and run LLM-generated analysis code against a private copy of
the cleaned DataFrame, then return a structured AnalysisResult.

Contract for generated code:
    result = {
        "scalars": {"total_revenue": 123.45},
        "tables":  {"by_region": [{"region": "East", "revenue": 10.0}]},
    }
    save_chart(fig, "revenue_by_region")   # optional, Matplotlib only

Why a contract instead of reading stdout?
- Printed text is fragile and hard to validate.
- A dict can be checked, stored in session_state, and rendered in the report.
- If "result" is missing, we treat the run as a failure and let the LLM repair it.

SECURITY WARNING
----------------
AST validation is a guardrail, not a true sandbox. It blocks imports, file I/O,
dunder access, and common escape hatches, but a determined attacker can find
gaps. For this local, single-user app we accept that risk. If you ever run
untrusted code, move execution into a subprocess with a timeout and OS-level
restrictions.
"""

# TASK 1: Imports.
# Agg is a non-interactive backend, required for saving PNGs on a server.
import ast
import datetime
import json
import math
import re
import time
import traceback
import uuid
import warnings
from decimal import Decimal
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.schemas import AnalysisResult

# TASK 2: Fixed output folder for charts.
CHARTS_DIR = Path(__file__).resolve().parents[1] / "outputs" / "charts"


# TASK 3: Build the restricted builtins dictionary.
# The generated code receives these names and nothing else from Python.
SAFE_BUILTINS = {
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "dict": dict,
    "enumerate": enumerate,
    "float": float,
    "int": int,
    "isinstance": isinstance,
    "len": len,
    "list": list,
    "max": max,
    "min": min,
    "print": print,
    "range": range,
    "round": round,
    "set": set,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "zip": zip,
}

# Names that can reach files, the interpreter, or Python internals.
BLOCKED_NAMES = {
    "__builtins__",
    "__import__",
    "breakpoint",
    "classmethod",
    "compile",
    "delattr",
    "dir",
    "eval",
    "exec",
    "exit",
    "getattr",
    "globals",
    "hasattr",
    "help",
    "input",
    "locals",
    "memoryview",
    "object",
    "open",
    "property",
    "quit",
    "setattr",
    "staticmethod",
    "super",
    "type",
    "vars",
}

# Methods that read/write files, run processes, or save images outside our
# controlled save_chart() helper.
BLOCKED_ATTRIBUTES = {
    "HDFStore",
    "chdir",
    "execv",
    "fork",
    "fromfile",
    "get_handle",
    "imread",
    "imsave",
    "io",
    "load",
    "loadtxt",
    "makedirs",
    "memmap",
    "mkdir",
    "open",
    "popen",
    "read_clipboard",
    "read_csv",
    "read_excel",
    "read_feather",
    "read_fwf",
    "read_hdf",
    "read_html",
    "read_json",
    "read_orc",
    "read_parquet",
    "read_pickle",
    "read_sas",
    "read_spss",
    "read_sql",
    "read_stata",
    "read_table",
    "read_xml",
    "remove",
    "rmdir",
    "save",
    "savefig",
    "savetxt",
    "spawn",
    "system",
    "to_clipboard",
    "to_csv",
    "to_excel",
    "to_feather",
    "to_hdf",
    "to_json",
    "to_orc",
    "to_parquet",
    "to_pickle",
    "to_sql",
    "to_stata",
    "to_xml",
    "tofile",
    "unlink",
    "write",
    "writelines",
}

# Statement types that make code harder to audit or can hang the process.
BLOCKED_NODE_TYPES = (
    ast.AsyncFor,
    ast.AsyncFunctionDef,
    ast.AsyncWith,
    ast.Await,
    ast.ClassDef,
    ast.Delete,
    ast.FunctionDef,
    ast.Global,
    ast.Import,
    ast.ImportFrom,
    ast.Nonlocal,
    ast.Try,
    ast.While,
    ast.With,
    ast.Yield,
    ast.YieldFrom,
)

if hasattr(ast, "TryStar"):
    BLOCKED_NODE_TYPES = BLOCKED_NODE_TYPES + (ast.TryStar,)


# TASK 4: Strip Markdown fences if the model wrapped its code in ```python.
def strip_code_fences(code: str) -> str:
    text = code.strip()
    if not text.startswith("```"):
        return text

    lines = text.splitlines()
    if lines and lines[0].startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].strip() == "```":
        lines = lines[:-1]
    return "\n".join(lines)


# TASK 5: AST validation.
# It walks every node and collects human-readable violations. Deduplicating
# them keeps the repair prompt short.
def validate_code(code: str) -> list[str]:
    try:
        tree = ast.parse(code)
    except SyntaxError as error:
        return [f"SyntaxError on line {error.lineno}: {error.msg}"]

    violations: list[str] = []

    for node in ast.walk(tree):
        # Block statements that import, define functions/classes, loop forever,
        # or use context managers for files.
        if isinstance(node, BLOCKED_NODE_TYPES):
            violations.append(
                f"'{type(node).__name__}' statements are not allowed"
            )

        # Block dangerous bare names such as open(), eval(), and getattr().
        if isinstance(node, ast.Name):
            if node.id in BLOCKED_NAMES:
                violations.append(f"Name '{node.id}' is not allowed")
            if node.id.startswith("__") and node.id.endswith("__"):
                violations.append(f"Dunder name '{node.id}' is not allowed")

        # Block dangerous attributes such as df.to_csv(...) and df.__class__.
        if isinstance(node, ast.Attribute):
            if node.attr in BLOCKED_ATTRIBUTES:
                violations.append(f"Attribute '.{node.attr}' is not allowed")
            if node.attr.startswith("__") and node.attr.endswith("__"):
                violations.append(f"Dunder attribute '.{node.attr}' is not allowed")

    return list(dict.fromkeys(violations))


# TASK 6: Convert results into JSON-safe shapes before Pydantic sees them.
def _to_json_scalar(value):
    if value is pd.NaT or value is pd.NA:
        return None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, pd.Period):
        return str(value)
    if isinstance(value, (datetime.datetime, datetime.date)):
        return value.isoformat()
    if isinstance(value, Decimal):
        value = float(value)
    if isinstance(value, np.datetime64):
        return pd.Timestamp(value).isoformat()
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    raise ValueError(
        f"Unsupported scalar type {type(value).__name__}. "
        "Use a number, string, boolean, or None."
    )


def _normalise_scalars(raw) -> dict:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError("result['scalars'] must be a dictionary")

    output = {}
    for key, value in raw.items():
        if isinstance(value, (pd.Series, pd.DataFrame, np.ndarray, list, dict, set, tuple)):
            raise ValueError(
                f"Scalar '{key}' is a container. Put tabular data in result['tables']."
            )
        output[str(key)] = _to_json_scalar(value)
    return output


def _frame_to_records(frame: pd.DataFrame) -> list[dict]:
    """Convert a DataFrame to JSON-safe records, stringifying Periods/Intervals."""
    working = frame.copy()
    working.columns = [str(col) for col in working.columns]
    for col in working.columns:
        series = working[col]
        if isinstance(series.dtype, (pd.PeriodDtype, pd.IntervalDtype)):
            working[col] = series.astype(str)
        elif series.dtype == object:
            working[col] = series.map(
                lambda v: str(v) if isinstance(v, (pd.Period, pd.Interval)) else v
            )
    return json.loads(working.to_json(orient="records", date_format="iso"))


def _has_meaningful_index(obj: pd.Series | pd.DataFrame) -> bool:
    idx = obj.index
    if isinstance(idx, pd.MultiIndex):
        return True
    if idx.name is not None:
        return True
    if not isinstance(idx, pd.RangeIndex):
        return True
    return False


def _normalise_table(value):
    if isinstance(value, pd.DataFrame):
        frame = value
        if _has_meaningful_index(frame):
            try:
                frame = frame.reset_index()
            except ValueError:
                pass
        return _frame_to_records(frame)

    if isinstance(value, pd.Series):
        name = value.name if value.name is not None else "value"
        if _has_meaningful_index(value):
            try:
                frame = value.to_frame(name=name).reset_index()
            except ValueError:
                frame = value.to_frame(name=name)
        else:
            frame = value.to_frame(name=name)
        return _frame_to_records(frame)

    if isinstance(value, dict):
        if not value:
            return []
        has_sequence = any(
            isinstance(v, (list, tuple, pd.Series, np.ndarray, dict))
            for v in value.values()
        )
        frame = pd.DataFrame(value) if has_sequence else pd.DataFrame([value])
        return _frame_to_records(frame)

    if isinstance(value, list):
        if not value:
            return []
        if all(isinstance(row, dict) for row in value):
            return _frame_to_records(pd.DataFrame(value))
        if all(isinstance(row, (list, tuple)) for row in value):
            return _frame_to_records(pd.DataFrame(value))
        return [{"value": _to_json_scalar(row)} for row in value]

    raise ValueError(
        "Each table must be a DataFrame, Series, dict, or list of rows"
    )


def _normalise_tables(raw) -> dict:
    if raw is None:
        return {}

    # Tolerance for the model's most common contract slip: returning a list of
    # tables instead of a named dict. A list of row dicts is a single table,
    # so give it a default name. A list of tables (list of lists) is numbered.
    # This keeps a correct analysis from failing over naming.
    if isinstance(raw, list):
        if not raw:
            return {}
        if all(isinstance(row, dict) for row in raw):
            return {"table_1": _normalise_table(raw)}
        if all(isinstance(item, (list, dict)) for item in raw):
            return {
                f"table_{index}": _normalise_table(item)
                for index, item in enumerate(raw, start=1)
            }
        return {"table_1": _normalise_table(raw)}

    if not isinstance(raw, dict):
        raise ValueError("result['tables'] must be a dictionary")

    output = {}
    for name, value in raw.items():
        output[str(name)] = _normalise_table(value)
    return output


# TASK 7: The public entry point.
def run_analysis(code: str, working_df: pd.DataFrame) -> AnalysisResult:
    """
    Validate and execute one block of generated analysis code.

    The DataFrame is copied before execution, so generated code can drop or
    modify columns without changing the app's cleaned dataset.
    """
    if not isinstance(working_df, pd.DataFrame):
        raise TypeError("working_df must be a pandas DataFrame")

    started = time.perf_counter()

    def elapsed_ms() -> int:
        return int((time.perf_counter() - started) * 1000)

    clean_code = strip_code_fences(code)
    if not clean_code.strip():
        return AnalysisResult(
            ok=False,
            code=clean_code,
            error="No code to execute",
            duration_ms=elapsed_ms(),
        )

    violations = validate_code(clean_code)
    if violations:
        return AnalysisResult(
            ok=False,
            code=clean_code,
            error="Code rejected by the safety validator:\n- "
            + "\n- ".join(violations),
            duration_ms=elapsed_ms(),
        )

    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    saved_paths: list[str] = []

    # TASK 7a: The only approved way to save a chart.
    def save_chart(fig, name: str = "chart") -> str:
        if not hasattr(fig, "savefig"):
            raise ValueError(
                "save_chart expects a Matplotlib Figure, e.g. fig, ax = plt.subplots()"
            )

        safe_name = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(name)).strip("_")
        if not safe_name:
            safe_name = "chart"

        filename = f"{safe_name}_{uuid.uuid4().hex[:8]}.png"
        path = CHARTS_DIR / filename
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)

        stored_path = path.as_posix()
        saved_paths.append(stored_path)
        return stored_path

    # TASK 7b: Provide a private copy of the data and a small set of names.
    namespace = {
        "__builtins__": SAFE_BUILTINS,
        "df": working_df.copy(deep=True),
        "pd": pd,
        "np": np,
        "plt": plt,
        "save_chart": save_chart,
    }

    # TASK 7c: Execute. Any exception becomes a failed result, never a crash.
    plt.close("all")
    try:
        try:
            compiled = compile(clean_code, "<llm_generated>", "exec")
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message="FigureCanvasAgg is non-interactive.*",
                    category=UserWarning,
                )
                exec(compiled, namespace, namespace)
        except Exception:
            return AnalysisResult(
                ok=False,
                code=clean_code,
                figure_paths=saved_paths,
                error=traceback.format_exc(limit=8),
                duration_ms=elapsed_ms(),
            )

        # TASK 7d: Enforce the result contract.
        raw_result = namespace.get("result")
        if raw_result is None:
            return AnalysisResult(
                ok=False,
                code=clean_code,
                figure_paths=saved_paths,
                error=(
                    "Code ran but did not assign a 'result' dictionary. Expected: "
                    "result = {'scalars': {...}, 'tables': {...}}"
                ),
                duration_ms=elapsed_ms(),
            )

        if not isinstance(raw_result, dict):
            return AnalysisResult(
                ok=False,
                code=clean_code,
                figure_paths=saved_paths,
                error=f"'result' must be a dict, got {type(raw_result).__name__}",
                duration_ms=elapsed_ms(),
            )

        # TASK 7e: Normalize and validate the payload.
        try:
            scalars = _normalise_scalars(raw_result.get("scalars"))
            tables = _normalise_tables(raw_result.get("tables"))
        except Exception as error:
            return AnalysisResult(
                ok=False,
                code=clean_code,
                figure_paths=saved_paths,
                error=f"Invalid result payload: {error}",
                duration_ms=elapsed_ms(),
            )

        # Auto-capture open Matplotlib figures if code plotted without save_chart().
        if not saved_paths and plt.get_fignums():
            for idx, fig_num in enumerate(list(plt.get_fignums()), start=1):
                fig = plt.figure(fig_num)
                if fig.get_axes():
                    save_chart(fig, f"chart_{idx}")
    finally:
        plt.close("all")

    return AnalysisResult(
        ok=True,
        code=clean_code,
        scalars=scalars,
        tables=tables,
        figure_paths=saved_paths,
        duration_ms=elapsed_ms(),
    )


# TASK 8: Self-test. Run: python -m src.executor
if __name__ == "__main__":
    import sys

    # The project path contains Japanese characters. A redirected Windows
    # stdout defaults to cp1252 and would crash when printing the chart path.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    sample = pd.DataFrame(
        {
            "region": ["East", "West", "East", "North"],
            "revenue": [10.0, 20.0, 30.0, 40.0],
        }
    )

    good_code = """
totals = df.groupby("region", as_index=False)["revenue"].sum()

result = {
    "scalars": {"total_revenue": df["revenue"].sum(), "row_count": len(df)},
    "tables": {
        "revenue_by_region": totals.sort_values(
            "revenue", ascending=False
        ).to_dict("records")
    },
}

fig, ax = plt.subplots()
ax.bar(totals["region"], totals["revenue"])
ax.set_title("Revenue by region")
save_chart(fig, "revenue_by_region")
"""

    good = run_analysis(good_code, sample)
    assert good.ok, good.error
    assert good.scalars["total_revenue"] == 100.0
    assert sum(row["revenue"] for row in good.tables["revenue_by_region"]) == 100.0
    assert len(good.figure_paths) == 1

    chart_path = Path(good.figure_paths[0])
    assert chart_path.exists(), "chart PNG was not written"
    assert chart_path.stat().st_size > 0, "chart PNG is empty"

    print("good code ->")
    print("  scalars:", good.scalars)
    print("  tables: ", good.tables)
    print("  chart:  ", chart_path.name)

    # The input DataFrame must not be mutated by generated code.
    mutation_code = """
df.drop(columns=["revenue"], inplace=True)
result = {"scalars": {"columns_left": len(df.columns)}}
"""
    mutated = run_analysis(mutation_code, sample)
    assert mutated.ok, mutated.error
    assert "revenue" in sample.columns, "executor mutated the original DataFrame"

    # A DataFrame placed in tables should be converted to records.
    dataframe_table_code = """
result = {
    "scalars": {"rows": len(df)},
    "tables": {"regions": df[["region"]]},
}
"""
    dataframe_table = run_analysis(dataframe_table_code, sample)
    assert dataframe_table.ok, dataframe_table.error
    assert dataframe_table.tables["regions"][0] == {"region": "East"}

    # Missing result contract.
    missing_result = run_analysis("total = df['revenue'].sum()", sample)
    assert not missing_result.ok
    assert "did not assign a 'result'" in missing_result.error

    # Runtime error is captured, not raised.
    runtime_error = run_analysis(
        "result = {'scalars': {'x': 1 / 0}}", sample
    )
    assert not runtime_error.ok
    assert "ZeroDivisionError" in runtime_error.error

    # Dangerous code must be rejected before execution.
    dangerous_cases = {
        "import os": "Import",
        "x = df.__class__": "Dunder attribute",
        "df.to_csv('hack.csv')": "to_csv",
        "while True:\n    pass": "While",
        "def helper():\n    pass": "FunctionDef",
        "open('hack.txt', 'w')": "open",
    }
    for bad_code, expected in dangerous_cases.items():
        rejected = run_analysis(bad_code, sample)
        assert not rejected.ok, f"should reject: {bad_code!r}"
        assert expected in rejected.error, (
            f"expected {expected!r} in error for {bad_code!r}, got {rejected.error!r}"
        )
        print(f"rejected {bad_code!r} -> {rejected.error.splitlines()[1]}")

    # Remove the self-test chart so outputs/charts stays clean.
    try:
        chart_path.unlink()
    except OSError:
        pass

    print("executor.py self-test passed")
