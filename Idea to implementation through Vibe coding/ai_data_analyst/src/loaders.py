"""
loaders.py
==========
TASK: Turn any supported source into ONE predictable pandas DataFrame.

Rules enforced here, so every later module can trust the data:
1. Column names are stripped strings. Empty names become "column_N".
   Duplicate names get _2, _3 suffixes.
2. Data is read as-is. We do NOT parse dates or fill nulls here.
   Those are cleaning decisions and must be logged later.
3. The index is always a fresh 0..n-1 RangeIndex, so Issue.row_labels are unique.
4. CSV placeholders such as "N/A" stay as literal text (keep_default_na=False).
   Otherwise pandas silently turns them into NaN before the profiler sees them.
"""

# TASK 1: Imports.
# BytesIO lets pandas read bytes that came from a file OR a Streamlit upload.
# charset_normalizer guesses an encoding when UTF-8 and cp932 both fail.
# SQLAlchemy gives us one interface for SQLite and MySQL.
from io import BytesIO
from pathlib import Path

import pandas as pd
from charset_normalizer import from_bytes
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.engine import URL, Engine

# TASK 2: Read bytes from a path, a Streamlit upload, or any file-like object.
# Reading bytes first means CSV and Excel share one input path.
# This is fine for small files (~1,000 rows). A multi-GB file would need streaming.
def _read_bytes(source) -> bytes:
    if isinstance(source, (str, Path)):
        return Path(source).read_bytes()

    # Streamlit's UploadedFile has getvalue(); a text file object has read().
    if hasattr(source, "getvalue"):
        return source.getvalue()
    if hasattr(source, "read"):
        if hasattr(source, "seek"):
            try:
                source.seek(0)
            except (OSError, ValueError):
                pass
        data = source.read()
        if isinstance(data, str):
            return data.encode("utf-8")
        return data

    raise TypeError("Source must be a path, bytes, or a file-like object")


# TASK 3: Pick an encoding without asking the user.
# Order matters: UTF-8 first (the modern default), then cp932 (Japanese Excel),
# then let charset-normalizer make a guess.
def detect_encoding(data: bytes) -> str:
    try:
        data.decode("utf-8-sig")
        return "utf-8-sig"
    except UnicodeDecodeError:
        pass

    try:
        data.decode("cp932")
        return "cp932"
    except UnicodeDecodeError:
        pass

    best = from_bytes(data).best()
    if best is not None and best.encoding:
        return best.encoding
    return "utf-8"


# TASK 4: Clean column names ONCE, at the entrance.
# Excel exports often contain " price " or two columns both called "total".
# Taking the first occurrence as "total" and the second as "total_2" keeps
# every later lookup (df["total"]) unambiguous.
def _clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    used_names = set()
    cleaned_names = []

    for position, original in enumerate(df.columns, start=1):
        name = str(original).strip()

        # pandas names unnamed CSV index columns "Unnamed: 0".
        if not name or name.lower().startswith("unnamed:"):
            name = f"column_{position}"

        base_name = name
        counter = 2
        while name in used_names:
            name = f"{base_name}_{counter}"
            counter += 1

        used_names.add(name)
        cleaned_names.append(name)

    df.columns = cleaned_names
    return df


# TASK 5: Apply the rules that must hold for every source.
def _finalize(df: pd.DataFrame) -> pd.DataFrame:
    df = _clean_columns(df)

    # Guarantee unique row labels. Without this, "drop row 7" is ambiguous
    # when a DataFrame has a duplicated index (common after concat / Excel).
    df = df.reset_index(drop=True)
    return df


# TASK 6: CSV loader.
def load_csv(source, encoding: str | None = None) -> pd.DataFrame:
    """
    Read a CSV from a path or upload.

    encoding: pass "cp932" to force an encoding, or leave None to auto-detect.
    """
    raw = _read_bytes(source)
    if not raw.strip():
        raise ValueError("The CSV file is empty")

    chosen_encoding = encoding or detect_encoding(raw)

    # keep_default_na=False stops pandas from eating "N/A", "NA", "null", etc.
    # na_values=[""] still turns truly empty fields into NaN.
    df = pd.read_csv(
        BytesIO(raw),
        encoding=chosen_encoding,
        keep_default_na=False,
        na_values=[""],
    )
    return _finalize(df)


# TASK 7: Choose the Excel engine from the file extension.
# openpyxl reads .xlsx/.xlsm. xlrd 2.x reads ONLY old .xls files.
def _excel_engine(source, filename: str | None = None) -> str:
    name = filename or getattr(source, "name", None) or str(source)
    suffix = Path(name).suffix.lower()

    if suffix in {".xlsx", ".xlsm"}:
        return "openpyxl"
    if suffix == ".xls":
        return "xlrd"

    raise ValueError(
        f"Unsupported Excel extension '{suffix}'. Use .xlsx, .xlsm, or .xls."
    )


# TASK 8: List sheets so the UI can offer a choice.
def list_excel_sheets(source, filename: str | None = None) -> list[str]:
    raw = _read_bytes(source)
    engine = _excel_engine(source, filename)
    with pd.ExcelFile(BytesIO(raw), engine=engine) as workbook:
        return list(workbook.sheet_names)


# TASK 9: Excel loader.
def load_excel(
    source,
    sheet_name: int | str = 0,
    filename: str | None = None,
) -> pd.DataFrame:
    """
    Read one sheet. filename is required when source is a BytesIO/upload,
    because pandas cannot guess .xls vs .xlsx from raw bytes.
    """
    raw = _read_bytes(source)
    engine = _excel_engine(source, filename)

    df = pd.read_excel(
        BytesIO(raw),
        engine=engine,
        sheet_name=sheet_name,
        keep_default_na=False,
        na_values=[""],
    )

    # sheet_name=None makes pandas return a dict of all sheets.
    # We enforce one DataFrame per call so the rest of the app stays simple.
    if not isinstance(df, pd.DataFrame):
        raise ValueError("sheet_name=None returns multiple sheets; pick one sheet")

    return _finalize(df)


# TASK 10: Load a table through SQLAlchemy.
# The table name is checked against the real table list first.
# This is a whitelist, not string concatenation, so a malicious table name
# cannot inject SQL.
def _load_sql_table(engine: Engine, table: str) -> pd.DataFrame:
    available = inspect(engine).get_table_names()
    if table not in available:
        raise ValueError(f"Table '{table}' not found. Available tables: {available}")

    df = pd.read_sql_table(table, con=engine)
    return _finalize(df)


# TASK 11: SQLite helpers.
def _sqlite_engine(db_path) -> Engine:
    raw = str(db_path).strip() if db_path is not None else ""
    if not raw:
        raise FileNotFoundError("SQLite database path is empty")
    path = Path(raw).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"SQLite database not found: {path}")

    # as_posix() turns C:\folder\db.sqlite into C:/folder/db.sqlite,
    # which is the form SQLAlchemy expects on Windows.
    return create_engine(f"sqlite:///{path.as_posix()}")


def list_sqlite_tables(db_path) -> list[str]:
    engine = _sqlite_engine(db_path)
    try:
        with engine.connect() as connection:
            result = connection.execute(
                text(
                    "SELECT name FROM sqlite_master "
                    "WHERE type = 'table' ORDER BY name"
                )
            )
            return [row[0] for row in result.fetchall()]
    finally:
        engine.dispose()


def load_sqlite(db_path, table: str) -> pd.DataFrame:
    engine = _sqlite_engine(db_path)
    try:
        return _load_sql_table(engine, table)
    finally:
        engine.dispose()


# TASK 12: MySQL helpers.
# URL.create handles special characters in passwords. A hand-built string like
# "mysql://user:p@ss@host/db" breaks when the password contains @ or :.
def build_mysql_engine(
    host: str,
    port: int | str,
    user: str,
    password: str,
    database: str,
) -> Engine:
    url = URL.create(
        "mysql+mysqlconnector",
        username=user,
        password=password,
        host=host,
        port=int(port),
        database=database,
    )
    return create_engine(url)


def list_mysql_tables(
    host: str,
    port: int | str,
    user: str,
    password: str,
    database: str,
) -> list[str]:
    engine = build_mysql_engine(host, port, user, password, database)
    try:
        return inspect(engine).get_table_names()
    finally:
        engine.dispose()


def load_mysql(
    host: str,
    port: int | str,
    user: str,
    password: str,
    database: str,
    table: str,
) -> pd.DataFrame:
    engine = build_mysql_engine(host, port, user, password, database)
    try:
        return _load_sql_table(engine, table)
    finally:
        engine.dispose()


# TASK 13: Self-test. Run `python -m src.loaders` from the project root.
if __name__ == "__main__":
    sample_path = (
        Path(__file__).resolve().parents[1]
        / "sample_data"
        / "messy_sales_1000.csv"
    )

    frame = load_csv(sample_path)

    print("shape:", frame.shape)
    print("index starts at 0:", frame.index[0], "ends at:", frame.index[-1])
    print("duplicate index labels:", int(frame.index.duplicated().sum()))
    print("\nnulls in the placeholder columns (should be the REAL nulls only):")
    print(frame[["region", "category", "payment_method"]].isna().sum().to_string())
    print("\nplaceholder strings still visible:")
    for column in ["region", "category", "payment_method"]:
        for token in ["N/A", "?"]:
            amount = int((frame[column] == token).sum())
            if amount:
                print(f"  {column}: {token!r} -> {amount}")
