"""
generate_sample_data.py
=======================
TASK: Build a realistic messy sales file WITH A KNOWN NUMBER OF DEFECTS.

Why a script instead of a hand-made CSV?
- A fixed seed means every run produces exactly the same 1,000 rows.
- The script also writes a "truth" file: the exact defect counts and row labels.
  Without that file, tests would compare the profiler against guesses.

Run from the project root:
    python sample_data/generate_sample_data.py

Outputs (both next to this script):
    messy_sales_1000.csv
    messy_sales_1000.truth.json
"""

# TASK 1: Imports and constants.
# Path is built from this file's location so the script works from any folder.
import json
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42                 # change this to get a different but reproducible dataset
N_ROWS = 1000
START_DATE = pd.Timestamp("2025-01-01")
TODAY = pd.Timestamp.today().normalize()

HERE = Path(__file__).resolve().parent
CSV_PATH = HERE / "messy_sales_1000.csv"
TRUTH_PATH = HERE / "messy_sales_1000.truth.json"

# Product -> category mapping keeps the two columns consistent before corruption.
PRODUCT_CATEGORY = {
    "Laptop": "Electronics",
    "Monitor": "Electronics",
    "Headphones": "Electronics",
    "Desk Chair": "Furniture",
    "Standing Desk": "Furniture",
    "Bookshelf": "Furniture",
    "Coffee Maker": "Kitchen",
    "Blender": "Kitchen",
    "Notebook": "Stationery",
    "Pen Set": "Stationery",
}
REGIONS = ["East", "West", "North", "South"]
PAYMENTS = ["Credit Card", "PayPal", "Bank Transfer", "Cash"]

# TASK 2: A small helper that picks unused row numbers.
# The same column must not receive two different defects on the same row,
# otherwise the truth counts overlap and the test expectations get confusing.
def pick_rows(rng, count, already_used):
    available = [row for row in range(N_ROWS) if row not in already_used]
    chosen = rng.choice(available, size=count, replace=False)
    labels = [int(row) for row in chosen]
    already_used.update(labels)
    return labels


# TASK 3: Create the clean base table (1,000 rows, no defects yet).
rng = np.random.default_rng(SEED)

products = rng.choice(list(PRODUCT_CATEGORY.keys()), size=N_ROWS)
order_dates = [
    (START_DATE + pd.Timedelta(days=int(offset))).strftime("%Y-%m-%d")
    for offset in rng.integers(0, 546, size=N_ROWS)
]

df = pd.DataFrame(
    {
        "order_id": np.arange(100_001, 100_001 + N_ROWS),
        "order_date": order_dates,
        "customer_id": [f"CUST-{n:04d}" for n in rng.integers(1, 301, size=N_ROWS)],
        "region": rng.choice(REGIONS, size=N_ROWS),
        "product": products,
        "category": [PRODUCT_CATEGORY[item] for item in products],
        "quantity": rng.integers(1, 11, size=N_ROWS),
        "unit_price": np.round(rng.uniform(5.0, 500.0, size=N_ROWS), 2),
        "discount_pct": rng.choice(
            [0.0, 0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3], size=N_ROWS
        ),
        "payment_method": rng.choice(PAYMENTS, size=N_ROWS),
    }
)

# TASK 4: Track which rows already have a defect, column by column.
taken = {column: set() for column in df.columns}

# TASK 5: Inject missing values (real NaN values).
missing_plan = {
    "customer_id": 6,
    "quantity": 8,
    "unit_price": 7,
    "region": 10,
    "category": 12,
    "payment_method": 5,
}
for column, count in missing_plan.items():
    rows = pick_rows(rng, count, taken[column])
    df.loc[rows, column] = np.nan

# TASK 6: Inject placeholder strings. These are NOT nulls in the file.
# Common beginner trap: pandas treats "N/A" as missing by default when reading,
# so the placeholder silently disappears before the profiler can see it.
placeholder_plan = {
    "region": ("N/A", 6),
    "category": ("N/A", 5),
    "payment_method": ("?", 4),
}
for column, (token, count) in placeholder_plan.items():
    rows = pick_rows(rng, count, taken[column])
    df.loc[rows, column] = token

# TASK 7: Inject impossible numeric values.
rows = pick_rows(rng, 6, taken["quantity"])
df.loc[rows, "quantity"] = -rng.integers(1, 6, size=6)

rows = pick_rows(rng, 5, taken["unit_price"])
df.loc[rows, "unit_price"] = -np.round(rng.uniform(5.0, 200.0, size=5), 2)

rows = pick_rows(rng, 3, taken["quantity"])
df.loc[rows, "quantity"] = 9999          # extreme outlier, not negative

# TASK 8: Inject bad dates. Dates are stored as text, exactly like a raw CSV.
rows = pick_rows(rng, 4, taken["order_date"])
future_dates = [
    (TODAY + pd.Timedelta(days=int(offset))).strftime("%Y-%m-%d")
    for offset in rng.integers(200, 401, size=4)
]
df.loc[rows, "order_date"] = future_dates

rows = pick_rows(rng, 3, taken["order_date"])
df.loc[rows, "order_date"] = ["not-a-date", "2026-02-30", "13/45/2026"]

# TASK 9: Compute revenue from the current values.
# Because quantity and price were already corrupted, some revenue values become
# negative or missing automatically. That is realistic: one bad column poisons
# every derived column that depends on it.
df["revenue"] = (
    df["quantity"] * df["unit_price"] * (1.0 - df["discount_pct"])
).round(2)

taken["revenue"] = set()   # this column did not exist when `taken` was created
rows = pick_rows(rng, 9, taken["revenue"])
df.loc[rows, "revenue"] = np.nan

# TASK 10: Inject primary-key duplicates.
# Same order_id on a different row, with different other values.
# This is NOT the same problem as an exact duplicate row.
key_sources = pick_rows(rng, 8, set())
key_targets = pick_rows(rng, 8, set(key_sources))
df.loc[key_targets, "order_id"] = df.loc[key_sources, "order_id"].to_numpy()

# TASK 11: Inject exact duplicate rows (every column identical).
# Copy complete source rows onto target rows.
exact_sources = pick_rows(rng, 8, set())
exact_targets = pick_rows(rng, 8, set(exact_sources))
for source, target in zip(exact_sources, exact_targets):
    df.iloc[target] = df.iloc[source].to_numpy()

# TASK 12: Compute the ground truth from the FINAL table.
# We measure what is actually there, instead of trusting the injection plan.
# Later steps may have overlapped (for example, a copied row also copies a bad
# order_id), and the tests must match reality.
parsed_dates = pd.to_datetime(df["order_date"], errors="coerce")

placeholder_counts = {}
for column in ["region", "category", "payment_method"]:
    counts = {}
    for token in ["N/A", "?"]:
        amount = int((df[column] == token).sum())
        if amount > 0:
            counts[token] = amount
    placeholder_counts[column] = counts

truth = {
    "generated_on": TODAY.strftime("%Y-%m-%d"),
    "seed": SEED,
    "n_rows": int(len(df)),
    "columns": list(df.columns),
    "null_counts": {column: int(value) for column, value in df.isna().sum().items()},
    "placeholder_counts": placeholder_counts,
    "exact_duplicate_rows": int(df.duplicated(keep="first").sum()),
    "key_duplicate_rows": int(df.duplicated(subset=["order_id"], keep="first").sum()),
    "negative_quantity_rows": df.index[df["quantity"] < 0].tolist(),
    "negative_price_rows": df.index[df["unit_price"] < 0].tolist(),
    "quantity_outlier_rows": df.index[df["quantity"] == 9999].tolist(),
    "future_date_rows": df.index[parsed_dates > TODAY].tolist(),
    "invalid_date_rows": df.index[parsed_dates.isna()].tolist(),
}

# TASK 13: Save the CSV and the truth file.
df.to_csv(CSV_PATH, index=False, encoding="utf-8")
TRUTH_PATH.write_text(json.dumps(truth, indent=2), encoding="utf-8")

# TASK 14: Print a short summary so the run is visible.
print(f"Wrote {len(df)} rows and {len(df.columns)} columns to {CSV_PATH.name}")
print(f"Wrote ground truth to {TRUTH_PATH.name}")
print(f"Nulls:              {sum(truth['null_counts'].values())}")
print(f"Placeholders:       {sum(sum(c.values()) for c in placeholder_counts.values())}")
print(f"Exact duplicates:   {truth['exact_duplicate_rows']}")
print(f"Key duplicates:     {truth['key_duplicate_rows']}")
print(f"Negative quantity:  {len(truth['negative_quantity_rows'])}")
print(f"Negative price:     {len(truth['negative_price_rows'])}")
print(f"Quantity outliers:  {len(truth['quantity_outlier_rows'])}")
print(f"Future dates:       {len(truth['future_date_rows'])}")
print(f"Invalid dates:      {len(truth['invalid_date_rows'])}")
