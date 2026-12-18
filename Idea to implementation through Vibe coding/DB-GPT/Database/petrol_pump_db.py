import sqlite3

DB_NAME = "petrol_pump.db"


def create_database(db_path: str = DB_NAME) -> None:
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    # Enforce foreign key constraints in SQLite
    cursor.execute("PRAGMA foreign_keys = ON;")

    cursor.executescript(
        """
        DROP TABLE IF EXISTS fuel_transactions;
        DROP TABLE IF EXISTS station_logs;
        DROP TABLE IF EXISTS nozzles;
        DROP TABLE IF EXISTS fuel_products;

        CREATE TABLE fuel_products (
            product_id INTEGER PRIMARY KEY AUTOINCREMENT,
            fuel_name TEXT NOT NULL UNIQUE,
            unit TEXT NOT NULL DEFAULT 'Litre',
            price_per_unit REAL NOT NULL CHECK (price_per_unit > 0),
            tank_capacity_liters REAL NOT NULL CHECK (tank_capacity_liters > 0),
            current_stock_liters REAL NOT NULL CHECK (current_stock_liters >= 0)
        );

        CREATE TABLE nozzles (
            nozzle_id INTEGER PRIMARY KEY AUTOINCREMENT,
            nozzle_code TEXT NOT NULL UNIQUE,
            product_id INTEGER NOT NULL,
            island_number INTEGER NOT NULL CHECK (island_number > 0),
            status TEXT NOT NULL DEFAULT 'ACTIVE' CHECK (status IN ('ACTIVE', 'MAINTENANCE', 'OFFLINE')),
            FOREIGN KEY (product_id) REFERENCES fuel_products (product_id)
        );

        CREATE TABLE fuel_transactions (
            txn_id INTEGER PRIMARY KEY AUTOINCREMENT,
            txn_timestamp TEXT NOT NULL,
            nozzle_id INTEGER NOT NULL,
            product_id INTEGER NOT NULL,
            quantity REAL NOT NULL CHECK (quantity > 0),
            rate_per_unit REAL NOT NULL CHECK (rate_per_unit > 0),
            total_amount REAL NOT NULL CHECK (total_amount > 0),
            payment_mode TEXT NOT NULL CHECK (payment_mode IN ('UPI', 'CASH', 'CARD', 'FLEET')),
            vehicle_number TEXT,
            FOREIGN KEY (nozzle_id) REFERENCES nozzles (nozzle_id),
            FOREIGN KEY (product_id) REFERENCES fuel_products (product_id)
        );

        CREATE TABLE station_logs (
            log_id INTEGER PRIMARY KEY AUTOINCREMENT,
            log_date TEXT NOT NULL,
            category TEXT NOT NULL CHECK (category IN ('STOCK', 'MAINTENANCE', 'COMPLAINT', 'INSPECTION')),
            severity TEXT NOT NULL DEFAULT 'LOW' CHECK (severity IN ('LOW', 'MEDIUM', 'HIGH')),
            notes TEXT NOT NULL
        );
        """
    )

    products = [
        ("Petrol (MS)", "Litre", 104.25, 25000.0, 14820.5),
        ("Diesel (HSD)", "Litre", 90.80, 30000.0, 19350.0),
        ("CNG", "Kg", 76.50, 8000.0, 4120.0),
    ]
    cursor.executemany(
        """
        INSERT INTO fuel_products (fuel_name, unit, price_per_unit, tank_capacity_liters, current_stock_liters)
        VALUES (?, ?, ?, ?, ?);
        """,
        products,
    )

    nozzles = [
        ("NZ-P1", 1, 1, "ACTIVE"),
        ("NZ-P2", 1, 1, "ACTIVE"),
        ("NZ-D1", 2, 2, "ACTIVE"),
        ("NZ-D2", 2, 2, "MAINTENANCE"),
        ("NZ-C1", 3, 3, "ACTIVE"),
    ]
    cursor.executemany(
        """
        INSERT INTO nozzles (nozzle_code, product_id, island_number, status)
        VALUES (?, ?, ?, ?);
        """,
        nozzles,
    )

    transactions = [
        ("2026-12-03 08:15:00", 1, 1, 10.0, 104.25, 1042.50, "UPI", "MH12AB1234"),
        ("2026-12-03 08:42:00", 3, 2, 45.0, 90.80, 4086.00, "FLEET", "MH28CD5678"),
        ("2026-12-03 09:10:00", 2, 1, 5.0, 104.25, 521.25, "CASH", "MH14EF9012"),
        ("2026-12-03 09:35:00", 5, 3, 8.0, 76.50, 612.00, "UPI", "MH12GH3456"),
        ("2026-12-03 10:05:00", 1, 1, 15.0, 104.25, 1563.75, "CARD", "MH20IJ7890"),
        ("2026-12-03 10:28:00", 3, 2, 60.0, 90.80, 5448.00, "UPI", "MH09KL2345"),
    ]
    cursor.executemany(
        """
        INSERT INTO fuel_transactions (
            txn_timestamp, nozzle_id, product_id, quantity, rate_per_unit, total_amount, payment_mode, vehicle_number
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?);
        """,
        transactions,
    )

    logs = [
        (
            "2026-12-01",
            "MAINTENANCE",
            "HIGH",
            "Nozzle NZ-D2 flow meter showed slow reading during morning shift; tagged for technician calibration.",
        ),
        (
            "2026-12-02",
            "STOCK",
            "LOW",
            "Received diesel tanker refill; dip-rod measurement matched invoice within tolerance and tank stock updated.",
        ),
        (
            "2026-12-02",
            "COMPLAINT",
            "MEDIUM",
            "Customer reported UPI receipt delay during peak morning rush; bank settlement succeeded after 3 minutes.",
        ),
        (
            "2026-12-03",
            "INSPECTION",
            "LOW",
            "Daily safety check completed: fire extinguishers pressure green, earthing resistance normal, spill kit stocked.",
        ),
    ]
    cursor.executemany(
        """
        INSERT INTO station_logs (log_date, category, severity, notes)
        VALUES (?, ?, ?, ?);
        """,
        logs,
    )

    conn.commit()

    print("Database created:", db_path)
    for table in ["fuel_products", "nozzles", "fuel_transactions", "station_logs"]:
        count = cursor.execute(f"SELECT COUNT(*) FROM {table};").fetchone()[0]
        print(f"  - {table}: {count} rows")

    conn.close()


if __name__ == "__main__":
    create_database()