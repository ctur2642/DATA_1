"""Build the DuckDB relational database, analytical views, and leakage-free ML feature table."""

from __future__ import annotations

import time
from pathlib import Path

import duckdb

from src.config import DB_PATH, RAW_DIR, SQL_DIR, ensure_directories


def _find_latest_raw_csv() -> Path:
    csvs = sorted(RAW_DIR.glob("openpowerlifting-*.csv"))
    if not csvs:
        raise FileNotFoundError(
            f"No extracted openpowerlifting-*.csv found in {RAW_DIR}. Run `python -m src.ingest` first."
        )
    return csvs[-1]


def build_database() -> Path:
    """Execute SQL scripts 01 -> 02 -> 03 to construct the DuckDB warehouse."""
    ensure_directories()
    csv_path = _find_latest_raw_csv()
    csv_sql_path = csv_path.as_posix()

    if DB_PATH.exists():
        DB_PATH.unlink()

    print(f"[build_db] Creating DuckDB warehouse at {DB_PATH.name} from {csv_path.name} ...")
    con = duckdb.connect(str(DB_PATH))

    try:
        for sql_file in ["01_build_schema.sql", "02_ml_feature_table.sql"]:
            t0 = time.perf_counter()
            sql_text = (SQL_DIR / sql_file).read_text(encoding="utf-8")
            sql_text = sql_text.replace("__CSV_PATH__", csv_sql_path)
            con.execute(sql_text)
            elapsed = time.perf_counter() - t0
            print(f"[build_db] Executed {sql_file} in {elapsed:.1f}s")

        # Summary verification
        counts = con.execute(
            """
            SELECT
                (SELECT COUNT(*) FROM dim_meets) AS n_meets,
                (SELECT COUNT(*) FROM fact_entries) AS n_entries,
                (SELECT COUNT(*) FROM fact_entries WHERE is_australia) AS n_au_entries,
                (SELECT COUNT(*) FROM ml_third_attempts) AS n_ml_attempts,
                (SELECT COUNT(*) FROM ml_third_attempts WHERE is_australia) AS n_au_ml_attempts
            """
        ).fetchdf()
        print("\n[build_db] Warehouse Summary:")
        print(counts.to_string(index=False))

        split_counts = con.execute(
            """
            SELECT
                CASE
                    WHEN meet_year BETWEEN 2010 AND 2022 THEN 'Train (2010-2022)'
                    WHEN meet_year = 2023 THEN 'Val (2023)'
                    WHEN meet_year >= 2024 THEN 'Test (2024-2026)'
                END AS split,
                COUNT(*) AS rows,
                ROUND(AVG(target_made) * 100, 2) AS make_rate_pct
            FROM ml_third_attempts
            GROUP BY 1
            ORDER BY 1
            """
        ).fetchdf()
        print("\n[build_db] Chronological ML Split Summary:")
        print(split_counts.to_string(index=False))
    finally:
        con.close()

    print(f"\n[build_db] Done! Database size: {DB_PATH.stat().st_size / 1e6:.1f} MB")
    return DB_PATH


if __name__ == "__main__":
    build_database()
