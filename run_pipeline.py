"""One-command reproducible end-to-end ML pipeline runner for the OpenPowerlifting project."""

from __future__ import annotations

import argparse

from src.build_db import build_database
from src.ingest import download_openpowerlifting
from src.plot_figures import generate_all_figures
from src.train_models import train_and_evaluate


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the full OpenPowerlifting SQL + ML pipeline.")
    parser.add_argument("--force-download", action="store_true", help="Re-download openpowerlifting-latest.zip")
    parser.add_argument("--skip-db", action="store_true", help="Skip DuckDB rebuild if database already exists")
    args = parser.parse_args()

    print("=== Step 1/4: Ingesting OpenPowerlifting Bulk Data ===")
    download_openpowerlifting(force=args.force_download)

    if not args.skip_db:
        print("\n=== Step 2/4: Building DuckDB Warehouse & Leakage-Free SQL Feature Table ===")
        build_database()

    print("\n=== Step 3/4: Training, Calibrating & Explaining 3rd-Attempt Risk ML Models ===")
    train_and_evaluate()

    print("\n=== Step 4/4: Generating Publication-Grade ML Figures ===")
    generate_all_figures()

    print("\nPipeline complete! All tables, metrics, models, and figures saved to outputs/.")


if __name__ == "__main__":
    main()
