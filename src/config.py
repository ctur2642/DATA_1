"""Central configuration and path constants for the OpenPowerlifting project."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
SQL_DIR = PROJECT_ROOT / "sql"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
METRICS_DIR = OUTPUTS_DIR / "metrics"
TABLES_DIR = OUTPUTS_DIR / "tables"
MODELS_DIR = OUTPUTS_DIR / "models"

OPL_ZIP_URL = "https://openpowerlifting.gitlab.io/opl-csv/files/openpowerlifting-latest.zip"
OPL_ZIP_PATH = RAW_DIR / "openpowerlifting-latest.zip"
DB_PATH = PROCESSED_DIR / "openpowerlifting.duckdb"

# Chronological split boundaries (leakage-free temporal validation)
TRAIN_START_YEAR = 2010
TRAIN_END_YEAR = 2022
VAL_YEAR = 2023
TEST_START_YEAR = 2024

RANDOM_STATE = 42


def ensure_directories() -> None:
    """Create all required project directories if they do not exist."""
    for d in [RAW_DIR, PROCESSED_DIR, FIGURES_DIR, METRICS_DIR, TABLES_DIR, MODELS_DIR]:
        d.mkdir(parents=True, exist_ok=True)
