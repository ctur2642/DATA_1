"""Automated ingestion of the official OpenPowerlifting bulk CSV dataset."""

from __future__ import annotations

import zipfile
from pathlib import Path

import requests

from src.config import OPL_ZIP_PATH, OPL_ZIP_URL, RAW_DIR, ensure_directories


def download_openpowerlifting(force: bool = False) -> Path:
    """Download openpowerlifting-latest.zip and extract the main CSV file.

    Parameters
    ----------
    force:
        If True, re-download even if an extracted CSV already exists.

    Returns
    -------
    Path
        Path to the extracted OpenPowerlifting CSV file.
    """
    ensure_directories()

    existing_csvs = sorted(RAW_DIR.glob("openpowerlifting-*.csv"))
    if existing_csvs and not force:
        csv_path = existing_csvs[-1]
        print(f"[ingest] Using existing extracted CSV: {csv_path.name} ({csv_path.stat().st_size / 1e6:.1f} MB)")
        return csv_path

    if force or not OPL_ZIP_PATH.exists():
        print(f"[ingest] Downloading {OPL_ZIP_URL} ...")
        with requests.get(OPL_ZIP_URL, stream=True, timeout=120) as resp:
            resp.raise_for_status()
            total_bytes = int(resp.headers.get("content-length", 0))
            downloaded = 0
            with open(OPL_ZIP_PATH, "wb") as f:
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
                        downloaded += len(chunk)
            print(
                f"[ingest] Downloaded {downloaded / 1e6:.1f} MB"
                + (f" / {total_bytes / 1e6:.1f} MB" if total_bytes else "")
            )

    print(f"[ingest] Extracting CSV from {OPL_ZIP_PATH.name} ...")
    extracted_csv: Path | None = None
    with zipfile.ZipFile(OPL_ZIP_PATH, "r") as zf:
        csv_members = [m for m in zf.namelist() if m.endswith(".csv")]
        if not csv_members:
            raise FileNotFoundError("No CSV file found inside openpowerlifting-latest.zip")
        target_member = csv_members[0]
        target_name = Path(target_member).name
        extracted_csv = RAW_DIR / target_name
        with zf.open(target_member) as src, open(extracted_csv, "wb") as dst:
            while True:
                buf = src.read(4 * 1024 * 1024)
                if not buf:
                    break
                dst.write(buf)

    print(f"[ingest] Extracted: {extracted_csv.name} ({extracted_csv.stat().st_size / 1e6:.1f} MB)")
    return extracted_csv


if __name__ == "__main__":
    download_openpowerlifting()
