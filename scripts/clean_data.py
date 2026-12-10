"""Remove the raw WESAD download once processed Parquet files are available."""

import shutil
from pathlib import Path


DATA_DIR = Path(__file__).resolve().parents[1] / "data"
PROCESSED_FILES = (
    "chest.parquet",
    "wrist_acc.parquet",
    "wrist_bvp.parquet",
    "wrist_eda_temp.parquet",
)

missing = [
    name for name in PROCESSED_FILES if not (DATA_DIR / "processed" / name).is_file()
]
if missing:
    raise SystemExit(f"Processed files missing; keeping raw data: {', '.join(missing)}")

raw_data = DATA_DIR / "WESAD"
if raw_data.exists():
    shutil.rmtree(raw_data)
    print(f"Removed {raw_data}")
else:
    print(f"Raw data not found: {raw_data}")
