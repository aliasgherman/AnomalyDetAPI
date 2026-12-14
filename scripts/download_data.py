"""Download the test datasets from Hugging Face.

Dataset: https://huggingface.co/datasets/pryshlyak/seasonal_time_series_for_anomaly_detection
Artificially generated 5-minute-interval timeseries (Jan-Mar 2024) with known
anomalies in specific files. Ground-truth anomaly windows were verified
empirically against the data (see GROUND_TRUTH below).

Run:  uv run python scripts/download_data.py
"""
from __future__ import annotations

import urllib.request
from pathlib import Path

HF_BASE = (
    "https://huggingface.co/datasets/"
    "pryshlyak/seasonal_time_series_for_anomaly_detection/resolve/main/"
)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

FILES = [
    "art_monday_collective_anomaly_down.csv",
    "art_wednesday_collective_anomaly_up.csv",
    "art_saturday_point_anomaly.csv",
    "art_anomaly_week.csv",
    "art_normal_week.csv",
]

# Ground truth verified empirically (see project notes):
#  - monday_collective_anomaly_down: sustained drop block on 2024-03-11
#  - wednesday_collective_anomaly_up: sustained spike block around 2024-03-13
#  - saturday_point_anomaly / anomaly_week: single point spike 2024-03-16 12:00
GROUND_TRUTH = {
    "art_monday_collective_anomaly_down.csv": [
        ("2024-03-11 09:00:00", "2024-03-11 18:50:00"),
    ],
    "art_wednesday_collective_anomaly_up.csv": [
        ("2024-03-13 09:00:00", "2024-03-13 18:00:00"),
    ],
    "art_saturday_point_anomaly.csv": [
        ("2024-03-16 11:55:00", "2024-03-16 12:05:00"),
    ],
    "art_anomaly_week.csv": [
        ("2024-03-16 11:55:00", "2024-03-16 12:05:00"),
    ],
    "art_normal_week.csv": [],
}


def download() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        dest = DATA_DIR / name
        if dest.exists() and dest.stat().st_size > 0:
            print(f"skip (exists): {dest.name}")
            continue
        url = HF_BASE + name
        print(f"downloading {name} ...")
        urllib.request.urlretrieve(url, dest)
        print(f"  -> {dest} ({dest.stat().st_size} bytes)")


if __name__ == "__main__":
    download()