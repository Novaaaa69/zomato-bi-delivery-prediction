"""Data ingestion and profiling utilities."""

from pathlib import Path
import json
import pandas as pd


DATASETS = [
    "cities", "customers", "restaurants", "menu", "delivery_partners",
    "promotions", "orders", "order_items", "payments", "customer_feedback",
    "weather", "traffic",
]


def load_raw_datasets(raw_dir: Path) -> dict[str, pd.DataFrame]:
    """Load all 12 raw CSV files and return a dictionary of dataframes."""
    frames = {}
    for name in DATASETS:
        path = raw_dir / f"{name}.csv"
        if not path.exists():
            raise FileNotFoundError(f"Missing required dataset: {path}")
        frames[name] = pd.read_csv(path)
    return frames


def profile_datasets(frames: dict[str, pd.DataFrame]) -> dict:
    """Return a JSON-serializable quality profile for all datasets."""
    profile = {}
    for name, frame in frames.items():
        profile[name] = {
            "rows": int(len(frame)),
            "columns": int(len(frame.columns)),
            "duplicate_rows": int(frame.duplicated().sum()),
            "missing_cells": int(frame.isna().sum().sum()),
            "missing_by_column": {
                column: int(count)
                for column, count in frame.isna().sum().items()
                if count > 0
            },
        }
    return profile


def save_profile(profile: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(profile, indent=2))