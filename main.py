"""Run the complete Zomato analytics pipeline."""

from pathlib import Path
import json
import sys

PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_DIR / "src"))

from ingest import load_raw_datasets, profile_datasets, save_profile
from clean import clean_datasets, save_cleaned
from features import build_analytical_base, save_analytical_base, summarize_data_quality
from eda import generate_eda
from model_delivery import train_delivery_model
from model_churn import train_churn_model


def main() -> None:
    raw_dir = PROJECT_DIR / "data" / "raw"
    cleaned_dir = PROJECT_DIR / "data" / "cleaned"
    raw = load_raw_datasets(raw_dir)
    raw_profile = profile_datasets(raw)
    save_profile(raw_profile, PROJECT_DIR / "reports" / "raw_data_quality.json")

    cleaned = clean_datasets(raw)
    save_cleaned(cleaned, cleaned_dir)
    cleaned_profile = profile_datasets(cleaned)
    save_profile(cleaned_profile, PROJECT_DIR / "reports" / "cleaned_data_quality.json")

    base = build_analytical_base(cleaned_dir)
    save_analytical_base(base, cleaned_dir)
    data_quality_summary = summarize_data_quality(base)
    (PROJECT_DIR / "reports" / "data_quality_summary.json").write_text(
        json.dumps(data_quality_summary, indent=2)
    )
    eda_summary = generate_eda(base, PROJECT_DIR)
    delivery_summary = train_delivery_model(base, PROJECT_DIR)
    churn_summary = train_churn_model(cleaned_dir, PROJECT_DIR)

    summary = {
        "raw_profile": raw_profile,
        "cleaned_profile": cleaned_profile,
        "data_quality": data_quality_summary,
        "eda": eda_summary,
        "delivery": delivery_summary,
        "churn": churn_summary,
    }
    (PROJECT_DIR / "reports" / "pipeline_summary.json").write_text(
        json.dumps(summary, indent=2)
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
