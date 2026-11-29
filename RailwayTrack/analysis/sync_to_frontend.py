"""
Sync script for RailwayTrack_EDA
Copies generated JSON files, Matplotlib/Seaborn charts, and selected sample
image thumbnails from analysis/results/ and dataset/ into frontend/public/
without modifying the original dataset.
"""

import json
import shutil
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "dataset"
RESULTS_DIR = Path(__file__).resolve().parent / "results"
CHARTS_SRC_DIR = RESULTS_DIR / "charts"

FRONTEND_PUBLIC_DIR = BASE_DIR / "frontend" / "public"
CHARTS_DEST_DIR = FRONTEND_PUBLIC_DIR / "eda_charts"
SAMPLES_DEST_DIR = FRONTEND_PUBLIC_DIR / "samples"


def sync_assets() -> None:
    FRONTEND_PUBLIC_DIR.mkdir(parents=True, exist_ok=True)
    CHARTS_DEST_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Copy generated JSON files from analysis/results/
    json_files = ["dataset_info.json", "eda_summary.json", "eda_observations.json"]
    for name in json_files:
        src = RESULTS_DIR / name
        if not src.exists():
            raise FileNotFoundError(f"Missing expected JSON file: {src}")
        shutil.copy2(src, FRONTEND_PUBLIC_DIR / name)

    # 2. Copy generated EDA charts from analysis/results/charts/
    for old_chart in CHARTS_DEST_DIR.glob("*.png"):
        old_chart.unlink()
    copied_charts = 0
    for chart_path in sorted(CHARTS_SRC_DIR.glob("*.png")):
        shutil.copy2(chart_path, CHARTS_DEST_DIR / chart_path.name)
        copied_charts += 1

    # 3. Copy selected sample image thumbnails referenced in eda_summary.json
    with open(RESULTS_DIR / "eda_summary.json", "r", encoding="utf-8") as f:
        summary = json.load(f)

    def_dir = SAMPLES_DEST_DIR / "Defective"
    non_def_dir = SAMPLES_DEST_DIR / "Non_defective"
    def_dir.mkdir(parents=True, exist_ok=True)
    non_def_dir.mkdir(parents=True, exist_ok=True)

    for folder in (def_dir, non_def_dir):
        for old_img in folder.glob("*"):
            if old_img.is_file():
                old_img.unlink()

    copied_samples = 0
    for rel_path in summary.get("sample_defective", []):
        src_img = DATASET_DIR / rel_path
        if src_img.exists():
            shutil.copy2(src_img, def_dir / src_img.name)
            copied_samples += 1

    for rel_path in summary.get("sample_non_defective", []):
        src_img = DATASET_DIR / rel_path
        if src_img.exists():
            shutil.copy2(src_img, non_def_dir / src_img.name)
            copied_samples += 1

    print("=== Frontend Assets Synced ===")
    print(f"JSON files copied : {len(json_files)}")
    print(f"Charts copied     : {copied_charts}")
    print(f"Samples copied    : {copied_samples}")


if __name__ == "__main__":
    sync_assets()
