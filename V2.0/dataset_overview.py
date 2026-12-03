"""
Dataset Overview Script (V2.0) for Railway Track Fault Image Classification.
Detects dataset directory, splits (train/valid/test), and class folders,
counts images, checks formats/dimensions/corrupted files, and saves
results/dataset_summary.csv and results/dataset_summary.json.
"""

import argparse
import json
import os
from pathlib import Path
import pandas as pd
from PIL import Image, ImageOps


BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def resolve_dataset_dir(cli_path: str | None = None) -> Path:
    """Resolve dataset directory from CLI arg, env var, or workspace siblings."""
    candidates = []
    if cli_path:
        candidates.append(Path(cli_path))
    if os.environ.get("RAILWAY_DATASET_DIR"):
        candidates.append(Path(os.environ["RAILWAY_DATASET_DIR"]))
    candidates.extend(
        [
            BASE_DIR / "dataset",
            BASE_DIR.parent / "RailwayTrack" / "dataset",
            BASE_DIR.parent / "RailwayTrack_DeepLearning" / "dataset",
        ]
    )
    for c in candidates:
        if c.exists() and c.is_dir():
            return c.resolve()
    raise FileNotFoundError(
        "Could not locate dataset directory. Pass --dataset-dir <path> or set RAILWAY_DATASET_DIR."
    )


def analyze_dataset(dataset_dir: Path) -> tuple[pd.DataFrame, dict]:
    """Scan splits and class folders and inspect each image using Pillow."""
    splits = [p for p in sorted(dataset_dir.iterdir()) if p.is_dir()]
    if not splits:
        raise ValueError(f"No split folders (train/valid/test) found in {dataset_dir}")

    records = []
    corrupted_files = []

    for split_dir in splits:
        split_name = split_dir.name
        class_dirs = [p for p in sorted(split_dir.iterdir()) if p.is_dir()]
        for class_dir in class_dirs:
            class_name = class_dir.name
            for file_path in sorted(p for p in class_dir.iterdir() if p.is_file()):
                if file_path.suffix.lower() not in IMAGE_EXTENSIONS:
                    continue
                rec = {
                    "split": split_name,
                    "class": class_name,
                    "filename": file_path.name,
                    "filepath": file_path.relative_to(dataset_dir).as_posix(),
                    "file_size_kb": round(file_path.stat().st_size / 1024.0, 2),
                    "format": None,
                    "mode": None,
                    "width": None,
                    "height": None,
                    "is_corrupted": False,
                }
                try:
                    with Image.open(file_path) as img:
                        img.verify()
                    with Image.open(file_path) as img:
                        img_t = ImageOps.exif_transpose(img)
                        rec["format"] = img.format or file_path.suffix.lstrip(".").upper()
                        rec["mode"] = img.mode
                        w, h = img_t.size
                        rec["width"] = int(w)
                        rec["height"] = int(h)
                except Exception as exc:
                    rec["is_corrupted"] = True
                    corrupted_files.append({"filepath": rec["filepath"], "error": str(exc)})
                records.append(rec)

    df = pd.DataFrame(records)
    if df.empty:
        raise ValueError(f"No image files found inside {dataset_dir}")

    valid_df = df[~df["is_corrupted"]]
    class_counts = {str(k): int(v) for k, v in df["class"].value_counts().items()}
    split_counts = {str(k): int(v) for k, v in df["split"].value_counts().items()}
    split_by_class = {
        str(sp): {str(lbl): int(cnt) for lbl, cnt in grp.items()}
        for sp, grp in pd.crosstab(df["split"], df["class"]).iterrows()
    }
    format_counts = {
        str(k): int(v) for k, v in valid_df["format"].fillna("Unknown").value_counts().items()
    }
    resolutions = {
        str(k): int(v)
        for k, v in (
            valid_df["width"].astype(int).astype(str)
            + "x"
            + valid_df["height"].astype(int).astype(str)
        )
        .value_counts()
        .items()
    }

    summary = {
        "dataset_directory": str(dataset_dir),
        "total_images": int(len(df)),
        "num_classes": int(df["class"].nunique()),
        "classes": sorted(df["class"].unique().tolist()),
        "class_counts": class_counts,
        "split_counts": split_counts,
        "split_by_class": split_by_class,
        "formats": format_counts,
        "resolutions": resolutions,
        "corrupted_images_count": int(df["is_corrupted"].sum()),
        "corrupted_files": corrupted_files,
        "width_stats": {
            "min": int(valid_df["width"].min()),
            "max": int(valid_df["width"].max()),
            "mean": round(float(valid_df["width"].mean()), 2),
        },
        "height_stats": {
            "min": int(valid_df["height"].min()),
            "max": int(valid_df["height"].max()),
            "mean": round(float(valid_df["height"].mean()), 2),
        },
    }
    return df, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Railway Track Dataset Overview")
    parser.add_argument("--dataset-dir", type=str, default=None, help="Path to dataset root")
    args = parser.parse_args()

    dataset_dir = resolve_dataset_dir(args.dataset_dir)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    df, summary = analyze_dataset(dataset_dir)
    df.to_csv(RESULTS_DIR / "dataset_summary.csv", index=False)
    with open(RESULTS_DIR / "dataset_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("=== Dataset Overview ===")
    print(f"Dataset Directory : {summary['dataset_directory']}")
    print(f"Total Images      : {summary['total_images']}")
    print(f"Number of Classes : {summary['num_classes']} {summary['classes']}")
    print(f"Class Counts      : {summary['class_counts']}")
    print(f"Split Counts      : {summary['split_counts']}")
    print(f"Split x Class     : {summary['split_by_class']}")
    print(f"Formats           : {summary['formats']}")
    print(f"Resolutions       : {summary['resolutions']}")
    print(f"Corrupted Images  : {summary['corrupted_images_count']}")
    print(f"Saved CSV & JSON  : {RESULTS_DIR}")


if __name__ == "__main__":
    main()
