"""
Exploratory Data Analysis (EDA) Script (V2.0) for Railway Track Fault Images.
Generates:
- results/class_distribution.png
- results/sample_images.png
- results/image_dimensions.png
- results/eda_report.txt
"""

import argparse
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageOps

from dataset_overview import RESULTS_DIR, analyze_dataset, resolve_dataset_dir


PALETTE = {"Defective": "#dc2626", "Non defective": "#059669"}


def compute_md5(file_path: Path) -> str:
    hasher = hashlib.md5()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def plot_class_distribution(df: pd.DataFrame, out_path: Path) -> None:
    counts = df["class"].value_counts()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    bars = axes[0].bar(
        counts.index,
        counts.values,
        color=[PALETTE.get(c, "#2563eb") for c in counts.index],
        width=0.55,
    )
    axes[0].bar_label(bars, padding=4, fontsize=11, fontweight="bold")
    axes[0].set_title("Class Distribution", fontsize=13, fontweight="bold")
    axes[0].set_ylabel("Image Count")
    axes[0].set_ylim(0, max(counts.values) * 1.15)

    ct = pd.crosstab(df["split"], df["class"])
    ct.plot(
        kind="bar",
        ax=axes[1],
        color=[PALETTE.get(c, "#2563eb") for c in ct.columns],
        width=0.6,
    )
    for container in axes[1].containers:
        axes[1].bar_label(container, padding=3, fontsize=9)
    axes[1].set_title("Split Distribution (Train / Valid / Test)", fontsize=13, fontweight="bold")
    axes[1].tick_params(axis="x", rotation=0)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_sample_images(df: pd.DataFrame, dataset_dir: Path, out_path: Path, n_cols: int = 4) -> None:
    valid_df = df[~df["is_corrupted"]]
    classes = sorted(valid_df["class"].unique().tolist())
    fig, axes = plt.subplots(len(classes), n_cols, figsize=(3.3 * n_cols, 3.4 * len(classes)))
    if len(classes) == 1:
        axes = np.array([axes])

    for r_idx, cls_name in enumerate(classes):
        sub = valid_df[valid_df["class"] == cls_name].head(n_cols)
        for c_idx in range(n_cols):
            ax = axes[r_idx, c_idx]
            ax.axis("off")
            if c_idx < len(sub):
                rec = sub.iloc[c_idx]
                with Image.open(dataset_dir / rec["filepath"]) as im:
                    ax.imshow(ImageOps.exif_transpose(im).convert("RGB"))
                ax.set_title(
                    f"{cls_name} ({rec['split']})\n{int(rec['width'])}x{int(rec['height'])}",
                    fontsize=9,
                    color=PALETTE.get(cls_name, "#0f172a"),
                )

    plt.suptitle("Sample Railway Track Images by Class", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_image_dimensions(df: pd.DataFrame, out_path: Path) -> None:
    valid_df = df[~df["is_corrupted"]]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

    w_counts = valid_df["width"].astype(int).value_counts().sort_index()
    bars_w = axes[0].bar(w_counts.index.astype(str), w_counts.values, color="#2563eb", width=0.45)
    axes[0].bar_label(bars_w, padding=4, fontsize=10, fontweight="bold")
    axes[0].set_title("Image Width Distribution (px)", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Width (px)")
    axes[0].set_ylabel("Count")
    axes[0].set_ylim(0, max(w_counts.values) * 1.15)

    h_counts = valid_df["height"].astype(int).value_counts().sort_index()
    bars_h = axes[1].bar(h_counts.index.astype(str), h_counts.values, color="#059669", width=0.45)
    axes[1].bar_label(bars_h, padding=4, fontsize=10, fontweight="bold")
    axes[1].set_title("Image Height Distribution (px)", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Height (px)")
    axes[1].set_ylabel("Count")
    axes[1].set_ylim(0, max(h_counts.values) * 1.15)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Railway Track Exploratory Data Analysis")
    parser.add_argument("--dataset-dir", type=str, default=None, help="Path to dataset root")
    args = parser.parse_args()

    dataset_dir = resolve_dataset_dir(args.dataset_dir)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    df, summary = analyze_dataset(dataset_dir)
    df["md5_hash"] = [compute_md5(dataset_dir / fp) for fp in df["filepath"]]
    dup_entries = int(df["md5_hash"].duplicated(keep=False).sum())
    unique_hashes = int(df["md5_hash"].nunique())

    plot_class_distribution(df, RESULTS_DIR / "class_distribution.png")
    plot_sample_images(df, dataset_dir, RESULTS_DIR / "sample_images.png")
    plot_image_dimensions(df, RESULTS_DIR / "image_dimensions.png")

    counts = df["class"].value_counts()
    imbalance_ratio = round(float(counts.max() / counts.min()), 3) if counts.min() > 0 else None

    report_lines = [
        "RAILWAY TRACK FAULT DATASET - EDA REPORT (V2.0)",
        "=" * 55,
        f"Dataset Directory   : {summary['dataset_directory']}",
        f"Total Images        : {summary['total_images']}",
        f"Classes ({summary['num_classes']})         : {summary['classes']}",
        f"Class Counts        : {summary['class_counts']}",
        f"Class Imbalance Ratio: {imbalance_ratio} (1.0 = perfectly balanced)",
        f"Split Counts        : {summary['split_counts']}",
        f"Split x Class       : {summary['split_by_class']}",
        f"Image Formats       : {summary['formats']}",
        f"Unique Resolutions  : {summary['resolutions']}",
        f"Width Stats (px)    : {summary['width_stats']}",
        f"Height Stats (px)   : {summary['height_stats']}",
        f"File Size (KB)      : min={df['file_size_kb'].min():.2f}, mean={df['file_size_kb'].mean():.2f}, max={df['file_size_kb'].max():.2f}",
        f"Corrupted Images    : {summary['corrupted_images_count']}",
        f"Unique MD5 Hashes   : {unique_hashes} (duplicate entries: {dup_entries})",
    ]
    report_text = "\n".join(report_lines) + "\n"
    (RESULTS_DIR / "eda_report.txt").write_text(report_text, encoding="utf-8")

    print(report_text)
    print(f"Charts and report saved to: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
