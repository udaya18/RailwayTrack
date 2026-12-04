"""Visualization helper for training/validation curves and confusion matrices."""

from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns


def save_metric_plot(
    epochs: list[int],
    values: list[float],
    title: str,
    ylabel: str,
    color: str,
    out_path: str | Path,
) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.plot(epochs, values, marker="o", linewidth=2.2, color=color, label=ylabel)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel("Epoch", fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_confusion_matrix_plot(
    cm: list[list[int]] | np.ndarray,
    class_names: list[str],
    title: str,
    out_path: str | Path,
) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    sns.heatmap(
        np.asarray(cm),
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar=True,
        ax=ax,
        annot_kws={"size": 13, "weight": "bold"},
    )
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel("Predicted Label", fontsize=11)
    ax.set_ylabel("True Label", fontsize=11)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
