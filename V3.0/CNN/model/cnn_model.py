"""
CNN Model Training and Evaluation for Railway Track Fault Classification
Uses PyTorch, torchvision.datasets.ImageFolder, DataLoader, and scikit-learn.
"""

import json
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


# Hyperparameters
DATA_PERCENT = 100
EPOCHS = 5
LR = 0.001
BATCH_SIZE = 64

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "dataset"
MODEL_DIR = Path(__file__).resolve().parent
RESULTS_DIR = MODEL_DIR / "results"
MODEL_PATH = MODEL_DIR / "railway_cnn.pth"
FRONTEND_CNN_DIR = BASE_DIR / "frontend" / "public" / "cnn"


class RailwayCNN(nn.Module):
    """2-Conv CNN adapted for 224x224 RGB railway track images."""

    def __init__(self, num_classes: int = 2) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 8, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 224 -> 112
            nn.Conv2d(8, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 112 -> 56
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16 * 56 * 56, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.classifier(x)
        return x


def maybe_subset(dataset: datasets.ImageFolder, percent: int) -> datasets.ImageFolder | Subset:
    if percent >= 100:
        return dataset
    n = max(1, int(len(dataset) * (percent / 100.0)))
    return Subset(dataset, list(range(n)))


def save_metric_plot(
    epochs: list[int],
    values: list[float],
    title: str,
    ylabel: str,
    color: str,
    out_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.plot(epochs, values, marker="o", linewidth=2.4, color=color)
    for x_val, y_val in zip(epochs, values):
        ax.annotate(
            f"{y_val:.3f}",
            (x_val, y_val),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=9,
        )
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel("Epoch", fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_xticks(epochs)
    ax.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_confusion_matrix_plot(cm: np.ndarray, class_names: list[str], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar=True,
        ax=ax,
        annot_kws={"size": 13, "weight": "bold"},
    )
    ax.set_title("Test Confusion Matrix", fontsize=13, fontweight="bold")
    ax.set_xlabel("Predicted Label", fontsize=11)
    ax.set_ylabel("True Label", fontsize=11)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def train_and_evaluate() -> None:
    torch.manual_seed(42)
    np.random.seed(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FRONTEND_CNN_DIR.mkdir(parents=True, exist_ok=True)

    transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ]
    )

    train_full = datasets.ImageFolder(DATASET_DIR / "train", transform=transform)
    valid_full = datasets.ImageFolder(DATASET_DIR / "valid", transform=transform)
    test_full = datasets.ImageFolder(DATASET_DIR / "test", transform=transform)

    class_names = train_full.classes
    train_data = maybe_subset(train_full, DATA_PERCENT)
    valid_data = maybe_subset(valid_full, DATA_PERCENT)

    train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
    valid_loader = DataLoader(valid_data, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_full, batch_size=BATCH_SIZE, shuffle=False)

    print(f"Device       : {device}")
    print(f"Classes      : {class_names}")
    print(
        f"Dataset sizes: train={len(train_data)}, valid={len(valid_data)}, test={len(test_full)}"
    )

    model = RailwayCNN(num_classes=len(class_names)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)

    history = []
    for epoch in range(1, EPOCHS + 1):
        # Training phase
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        train_loss = running_loss / total
        train_acc = (correct / total) * 100.0

        # Validation phase (never uses test folder)
        model.eval()
        val_running_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for images, labels in valid_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)

                val_running_loss += loss.item() * images.size(0)
                _, preds = torch.max(outputs, 1)
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)

        val_loss = val_running_loss / val_total
        val_acc = (val_correct / val_total) * 100.0

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(float(train_loss), 4),
                "train_accuracy": round(float(train_acc), 2),
                "val_loss": round(float(val_loss), 4),
                "val_accuracy": round(float(val_acc), 2),
            }
        )
        print(
            f"Epoch [{epoch}/{EPOCHS}] "
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | "
            f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%"
        )

    # Save trained model
    torch.save(model.state_dict(), MODEL_PATH)

    # Test evaluation
    model.eval()
    test_running_loss = 0.0
    all_targets = []
    all_preds = []

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            test_running_loss += loss.item() * images.size(0)

            _, preds = torch.max(outputs, 1)
            all_targets.extend(labels.cpu().numpy().tolist())
            all_preds.extend(preds.cpu().numpy().tolist())

    test_loss = test_running_loss / len(test_full)
    test_acc = accuracy_score(all_targets, all_preds) * 100.0
    precision_weighted = precision_score(all_targets, all_preds, average="weighted", zero_division=0)
    recall_weighted = recall_score(all_targets, all_preds, average="weighted", zero_division=0)
    f1_weighted = f1_score(all_targets, all_preds, average="weighted", zero_division=0)
    cm = confusion_matrix(all_targets, all_preds)
    report_dict = classification_report(
        all_targets, all_preds, target_names=class_names, output_dict=True, zero_division=0
    )
    report_text = classification_report(
        all_targets, all_preds, target_names=class_names, zero_division=0
    )

    print("\n=== Test Evaluation ===")
    print(f"Test Loss     : {test_loss:.4f}")
    print(f"Test Accuracy : {test_acc:.2f}%")
    print(f"Precision     : {precision_weighted:.4f}")
    print(f"Recall        : {recall_weighted:.4f}")
    print(f"F1-Score      : {f1_weighted:.4f}")
    print("Confusion Matrix:\n", cm)
    print("\nClassification Report:\n", report_text)

    # Save graphs
    epochs_list = [h["epoch"] for h in history]
    save_metric_plot(
        epochs_list,
        [h["train_loss"] for h in history],
        "CNN Training Loss",
        "Loss",
        "#dc2626",
        RESULTS_DIR / "training_loss.png",
    )
    save_metric_plot(
        epochs_list,
        [h["train_accuracy"] for h in history],
        "CNN Training Accuracy",
        "Accuracy (%)",
        "#2563eb",
        RESULTS_DIR / "training_accuracy.png",
    )
    save_metric_plot(
        epochs_list,
        [h["val_loss"] for h in history],
        "CNN Validation Loss",
        "Loss",
        "#d97706",
        RESULTS_DIR / "validation_loss.png",
    )
    save_metric_plot(
        epochs_list,
        [h["val_accuracy"] for h in history],
        "CNN Validation Accuracy",
        "Accuracy (%)",
        "#059669",
        RESULTS_DIR / "validation_accuracy.png",
    )
    save_confusion_matrix_plot(cm, class_names, RESULTS_DIR / "confusion_matrix.png")

    total_params = sum(p.numel() for p in model.parameters())
    results_payload = {
        "model_name": "RailwayCNN (PyTorch)",
        "model_file": "model/railway_cnn.pth",
        "device": str(device),
        "classes": class_names,
        "dataset": {
            "train_images": len(train_data),
            "valid_images": len(valid_data),
            "test_images": len(test_full),
            "image_size": "224x224",
            "channels": 3,
            "normalization": "mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)",
        },
        "hyperparameters": {
            "DATA_PERCENT": DATA_PERCENT,
            "EPOCHS": EPOCHS,
            "LR": LR,
            "BATCH_SIZE": BATCH_SIZE,
            "optimizer": "Adam",
            "loss_function": "CrossEntropyLoss",
        },
        "architecture": {
            "input_shape": "3 x 224 x 224",
            "flattened_features": 16 * 56 * 56,
            "total_parameters": total_params,
            "layers": [
                {"name": "Conv2d (3 → 8, k=3, p=1)", "output_shape": "8 × 224 × 224"},
                {"name": "ReLU", "output_shape": "8 × 224 × 224"},
                {"name": "MaxPool2d (k=2, s=2)", "output_shape": "8 × 112 × 112"},
                {"name": "Conv2d (8 → 16, k=3, p=1)", "output_shape": "16 × 112 × 112"},
                {"name": "ReLU", "output_shape": "16 × 112 × 112"},
                {"name": "MaxPool2d (k=2, s=2)", "output_shape": "16 × 56 × 56"},
                {"name": "Flatten", "output_shape": "50,176"},
                {"name": "Linear (50,176 → 2)", "output_shape": "2"},
            ],
        },
        "history": history,
        "test_metrics": {
            "test_loss": round(float(test_loss), 4),
            "test_accuracy": round(float(test_acc), 2),
            "precision": round(float(precision_weighted), 4),
            "recall": round(float(recall_weighted), 4),
            "f1_score": round(float(f1_weighted), 4),
            "confusion_matrix": cm.tolist(),
            "classification_report": {
                k: {
                    "precision": round(float(v["precision"]), 4),
                    "recall": round(float(v["recall"]), 4),
                    "f1_score": round(float(v["f1-score"]), 4),
                    "support": int(v["support"]),
                }
                for k, v in report_dict.items()
                if isinstance(v, dict)
            },
            "classification_report_text": report_text,
        },
    }

    results_json_path = RESULTS_DIR / "cnn_results.json"
    with open(results_json_path, "w", encoding="utf-8") as f:
        json.dump(results_payload, f, indent=2)

    # Copy JSON and PNGs to frontend/public/cnn/ for static React serving
    with open(FRONTEND_CNN_DIR / "cnn_results.json", "w", encoding="utf-8") as f:
        json.dump(results_payload, f, indent=2)
    for png_name in [
        "training_loss.png",
        "training_accuracy.png",
        "validation_loss.png",
        "validation_accuracy.png",
        "confusion_matrix.png",
    ]:
        src_png = RESULTS_DIR / png_name
        if src_png.exists():
            (FRONTEND_CNN_DIR / png_name).write_bytes(src_png.read_bytes())

    print(f"\nSaved model   : {MODEL_PATH}")
    print(f"Saved results : {results_json_path}")
    print(f"Synced to UI  : {FRONTEND_CNN_DIR}")


if __name__ == "__main__":
    train_and_evaluate()
