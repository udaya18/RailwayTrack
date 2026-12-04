"""
Training and Evaluation Pipeline for RailwayANN (64x64 RGB images).
Saves:
- model/railway_ann.pth
- model/results/ann_training_history.png
- model/results/ann_confusion_matrix.png
- model/results/ann_classification_report.txt
- model/results/ann_metrics.json
"""

import json
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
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

from ann_model import RailwayANN


EPOCHS = 20
LR = 0.001
BATCH_SIZE = 32
SEED = 42

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "dataset"
MODEL_DIR = Path(__file__).resolve().parent
RESULTS_DIR = MODEL_DIR / "results"
CHECKPOINT_PATH = MODEL_DIR / "railway_ann.pth"


def plot_ann_history(history: list[dict], best_epoch: int, out_path: Path) -> None:
    epochs = [h["epoch"] for h in history]
    train_acc = [h["train_accuracy"] for h in history]
    val_acc = [h["val_accuracy"] for h in history]
    train_loss = [h["train_loss"] for h in history]
    val_loss = [h["val_loss"] for h in history]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    axes[0].plot(epochs, train_acc, marker="o", linewidth=2, color="#2563eb", label="Train Accuracy (%)")
    axes[0].plot(epochs, val_acc, marker="s", linewidth=2, color="#059669", label="Val Accuracy (%)")
    axes[0].axvline(best_epoch, linestyle="--", color="#d97706", alpha=0.8, label=f"Best Epoch ({best_epoch})")
    axes[0].set_title("ANN Training & Validation Accuracy", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].set_ylim(0, 105)
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.5)

    axes[1].plot(epochs, train_loss, marker="o", linewidth=2, color="#dc2626", label="Train Loss")
    axes[1].plot(epochs, val_loss, marker="s", linewidth=2, color="#d97706", label="Val Loss")
    axes[1].axvline(best_epoch, linestyle="--", color="#059669", alpha=0.8, label=f"Best Epoch ({best_epoch})")
    axes[1].set_title("ANN Training & Validation Loss", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("CrossEntropyLoss")
    axes[1].legend()
    axes[1].grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_ann_confusion_matrix(cm: np.ndarray, class_names: list[str], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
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
    ax.set_title("ANN Test Confusion Matrix", fontsize=13, fontweight="bold")
    ax.set_xlabel("Predicted Label", fontsize=11)
    ax.set_ylabel("True Label", fontsize=11)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def train_and_evaluate() -> dict:
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Augmentation ONLY on training images; consistent RGB conversion & 64x64 resize
    train_transform = transforms.Compose(
        [
            transforms.Resize((64, 64)),
            transforms.Lambda(lambda img: img.convert("RGB")),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(brightness=0.15, contrast=0.15),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ]
    )
    eval_transform = transforms.Compose(
        [
            transforms.Resize((64, 64)),
            transforms.Lambda(lambda img: img.convert("RGB")),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ]
    )

    train_dataset = datasets.ImageFolder(DATASET_DIR / "train", transform=train_transform)
    valid_dataset = datasets.ImageFolder(DATASET_DIR / "valid", transform=eval_transform)
    test_dataset = datasets.ImageFolder(DATASET_DIR / "test", transform=eval_transform)

    assert train_dataset.class_to_idx == valid_dataset.class_to_idx == test_dataset.class_to_idx, (
        f"Inconsistent class_to_idx: train={train_dataset.class_to_idx}, "
        f"valid={valid_dataset.class_to_idx}, test={test_dataset.class_to_idx}"
    )

    class_names = train_dataset.classes
    class_to_idx = train_dataset.class_to_idx

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    valid_loader = DataLoader(valid_dataset, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    model = RailwayANN(num_classes=len(class_names)).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)

    print("=== Training RailwayANN ===")
    print(f"Device: {device} | Classes: {class_to_idx}")
    print(f"Params: total={total_params:,}, trainable={trainable_params:,}")

    best_val_loss = float("inf")
    best_val_acc = 0.0
    best_train_acc = 0.0
    best_epoch = 0
    history = []
    start_time = time.time()

    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_running_loss = 0.0
        train_correct = 0
        train_total = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_running_loss += loss.item() * images.size(0)
            _, preds = torch.max(outputs, 1)
            train_correct += (preds == labels).sum().item()
            train_total += labels.size(0)

        train_loss = train_running_loss / train_total
        train_acc = (train_correct / train_total) * 100.0

        # Validation evaluation (never uses test dataset)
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
            f"Epoch [{epoch:02d}/{EPOCHS}] "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc:.2f}% | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc:.2f}%"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_acc = val_acc
            best_train_acc = train_acc
            best_epoch = epoch
            torch.save(model.state_dict(), CHECKPOINT_PATH)

    training_time_sec = round(time.time() - start_time, 2)

    # Load best validation checkpoint for final test evaluation
    model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=device, weights_only=True))
    model.eval()

    test_running_loss = 0.0
    all_targets = []
    all_preds = []
    all_probs = []

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            test_running_loss += loss.item() * images.size(0)

            probs = torch.softmax(outputs, dim=1)
            confs, preds = torch.max(probs, 1)
            all_targets.extend(labels.cpu().numpy().tolist())
            all_preds.extend(preds.cpu().numpy().tolist())
            all_probs.extend(confs.cpu().numpy().tolist())

    test_loss = test_running_loss / len(test_dataset)
    test_acc = accuracy_score(all_targets, all_preds) * 100.0
    precision_w = precision_score(all_targets, all_preds, average="weighted", zero_division=0)
    recall_w = recall_score(all_targets, all_preds, average="weighted", zero_division=0)
    f1_w = f1_score(all_targets, all_preds, average="weighted", zero_division=0)
    cm = confusion_matrix(all_targets, all_preds)
    report_dict = classification_report(
        all_targets, all_preds, target_names=class_names, output_dict=True, zero_division=0
    )
    report_text = classification_report(
        all_targets, all_preds, target_names=class_names, zero_division=0
    )

    sample_predictions = []
    for idx, (img_path, _) in enumerate(test_dataset.samples[:10]):
        true_lbl = class_names[all_targets[idx]]
        pred_lbl = class_names[all_preds[idx]]
        sample_predictions.append(
            {
                "filename": Path(img_path).name,
                "true_label": true_lbl,
                "predicted_label": pred_lbl,
                "confidence": round(float(all_probs[idx] * 100.0), 2),
                "correct": true_lbl == pred_lbl,
            }
        )

    # Save charts, report, and JSON metrics
    plot_ann_history(history, best_epoch, RESULTS_DIR / "ann_training_history.png")
    plot_ann_confusion_matrix(cm, class_names, RESULTS_DIR / "ann_confusion_matrix.png")
    (RESULTS_DIR / "ann_classification_report.txt").write_text(report_text, encoding="utf-8")

    metrics_payload = {
        "model_name": "ANN – Artificial Neural Network (PyTorch)",
        "model_file": "model/railway_ann.pth",
        "device": str(device),
        "classes": class_names,
        "class_to_idx": class_to_idx,
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
        "training_time_seconds": training_time_sec,
        "epochs_completed": len(history),
        "best_checkpoint": {
            "best_epoch": best_epoch,
            "best_val_loss": round(float(best_val_loss), 4),
            "best_val_accuracy": round(float(best_val_acc), 2),
            "train_accuracy_at_best": round(float(best_train_acc), 2),
        },
        "hyperparameters": {
            "EPOCHS": EPOCHS,
            "LR": LR,
            "BATCH_SIZE": BATCH_SIZE,
            "optimizer": "Adam",
            "loss_function": "CrossEntropyLoss",
            "input_size": "64 x 64 x 3 (12,288 features)",
            "dropout": 0.3,
        },
        "dataset": {
            "train_images": len(train_dataset),
            "valid_images": len(valid_dataset),
            "test_images": len(test_dataset),
        },
        "history": history,
        "test_metrics": {
            "test_loss": round(float(test_loss), 4),
            "test_accuracy": round(float(test_acc), 2),
            "precision": round(float(precision_w), 4),
            "recall": round(float(recall_w), 4),
            "f1_score": round(float(f1_w), 4),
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
        },
        "sample_predictions": sample_predictions,
    }

    with open(RESULTS_DIR / "ann_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    print(f"\n=== ANN Test Accuracy: {test_acc:.2f}% | Training Time: {training_time_sec}s ===")
    print(f"Saved checkpoint : {CHECKPOINT_PATH}")
    print(f"Saved metrics    : {RESULTS_DIR / 'ann_metrics.json'}")
    return metrics_payload


if __name__ == "__main__":
    train_and_evaluate()
