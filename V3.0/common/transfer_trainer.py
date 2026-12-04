"""
Shared Transfer Learning Trainer & Evaluator for Railway Track Fault Classification.
Used by resnet18_model.py, efficientnet_model.py, and convnext_model.py.
"""

import json
import time
from pathlib import Path
from typing import Callable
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


MAX_EPOCHS = 30
INITIAL_LR = 0.0001
WEIGHT_DECAY = 0.0001
BATCH_SIZE = 32
EARLY_STOP_PATIENCE = 7
LR_PATIENCE = 3
LR_FACTOR = 0.5
SEED = 42

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "dataset"
MODEL_DIR = Path(__file__).resolve().parent


def save_metric_plot(
    epochs: list[int],
    values: list[float],
    title: str,
    ylabel: str,
    color: str,
    out_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.plot(epochs, values, marker="o", linewidth=2.2, color=color)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel("Epoch", fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_confusion_matrix_plot(
    cm: np.ndarray, class_names: list[str], title: str, out_path: Path
) -> None:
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
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel("Predicted Label", fontsize=11)
    ax.set_ylabel("True Label", fontsize=11)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_transfer_training(
    model_key: str,
    model_name: str,
    description: str,
    architecture_overview: str,
    weights_filename: str,
    build_model_fn: Callable[[int], nn.Module],
    resume_from_checkpoint: Path | None = None,
    max_epochs: int = MAX_EPOCHS,
    initial_lr: float = INITIAL_LR,
) -> dict:
    """Train, validate, checkpoint, and test a pretrained torchvision model."""
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results_dir = MODEL_DIR / "results" / model_key
    results_dir.mkdir(parents=True, exist_ok=True)
    weights_path = MODEL_DIR / weights_filename

    # Augmentation ONLY on training data
    train_transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    eval_transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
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

    model = build_model_fn(len(class_names)).to(device)
    if resume_from_checkpoint is not None:
        if not resume_from_checkpoint.is_file():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_from_checkpoint}")
        model.load_state_dict(
            torch.load(resume_from_checkpoint, map_location=device, weights_only=True)
        )

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=initial_lr,
        weight_decay=WEIGHT_DECAY,
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=LR_FACTOR, patience=LR_PATIENCE
    )

    print(f"=== Training {model_name} ===")
    print(f"Device: {device} | Classes: {class_to_idx}")
    print(f"Params: total={total_params:,}, trainable={trainable_params:,}")

    best_val_loss = float("inf")
    best_val_acc = 0.0
    best_train_acc: float | None = 0.0
    best_epoch: int | None = 0
    epochs_no_improve = 0
    history = []
    best_checkpoint_source = "fine_tuning"
    if resume_from_checkpoint is not None:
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

        best_val_loss = val_running_loss / val_total
        best_val_acc = (val_correct / val_total) * 100.0
        best_train_acc = None
        best_epoch = None
        best_checkpoint_source = "resumed_checkpoint"

    start_time = time.time()

    for epoch in range(1, max_epochs + 1):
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
        current_lr = optimizer.param_groups[0]["lr"]

        scheduler.step(val_loss)

        history.append(
            {
                "epoch": epoch,
                "lr": current_lr,
                "train_loss": round(float(train_loss), 4),
                "train_accuracy": round(float(train_acc), 2),
                "val_loss": round(float(val_loss), 4),
                "val_accuracy": round(float(val_acc), 2),
            }
        )

        print(
            f"Epoch [{epoch:02d}/{max_epochs}] LR={current_lr:.6f} | "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc:.2f}% | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc:.2f}%"
        )

        if val_loss < best_val_loss - 1e-4:
            best_val_loss = val_loss
            best_val_acc = val_acc
            best_train_acc = train_acc
            best_epoch = epoch
            best_checkpoint_source = f"fine_tuning_epoch_{epoch}"
            epochs_no_improve = 0
            torch.save(model.state_dict(), weights_path)
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= EARLY_STOP_PATIENCE:
                print(f"Early stopping triggered at epoch {epoch} (best epoch: {best_epoch}).")
                break

    training_time_sec = round(time.time() - start_time, 2)

    # Load best validation checkpoint for final test evaluation
    model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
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

    test_loss = test_running_loss / len(test_dataset)
    test_acc = accuracy_score(all_targets, all_preds) * 100.0
    precision_w = precision_score(all_targets, all_preds, average="weighted", zero_division=0)
    recall_w = recall_score(all_targets, all_preds, average="weighted", zero_division=0)
    f1_w = f1_score(all_targets, all_preds, average="weighted", zero_division=0)
    cm = confusion_matrix(all_targets, all_preds)
    report_dict = classification_report(
        all_targets, all_preds, target_names=class_names, output_dict=True, zero_division=0
    )

    # Save 5 required charts
    epochs_list = [h["epoch"] for h in history]
    save_metric_plot(
        epochs_list,
        [h["train_loss"] for h in history],
        f"{model_name} Training Loss",
        "Loss",
        "#dc2626",
        results_dir / "training_loss.png",
    )
    save_metric_plot(
        epochs_list,
        [h["val_loss"] for h in history],
        f"{model_name} Validation Loss",
        "Loss",
        "#d97706",
        results_dir / "validation_loss.png",
    )
    save_metric_plot(
        epochs_list,
        [h["train_accuracy"] for h in history],
        f"{model_name} Training Accuracy",
        "Accuracy (%)",
        "#2563eb",
        results_dir / "training_accuracy.png",
    )
    save_metric_plot(
        epochs_list,
        [h["val_accuracy"] for h in history],
        f"{model_name} Validation Accuracy",
        "Accuracy (%)",
        "#059669",
        results_dir / "validation_accuracy.png",
    )
    save_confusion_matrix_plot(
        cm, class_names, f"{model_name} Test Confusion Matrix", results_dir / "confusion_matrix.png"
    )

    # Save JSON outputs
    formatted_report = {
        k: {
            "precision": round(float(v["precision"]), 4),
            "recall": round(float(v["recall"]), 4),
            "f1_score": round(float(v["f1-score"]), 4),
            "support": int(v["support"]),
        }
        for k, v in report_dict.items()
        if isinstance(v, dict)
    }

    with open(results_dir / "classification_report.json", "w", encoding="utf-8") as f:
        json.dump(formatted_report, f, indent=2)

    with open(results_dir / "training_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    metrics_payload = {
        "model_key": model_key,
        "model_name": model_name,
        "description": description,
        "architecture_overview": architecture_overview,
        "model_file": f"model/{weights_filename}",
        "device": str(device),
        "classes": class_names,
        "class_to_idx": class_to_idx,
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
        "training_time_seconds": training_time_sec,
        "best_checkpoint": {
            "best_epoch": best_epoch,
            "best_val_loss": round(float(best_val_loss), 4),
            "best_val_accuracy": round(float(best_val_acc), 2),
            "train_accuracy_at_best": (
                round(float(best_train_acc), 2) if best_train_acc is not None else None
            ),
            "source": best_checkpoint_source,
        },
        "training_history_scope": (
            "Resumed fine-tuning only; history from the interrupted run was unavailable."
            if resume_from_checkpoint is not None
            else "Full training run."
        ),
        "history": history,
        "classification_report": formatted_report,
        "hyperparameters": {
            "MAX_EPOCHS": max_epochs,
            "EPOCHS_RAN": len(history),
            "INITIAL_LR": initial_lr,
            "WEIGHT_DECAY": WEIGHT_DECAY,
            "BATCH_SIZE": BATCH_SIZE,
            "EARLY_STOP_PATIENCE": EARLY_STOP_PATIENCE,
            "LR_SCHEDULER": f"ReduceLROnPlateau(factor={LR_FACTOR}, patience={LR_PATIENCE})",
            "optimizer": "AdamW",
            "loss_function": "CrossEntropyLoss",
        },
        "dataset": {
            "train_images": len(train_dataset),
            "valid_images": len(valid_dataset),
            "test_images": len(test_dataset),
            "image_size": "224x224",
            "normalization": f"ImageNet mean={IMAGENET_MEAN}, std={IMAGENET_STD}",
        },
        "test_metrics": {
            "test_loss": round(float(test_loss), 4),
            "test_accuracy": round(float(test_acc), 2),
            "precision": round(float(precision_w), 4),
            "recall": round(float(recall_w), 4),
            "f1_score": round(float(f1_w), 4),
            "confusion_matrix": cm.tolist(),
        },
    }

    with open(results_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    print(f"Test Accuracy: {test_acc:.2f}% | Saved weights: {weights_path}")
    return metrics_payload
