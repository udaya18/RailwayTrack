"""
Railway Track Fault Image Classification using MLP (Artificial Neural Network)
=============================================================================
Course / Project: M.Tech Deep Learning Project
Dataset: Railway Track Fault Detection Resized (224x224) Kaggle Dataset
Model: Simple Multilayer Perceptron (MLP) built with PyTorch

Requirements Fulfilled:
1. Automatically inspects dataset folder structure and discovers class labels.
2. Identifies splits (Train, Valid, Test).
3. Loads images with PyTorch and torchvision.
4. Resizes images to 64x64.
5. Normalizes pixel values and flattens them into 1D vectors (3 * 64 * 64 = 12,288).
6. Builds a simple MLP (ANN) neural network.
7. Trains for 10 epochs, batch size 32, learning rate 0.001, Adam optimizer, CrossEntropyLoss.
8. Evaluates on the test dataset.
9. Generates and saves:
   - Training loss graph & Validation loss graph
   - Training accuracy graph & Validation accuracy graph
   - Confusion matrix heatmap
   - Classification report (precision, recall, F1-score)
10. Displays final test accuracy and training time.
11. Saves trained model as 'mlp_railway_model.pth'.
"""

import os
import sys
import time
import random
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

import numpy as np
import matplotlib
# Use 'Agg' backend so Matplotlib saves figures cleanly without opening interactive windows
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay


# =============================================================================
# 1. REPRODUCIBILITY & DEVICE SETUP
# =============================================================================
def set_seed(seed=42):
    """
    Set fixed random seeds for reproducibility across Python, NumPy, and PyTorch.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    print(f"[Setup] Random seed set to {seed} for reproducibility.")


def get_device():
    """
    Selects CUDA GPU if available, else falls back to CPU.
    """
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"[Setup] Compute Device: GPU ({torch.cuda.get_device_name(0)})")
    else:
        device = torch.device("cpu")
        print("[Setup] Compute Device: CPU")
    return device


# =============================================================================
# 2. AUTOMATIC DATASET DETECTION
# =============================================================================
def detect_dataset_root():
    """
    Automatically detects the dataset root folder containing 'train' and 'test'.
    Searches current working directory, script directory, and nested subdirectories.
    """
    search_roots = [
        Path("."),
        Path(__file__).resolve().parent,
        Path("Railway_DL"),
        Path("Railway_DL") / "RailwayTrackFault",
        Path("RailwayTrackFault"),
    ]

    # Check primary candidates
    for candidate in search_roots:
        if candidate.is_dir():
            train_dir = candidate / "train"
            test_dir = candidate / "test"
            if train_dir.is_dir() and test_dir.is_dir():
                return candidate.resolve()

    # Recursive fallback search up to 3 levels deep
    for root in [Path("."), Path(__file__).resolve().parent]:
        for child in root.glob("**/train"):
            parent = child.parent
            if (parent / "test").is_dir():
                return parent.resolve()

    raise FileNotFoundError(
        "Could not automatically find the dataset folder containing 'train' and 'test' subdirectories. "
        "Please verify your dataset location."
    )


# =============================================================================
# 3. DATA LOADING & PREPROCESSING
# =============================================================================
def prepare_data_loaders(dataset_root, img_size=(64, 64), batch_size=32):
    """
    Loads images using torchvision.datasets.ImageFolder.
    Applies resizing to 64x64, converts to RGB tensor, and normalizes pixel values.
    Returns train_loader, valid_loader, test_loader, and class_names.
    """
    # Define image transformations:
    # 1. Resize images from 224x224 to 64x64 (reduces input features to 12,288)
    # 2. Ensure 3-channel RGB
    # 3. Convert PIL image to PyTorch tensor (scales pixel values to [0.0, 1.0])
    # 4. Normalize to range [-1.0, 1.0] using mean=0.5 and std=0.5
    transform_pipeline = transforms.Compose([
        transforms.Resize(img_size),
        transforms.Lambda(lambda img: img.convert("RGB")),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])

    train_path = dataset_root / "train"
    valid_path = dataset_root / "valid"
    test_path = dataset_root / "test"

    print("\n" + "=" * 65)
    print("STEP 1: INSPECTING AND LOADING DATASET")
    print("=" * 65)
    print(f"Dataset root directory: {dataset_root}")

    # Load Train Dataset
    train_dataset = datasets.ImageFolder(root=str(train_path), transform=transform_pipeline)
    class_names = train_dataset.classes
    print(f"Detected Classes ({len(class_names)}): {class_names}")
    print(f"Class-to-Index Mapping: {train_dataset.class_to_idx}")
    print(f"Training split image count   : {len(train_dataset)}")

    # Load Validation Dataset (if exists)
    has_valid = valid_path.is_dir()
    valid_dataset = None
    valid_loader = None
    if has_valid:
        valid_dataset = datasets.ImageFolder(root=str(valid_path), transform=transform_pipeline)
        print(f"Validation split image count : {len(valid_dataset)}")
    else:
        print("Validation folder not found. Proceeding with Train and Test splits only.")

    # Load Test Dataset
    test_dataset = datasets.ImageFolder(root=str(test_path), transform=transform_pipeline)
    print(f"Test split image count       : {len(test_dataset)}")
    print("=" * 65)

    # Create PyTorch DataLoaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    if has_valid:
        valid_loader = DataLoader(valid_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    return train_loader, valid_loader, test_loader, class_names


# =============================================================================
# 4. MULTILAYER PERCEPTRON (MLP / ANN) MODEL DEFINITION
# =============================================================================
class RailwayMLP(nn.Module):
    """
    Simple Multilayer Perceptron (ANN) Neural Network for Railway Fault Classification.

    Input:
        RGB image of size 3 x 64 x 64 -> Flattened to 1D vector of length 12,288.
    Hidden Layers:
        - Layer 1: Linear(12288 -> 256) + ReLU + Dropout(0.2)
        - Layer 2: Linear(256 -> 64)   + ReLU + Dropout(0.2)
    Output Layer:
        - Layer 3: Linear(64 -> num_classes)
        Produces raw logits (unnormalized log-probabilities) for CrossEntropyLoss.
    """
    def __init__(self, input_dim=3 * 64 * 64, num_classes=2):
        super(RailwayMLP, self).__init__()
        
        # Flatten layer transforms (Batch_size, 3, 64, 64) -> (Batch_size, 12288)
        self.flatten = nn.Flatten()
        
        # Dense feed-forward layers
        self.classifier = nn.Sequential(
            # Hidden Layer 1
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Dropout(p=0.2),
            
            # Hidden Layer 2
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Dropout(p=0.2),
            
            # Output Layer
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        # 1. Flatten the 2D image matrix into a 1D vector per sample
        flat_vector = self.flatten(x)
        # 2. Forward pass through fully connected layers
        logits = self.classifier(flat_vector)
        return logits


# =============================================================================
# 5. MODEL TRAINING FUNCTION
# =============================================================================
def train_model(model, train_loader, valid_loader, criterion, optimizer, device, epochs=10):
    """
    Trains the MLP model for the given number of epochs.
    Tracks training loss, training accuracy, validation loss, and validation accuracy.
    """
    history = {
        'train_loss': [],
        'train_acc': [],
        'valid_loss': [],
        'valid_acc': []
    }

    print("\n" + "=" * 65)
    print(f"STEP 2: TRAINING MLP MODEL FOR {epochs} EPOCHS")
    print("=" * 65)
    start_time = time.time()

    for epoch in range(1, epochs + 1):
        epoch_start = time.time()

        # --------------------- TRAINING PHASE ---------------------
        model.train()
        running_train_loss = 0.0
        correct_train = 0
        total_train = 0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            # 1. Reset gradients from previous iteration
            optimizer.zero_grad()

            # 2. Forward pass (compute model outputs)
            outputs = model(images)

            # 3. Compute loss
            loss = criterion(outputs, labels)

            # 4. Backward pass (backpropagation: compute gradients)
            loss.backward()

            # 5. Optimizer step (update network weights)
            optimizer.step()

            # Accumulate metrics
            running_train_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)
            total_train += labels.size(0)
            correct_train += (predicted == labels).sum().item()

        epoch_train_loss = running_train_loss / total_train
        epoch_train_acc = (correct_train / total_train) * 100.0

        history['train_loss'].append(epoch_train_loss)
        history['train_acc'].append(epoch_train_acc)

        # -------------------- VALIDATION PHASE --------------------
        epoch_valid_loss = None
        epoch_valid_acc = None

        if valid_loader is not None:
            model.eval()
            running_valid_loss = 0.0
            correct_valid = 0
            total_valid = 0

            with torch.no_grad():
                for images, labels in valid_loader:
                    images = images.to(device)
                    labels = labels.to(device)

                    outputs = model(images)
                    loss = criterion(outputs, labels)

                    running_valid_loss += loss.item() * images.size(0)
                    _, predicted = torch.max(outputs, 1)
                    total_valid += labels.size(0)
                    correct_valid += (predicted == labels).sum().item()

            epoch_valid_loss = running_valid_loss / total_valid
            epoch_valid_acc = (correct_valid / total_valid) * 100.0

            history['valid_loss'].append(epoch_valid_loss)
            history['valid_acc'].append(epoch_valid_acc)

        epoch_time = time.time() - epoch_start

        # Print epoch metrics
        if valid_loader is not None:
            print(f"Epoch [{epoch:02d}/{epochs:02d}] | "
                  f"Train Loss: {epoch_train_loss:.4f} | Train Acc: {epoch_train_acc:6.2f}% | "
                  f"Val Loss: {epoch_valid_loss:.4f} | Val Acc: {epoch_valid_acc:6.2f}% | "
                  f"Time: {epoch_time:.2f}s")
        else:
            print(f"Epoch [{epoch:02d}/{epochs:02d}] | "
                  f"Train Loss: {epoch_train_loss:.4f} | Train Acc: {epoch_train_acc:6.2f}% | "
                  f"Time: {epoch_time:.2f}s")

    total_training_time = time.time() - start_time
    print("=" * 65)
    print(f"Training successfully finished in: {total_training_time:.2f} seconds ({total_training_time / 60.0:.2f} minutes)")
    print("=" * 65)

    return history, total_training_time


# =============================================================================
# 6. MODEL EVALUATION ON TEST DATASET
# =============================================================================
def evaluate_model(model, test_loader, criterion, device, class_names):
    """
    Evaluates the trained MLP on the unseen test dataset.
    Calculates test loss, accuracy, confusion matrix, and classification report.
    """
    model.eval()
    running_test_loss = 0.0
    correct_test = 0
    total_test = 0

    all_true_labels = []
    all_pred_labels = []

    print("\n" + "=" * 65)
    print("STEP 3: EVALUATING MODEL ON TEST DATASET")
    print("=" * 65)

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            running_test_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)

            total_test += labels.size(0)
            correct_test += (predicted == labels).sum().item()

            all_true_labels.extend(labels.cpu().numpy())
            all_pred_labels.extend(predicted.cpu().numpy())

    test_loss = running_test_loss / total_test
    test_accuracy = (correct_test / total_test) * 100.0

    print(f"Test Loss            : {test_loss:.4f}")
    print(f"Test Accuracy        : {test_accuracy:.2f}% ({correct_test}/{total_test} samples correct)")
    print("=" * 65)

    # Classification Report (Precision, Recall, F1-Score)
    report = classification_report(
        all_true_labels,
        all_pred_labels,
        target_names=class_names,
        digits=4,
        zero_division=0
    )
    print("\n--- CLASSIFICATION REPORT ---")
    print(report)

    # Confusion Matrix
    cm = confusion_matrix(all_true_labels, all_pred_labels)
    print("--- CONFUSION MATRIX ---")
    print(cm)
    print("=" * 65)

    return test_loss, test_accuracy, cm, report, all_true_labels, all_pred_labels


# =============================================================================
# 7. METRIC PLOTTING AND ARTIFACT EXPORT
# =============================================================================
def save_artifacts(history, cm, class_names, report, test_loss, test_accuracy, training_time, output_dir=Path(".")):
    """
    Generates and saves:
    - Training loss graph & Validation loss graph (training_loss_graph.png)
    - Training accuracy graph & Validation accuracy graph (training_accuracy_graph.png)
    - Combined metrics side-by-side graph (training_metrics_combined.png)
    - Confusion matrix heatmap (confusion_matrix.png)
    - Text classification report (classification_report.txt)
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    epochs_range = range(1, len(history['train_loss']) + 1)
    has_valid = len(history['valid_loss']) > 0

    print("\n" + "=" * 65)
    print("STEP 4: GENERATING AND SAVING EVALUATION GRAPHS & REPORTS")
    print("=" * 65)

    # 1. Training & Validation Loss Graph
    plt.figure(figsize=(7, 5))
    plt.plot(epochs_range, history['train_loss'], 'b-o', label='Training Loss', linewidth=2)
    if has_valid:
        plt.plot(epochs_range, history['valid_loss'], 'r-s', label='Validation Loss', linewidth=2)
    plt.title('Training and Validation Loss vs. Epochs', fontsize=13, fontweight='bold')
    plt.xlabel('Epoch', fontsize=11)
    plt.ylabel('Cross-Entropy Loss', fontsize=11)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend(fontsize=11)
    plt.tight_layout()
    loss_path = output_dir / "training_loss_graph.png"
    plt.savefig(loss_path, dpi=300)
    plt.close()
    print(f"[Saved] Loss graph saved to: {loss_path.resolve()}")

    # 2. Training & Validation Accuracy Graph
    plt.figure(figsize=(7, 5))
    plt.plot(epochs_range, history['train_acc'], 'b-o', label='Training Accuracy', linewidth=2)
    if has_valid:
        plt.plot(epochs_range, history['valid_acc'], 'g-s', label='Validation Accuracy', linewidth=2)
    plt.title('Training and Validation Accuracy vs. Epochs', fontsize=13, fontweight='bold')
    plt.xlabel('Epoch', fontsize=11)
    plt.ylabel('Accuracy (%)', fontsize=11)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend(fontsize=11)
    plt.tight_layout()
    acc_path = output_dir / "training_accuracy_graph.png"
    plt.savefig(acc_path, dpi=300)
    plt.close()
    print(f"[Saved] Accuracy graph saved to: {acc_path.resolve()}")

    # 3. Combined Side-by-Side Plot (Ideal for research papers / project reports)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    # Loss subplot
    ax1.plot(epochs_range, history['train_loss'], 'b-o', label='Train Loss', linewidth=2)
    if has_valid:
        ax1.plot(epochs_range, history['valid_loss'], 'r-s', label='Val Loss', linewidth=2)
    ax1.set_title('Loss vs. Epochs', fontsize=12, fontweight='bold')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.grid(True, linestyle='--', alpha=0.6)
    ax1.legend()

    # Accuracy subplot
    ax2.plot(epochs_range, history['train_acc'], 'b-o', label='Train Accuracy', linewidth=2)
    if has_valid:
        ax2.plot(epochs_range, history['valid_acc'], 'g-s', label='Val Accuracy', linewidth=2)
    ax2.set_title('Accuracy vs. Epochs', fontsize=12, fontweight='bold')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.grid(True, linestyle='--', alpha=0.6)
    ax2.legend()

    plt.suptitle('Railway Track Fault Classification - MLP Training Metrics', fontsize=14, fontweight='bold')
    plt.tight_layout()
    combined_path = output_dir / "training_metrics_combined.png"
    plt.savefig(combined_path, dpi=300)
    plt.close()
    print(f"[Saved] Combined metrics graph saved to: {combined_path.resolve()}")

    # 4. Confusion Matrix Heatmap
    plt.figure(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(cmap=plt.cm.Blues, values_format='d', ax=plt.gca())
    plt.title('Confusion Matrix (Test Dataset)', fontsize=13, fontweight='bold')
    plt.tight_layout()
    cm_path = output_dir / "confusion_matrix.png"
    plt.savefig(cm_path, dpi=300)
    plt.close()
    print(f"[Saved] Confusion matrix saved to: {cm_path.resolve()}")

    # 5. Text Classification Report File
    report_path = output_dir / "classification_report.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("=" * 65 + "\n")
        f.write("M.TECH DEEP LEARNING: RAILWAY TRACK FAULT CLASSIFICATION\n")
        f.write("MODEL: MULTILAYER PERCEPTRON (MLP / ANN)\n")
        f.write("=" * 65 + "\n\n")
        f.write(f"Total Training Time : {training_time:.2f} seconds ({training_time / 60.0:.2f} minutes)\n")
        f.write(f"Final Test Loss     : {test_loss:.4f}\n")
        f.write(f"Final Test Accuracy : {test_accuracy:.2f}%\n\n")
        f.write("--- CLASSIFICATION REPORT ---\n")
        f.write(report + "\n\n")
        f.write("--- CONFUSION MATRIX ---\n")
        f.write(str(cm) + "\n\n")
        f.write(f"Classes: {class_names}\n")
        f.write("=" * 65 + "\n")
    print(f"[Saved] Classification report saved to: {report_path.resolve()}")
    print("=" * 65)


# =============================================================================
# 8. MAIN PIPELINE
# =============================================================================
def main():
    print("=" * 65)
    print("RAILWAY TRACK FAULT IMAGE CLASSIFICATION (MLP / ANN)")
    print("=" * 65)

    # 1. Setup seed and device
    set_seed(42)
    device = get_device()

    # 2. Detect dataset path automatically
    dataset_root = detect_dataset_root()

    # 3. Parameters as specified in requirements
    IMAGE_SIZE = (64, 64)
    INPUT_DIM = 3 * IMAGE_SIZE[0] * IMAGE_SIZE[1]  # 3 * 64 * 64 = 12,288
    BATCH_SIZE = 32
    EPOCHS = 10
    LEARNING_RATE = 0.001

    # 4. Load datasets
    train_loader, valid_loader, test_loader, class_names = prepare_data_loaders(
        dataset_root=dataset_root,
        img_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE
    )
    num_classes = len(class_names)

    # 5. Build MLP Model
    model = RailwayMLP(input_dim=INPUT_DIM, num_classes=num_classes)
    model = model.to(device)

    print("\n" + "=" * 65)
    print("MODEL ARCHITECTURE (MLP / ANN)")
    print("=" * 65)
    print(model)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total Trainable Parameters: {trainable_params:,}")
    print("=" * 65)

    # 6. Loss Function & Optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # 7. Train Model
    history, training_time = train_model(
        model=model,
        train_loader=train_loader,
        valid_loader=valid_loader,
        criterion=criterion,
        optimizer=optimizer,
        device=device,
        epochs=epochs
    )

    # 8. Evaluate on Test Dataset
    test_loss, test_accuracy, cm, report, _, _ = evaluate_model(
        model=model,
        test_loader=test_loader,
        criterion=criterion,
        device=device,
        class_names=class_names
    )

    # 9. Save Evaluation Graphs & Reports
    save_artifacts(
        history=history,
        cm=cm,
        class_names=class_names,
        report=report,
        test_loss=test_loss,
        test_accuracy=test_accuracy,
        training_time=training_time,
        output_dir=Path(".")
    )

    # 10. Save Model Weights
    model_save_path = "mlp_railway_model.pth"
    torch.save(model.state_dict(), model_save_path)
    print(f"\n[Saved] Trained model weights saved to '{Path(model_save_path).resolve()}'")

    # 11. Final Summary Display
    print("\n" + "=" * 65)
    print("FINAL SUMMARY DISPLAY")
    print("=" * 65)
    print(f"Total Training Time : {training_time:.2f} seconds ({training_time / 60.0:.2f} minutes)")
    print(f"Final Test Accuracy : {test_accuracy:.2f}%")
    print(f"Final Test Loss     : {test_loss:.4f}")
    print(f"Saved Model File    : {model_save_path}")
    print("=" * 65)


if __name__ == "__main__":
    main()
