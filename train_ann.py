
import time
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader, TensorDataset

from sklearn.metrics import (
    classification_report,
    confusion_matrix
)

from preprocessing import (
    X_train, X_test,
    y_train, y_test,
    classes
)

from ann_model import build_ann_model


# HYPERPARAMETERS
EPOCHS = 5
LEARNING_RATE = 0.001
BATCH_SIZE = 64

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)


# ----------------------------------
# CONVERT DATA
# ----------------------------------

X_train_tensor = torch.tensor(
    X_train, dtype=torch.float32
)

X_test_tensor = torch.tensor(
    X_test, dtype=torch.float32
)

y_train_tensor = torch.tensor(
    y_train, dtype=torch.long
)

y_test_tensor = torch.tensor(
    y_test, dtype=torch.long
)


# ----------------------------------
# DATA LOADER
# ----------------------------------

train_dataset = TensorDataset(
    X_train_tensor,
    y_train_tensor
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)


# ----------------------------------
# BUILD MODEL
# ----------------------------------

input_size = X_train.shape[1]
num_classes = len(classes)

model = build_ann_model(
    input_size,
    num_classes
).to(device)

print("\nANN MODEL")
print(model)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.SGD(
    model.parameters(),
    lr=LEARNING_RATE
)


# ----------------------------------
# TRAINING
# ----------------------------------

def train_model():

    losses = []
    accuracies = []

    print("\nANN TRAINING STARTED")

    for epoch in range(EPOCHS):

        model.train()

        total_loss = 0
        correct = 0
        total = 0

        for images, labels in train_loader:

            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(images)

            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

            predictions = torch.argmax(
                outputs, dim=1
            )

            correct += (
                predictions == labels
            ).sum().item()

            total += labels.size(0)

        epoch_loss = total_loss / len(train_loader)
        epoch_accuracy = correct / total

        losses.append(epoch_loss)
        accuracies.append(epoch_accuracy)

        print(
            f"Epoch {epoch + 1}/{EPOCHS}: "
            f"Loss={epoch_loss:.4f}, "
            f"Accuracy={epoch_accuracy:.4f}"
        )

    print("\nANN TRAINING COMPLETED!")

    return losses, accuracies


# ----------------------------------
# TESTING
# ----------------------------------

def evaluate_model():

    model.eval()

    predictions_list = []
    actual_list = []

    with torch.no_grad():

        for start in range(
            0, len(X_test_tensor), BATCH_SIZE
        ):

            images = X_test_tensor[
                start:start + BATCH_SIZE
            ].to(device)

            labels = y_test_tensor[
                start:start + BATCH_SIZE
            ].to(device)

            outputs = model(images)

            predictions = torch.argmax(
                outputs, dim=1
            )

            predictions_list.extend(
                predictions.cpu().numpy()
            )

            actual_list.extend(
                labels.cpu().numpy()
            )

    accuracy = np.mean(
        np.array(predictions_list) ==
        np.array(actual_list)
    )

    print("\nANN TESTING RESULTS")
    print("-------------------")

    print("Test samples:", len(actual_list))

    print(
        f"Test Accuracy: {accuracy * 100:.2f}%"
    )

    print("\nCLASSIFICATION REPORT")

    print(
        classification_report(
            actual_list,
            predictions_list,
            labels=list(range(len(classes))),
            target_names=classes,
            zero_division=0
        )
    )

    cm = confusion_matrix(
        actual_list,
        predictions_list,
        labels=list(range(len(classes)))
    )

    print("\nCONFUSION MATRIX")
    print(cm)

    return cm


# ----------------------------------
# TRAINING GRAPHS
# ----------------------------------

def plot_training(losses, accuracies):

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)

    plt.plot(losses, marker="o")

    plt.title("ANN Training Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid()

    plt.subplot(1, 2, 2)

    plt.plot(
        [a * 100 for a in accuracies],
        marker="o",
        color="green"
    )

    plt.title("ANN Training Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.grid()

    plt.tight_layout()

    plt.savefig("railway_ann_training.png")

    plt.show()


# ----------------------------------
# CONFUSION MATRIX
# ----------------------------------

def plot_confusion(cm):

    plt.figure(figsize=(7, 6))

    plt.imshow(
        cm,
        interpolation="nearest",
        cmap="Blues"
    )

    plt.title("Railway ANN Confusion Matrix")
    plt.colorbar()

    positions = np.arange(len(classes))

    plt.xticks(
        positions,
        classes,
        rotation=45
    )

    plt.yticks(
        positions,
        classes
    )

    plt.xlabel("Predicted")
    plt.ylabel("Actual")

    for i in range(cm.shape[0]):

        for j in range(cm.shape[1]):

            plt.text(
                j, i,
                str(cm[i, j]),
                ha="center",
                va="center"
            )

    plt.tight_layout()

    plt.savefig("railway_ann_confusion_matrix.png")

    plt.show()


# ----------------------------------
# SAVE MODEL
# ----------------------------------

def save_model():

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "classes": classes,
            "input_size": input_size
        },
        "railway_ann.pth"
    )

    print("\nANN MODEL SAVED!")
    print("File: railway_ann.pth")


# ----------------------------------
# MAIN
# ----------------------------------

if __name__ == "__main__":

    start_time = time.time()

    print("\nANN DATASET INFORMATION")

    print("Training samples:", len(X_train))
    print("Testing samples:", len(X_test))
    print("Classes:", classes)

    losses, accuracies = train_model()

    cm = evaluate_model()

    plot_training(
        losses,
        accuracies
    )

    plot_confusion(cm)

    save_model()

    end_time = time.time()

    print(
        f"\nTotal Execution Time: "
        f"{end_time - start_time:.2f} seconds"
    )

    print("\nANN IMPLEMENTATION COMPLETED!")
