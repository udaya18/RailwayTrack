
import os
import torch
import numpy as np

from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


# CONFIGURATION
DATASET_PATH = r"D:\DL Project\Railway_DL\RailwayTrackFault"

DATA_PERCENT = 5
IMAGE_SIZE = 64
BATCH_SIZE = 64


def load_dataset():

    tfm = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.Lambda(lambda img: img.convert("RGB")),
        transforms.ToTensor(),
        transforms.Normalize(
            (0.5, 0.5, 0.5),
            (0.5, 0.5, 0.5)
        )
    ])

    train_set = datasets.ImageFolder(
        os.path.join(DATASET_PATH, "train"),
        transform=tfm
    )

    test_set = datasets.ImageFolder(
        os.path.join(DATASET_PATH, "test"),
        transform=tfm
    )

    classes = train_set.classes

    if len(classes) < 2:
        raise ValueError("At least two classes are required.")

    if test_set.classes != classes:
        raise ValueError("Train and test classes do not match.")

    # Select a random percentage from every class
    def select_indices(dataset):

        selected = []

        for class_index in range(len(classes)):

            class_indices = [
                i for i, label in enumerate(dataset.targets)
                if label == class_index
            ]

            n = max(
                1,
                int(len(class_indices) * DATA_PERCENT / 100)
            )

            order = torch.randperm(len(class_indices))[:n]

            selected.extend([
                class_indices[i] for i in order.tolist()
            ])

        return selected

    train_indices = select_indices(train_set)
    test_indices = select_indices(test_set)

    # Convert images into NumPy arrays
    def convert_to_numpy(dataset, indices):

        loader = DataLoader(
            Subset(dataset, indices),
            batch_size=BATCH_SIZE,
            shuffle=False
        )

        images_list = []
        labels_list = []

        for images, labels in loader:

            # Flatten RGB images
            images = images.reshape(images.size(0), -1)

            images_list.append(images)
            labels_list.append(labels)

        X = torch.cat(images_list).numpy().astype(np.float32)
        y = torch.cat(labels_list).numpy().astype(np.int64)

        return X, y

    X_train, y_train = convert_to_numpy(
        train_set, train_indices
    )

    X_test, y_test = convert_to_numpy(
        test_set, test_indices
    )

    print("\nRAILWAY DATASET PREPROCESSING")
    print("Training samples:", len(X_train))
    print("Testing samples:", len(X_test))
    print("Classes:", classes)
    print("Input features:", X_train.shape[1])

    return X_train, X_test, y_train, y_test, classes


# Load data when this module is imported
X_train, X_test, y_train, y_test, classes = load_dataset()
