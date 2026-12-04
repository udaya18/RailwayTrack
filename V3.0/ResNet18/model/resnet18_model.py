"""
ResNet18 Transfer Learning Model for Railway Track Fault Classification.
Saves weights to model/resnet18.pth and results to model/results/resnet18/.
"""

import torch.nn as nn
from torchvision import models

from transfer_trainer import run_transfer_training


def build_resnet18(num_classes: int = 2) -> nn.Module:
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def main() -> None:
    run_transfer_training(
        model_key="resnet18",
        model_name="ResNet18",
        description="18-layer Residual Network pretrained on ImageNet1K and fine-tuned for binary railway track fault classification.",
        architecture_overview="Conv7x7 + MaxPool → 4 Residual Stages (64, 128, 256, 512 channels) → Global AvgPool → Linear(512 → 2)",
        weights_filename="resnet18.pth",
        build_model_fn=build_resnet18,
    )


if __name__ == "__main__":
    main()
