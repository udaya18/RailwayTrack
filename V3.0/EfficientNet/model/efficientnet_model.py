"""
EfficientNet-B0 Transfer Learning Model for Railway Track Fault Classification.
Saves weights to model/efficientnet_b0.pth and results to model/results/efficientnet_b0/.
"""

import torch.nn as nn
from torchvision import models

from transfer_trainer import run_transfer_training


def build_efficientnet_b0(num_classes: int = 2) -> nn.Module:
    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    return model


def main() -> None:
    run_transfer_training(
        model_key="efficientnet_b0",
        model_name="EfficientNet-B0",
        description="Compound-scaled mobile inverted bottleneck CNN pretrained on ImageNet1K for railway track fault detection.",
        architecture_overview="Stem Conv3x3 → MBConv Stages (16 → 1280 channels) → AvgPool → Dropout(0.2) → Linear(1280 → 2)",
        weights_filename="efficientnet_b0.pth",
        build_model_fn=build_efficientnet_b0,
    )


if __name__ == "__main__":
    main()
