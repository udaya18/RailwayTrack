"""
ConvNeXt-Tiny Transfer Learning Model for Railway Track Fault Classification.
Freezes the pretrained ImageNet1K feature backbone and trains the classifier head
for fast CPU training. Saves weights to model/convnext_tiny.pth and results to
model/results/convnext_tiny/.
"""

import torch.nn as nn
from torchvision import models

from transfer_trainer import run_transfer_training


def build_convnext_tiny(num_classes: int = 2) -> nn.Module:
    model = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
    # Freeze pretrained backbone so only the classifier head is trained
    for param in model.features.parameters():
        param.requires_grad = False
    in_features = model.classifier[2].in_features
    model.classifier[2] = nn.Linear(in_features, num_classes)
    return model


def main() -> None:
    run_transfer_training(
        model_key="convnext_tiny",
        model_name="ConvNeXt-Tiny",
        description="Pretrained ImageNet1K ConvNeXt-Tiny with frozen feature backbone and trainable classifier head for fast railway track fault classification.",
        architecture_overview="Frozen ConvNeXt-Tiny Backbone (768-d) → LayerNorm → Linear(768 → 2)",
        weights_filename="convnext_tiny.pth",
        build_model_fn=build_convnext_tiny,
        max_epochs=10,
        initial_lr=0.001,
    )


if __name__ == "__main__":
    main()
