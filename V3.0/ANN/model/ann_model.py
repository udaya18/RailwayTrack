"""
Artificial Neural Network (ANN) Architecture for Railway Track Fault Classification.
Trained from scratch on flattened 64x64x3 RGB images (no convolution or pretrained layers).
"""

import torch
import torch.nn as nn


class RailwayANN(nn.Module):
    """Feedforward ANN: 12,288 -> 256 (ReLU + Dropout 0.3) -> 128 (ReLU) -> 2."""

    def __init__(self, num_classes: int = 2) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 64 * 3, 256),
            nn.ReLU(),
            nn.Dropout(p=0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)
