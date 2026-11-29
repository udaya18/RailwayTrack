
import torch.nn as nn


def build_ann_model(input_size, num_classes):

    model = nn.Sequential(

        # Input layer and first hidden layer
        nn.Linear(input_size, 256),
        nn.LeakyReLU(0.1),
        nn.Dropout(0.3),

        # Second hidden layer
        nn.Linear(256, 128),
        nn.LeakyReLU(0.1),
        nn.Dropout(0.2),

        # Output layer
        nn.Linear(128, num_classes)

    )

    return model
