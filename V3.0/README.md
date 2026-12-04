# Railway Track Fault Image Classification — V3.0

**V3.0** implements, trains, and evaluates five deep-learning architectures on the Railway Track Fault dataset (`Defective` vs. `Non defective`):

1. **ANN** (`ANN/`) — 64×64×3 flattened feedforward network (`12,288 → 256 → Dropout(0.3) → 128 → 2`)
2. **CNN** (`CNN/`) — 2-layer PyTorch CNN (`224×224` RGB)
3. **ResNet18** (`ResNet18/`) — Pretrained ImageNet1K ResNet18 transfer learning
4. **EfficientNet** (`EfficientNet/`) — Pretrained ImageNet1K EfficientNet-B0 transfer learning
5. **ConvNeXt** (`ConvNeXt/`) — Pretrained ImageNet1K ConvNeXt-Tiny transfer learning

## Structure

```text
V3.0/
├── README.md
├── requirements.txt
├── common/
│   ├── dataset_loader.py
│   ├── preprocessing.py
│   ├── metrics.py
│   └── visualization.py
├── ANN/         (model/, training/, evaluation/, results/)
├── CNN/         (model/, training/, evaluation/, results/)
├── ResNet18/    (model/, training/, evaluation/, results/)
├── EfficientNet/(model/, training/, evaluation/, results/)
└── ConvNeXt/    (model/, training/, evaluation/, results/)
```

## Setup & Execution (Windows)

```bat
cd /d D:\Project\RailwayTrackGit\V3.0
pip install -r requirements.txt
```
