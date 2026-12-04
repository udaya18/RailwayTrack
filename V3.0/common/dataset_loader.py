"""Common dataset loader for V3.0 Railway Track Fault Image Classification."""

from pathlib import Path
from torch.utils.data import DataLoader
from torchvision import datasets


def create_dataloaders(
    dataset_dir: str | Path,
    train_transform,
    eval_transform,
    batch_size: int = 32,
):
    root = Path(dataset_dir)
    train_ds = datasets.ImageFolder(root / "train", transform=train_transform)
    valid_ds = datasets.ImageFolder(root / "valid", transform=eval_transform)
    test_ds = datasets.ImageFolder(root / "test", transform=eval_transform)

    assert train_ds.class_to_idx == valid_ds.class_to_idx == test_ds.class_to_idx, (
        f"Class mapping mismatch: {train_ds.class_to_idx} vs {valid_ds.class_to_idx} vs {test_ds.class_to_idx}"
    )

    return (
        DataLoader(train_ds, batch_size=batch_size, shuffle=True),
        DataLoader(valid_ds, batch_size=batch_size, shuffle=False),
        DataLoader(test_ds, batch_size=batch_size, shuffle=False),
        train_ds.classes,
        train_ds.class_to_idx,
    )
