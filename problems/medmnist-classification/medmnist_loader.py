"""
MedMNIST DataLoader for DermaMNIST, TissueMNIST, and OrganSMNIST.

Aligned with SOTA preprocessing (MedViTV2):
- 224x224 resolution (MedMNIST natively supports 28/64/128/224)
- Training augmentation: RandomResizedCrop + AugMix + RandomHorizontalFlip
- Test/Val: Resize + ToTensor + Normalize
- Normalize(mean=[.5], std=[.5]) for input in [-1, 1]
- Grayscale images (TissueMNIST) converted to 3 channels via as_rgb=True

Usage:
    from medmnist_loader import get_medmnist_loaders

    train_loader, val_loader, test_loader = get_medmnist_loaders(
        dataset="dermamnist",
        batch_size=128,
        download=True,
        size=224,
    )
"""

import os
import torch
from torch.utils.data import DataLoader
from torchvision import transforms

# Default root: <this_file_dir>/data/
_DEFAULT_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

# MedMNIST official normalization (ToTensor scales to [0,1]; Normalize maps to ~[-1,1])
MEDMNIST_MEAN = (0.5, 0.5, 0.5)
MEDMNIST_STD = (0.5, 0.5, 0.5)

# Default MedMNIST image size (224x224 for SOTA performance)
MEDMNIST_IMAGE_SIZE = 224

# Valid sizes supported by MedMNIST dataset constructors
VALID_SIZES = (28, 64, 128, 224)

# Dataset metadata: num_classes, in_channels (1 or 3)
DATASET_INFO = {
    "dermamnist": {"num_classes": 7, "in_channels": 3},
    "tissuemnist": {"num_classes": 8, "in_channels": 1},
    "organsmnist": {"num_classes": 11, "in_channels": 1},
    "retinamnist": {"num_classes": 5, "in_channels": 3},
    "breastmnist": {"num_classes": 2, "in_channels": 1},
}


def get_medmnist_loaders(
    dataset: str,
    batch_size: int = 128,
    download: bool = True,
    root: str = None,
    num_workers: int = 4,
    size: int = MEDMNIST_IMAGE_SIZE,
):
    """
    Get train, validation, and test loaders for MedMNIST.

    Args:
        dataset: "dermamnist", "tissuemnist", or "organsmnist"
        batch_size: Batch size for training
        download: Whether to download dataset if not present
        root: Root directory for MedMNIST data (default: <this_file_dir>/data/)
        num_workers: DataLoader workers (default: 4)
        size: Image resolution (28, 64, 128, or 224). Default: 224

    Returns:
        tuple: (train_loader, val_loader, test_loader)
    """
    if root is None:
        root = _DEFAULT_ROOT
        os.makedirs(root, exist_ok=True)

    dataset_lower = dataset.lower()
    if dataset_lower not in DATASET_INFO:
        raise ValueError(
            f"Unknown dataset '{dataset}'. Supported: dermamnist, tissuemnist, organsmnist, retinamnist, breastmnist"
        )

    if size not in VALID_SIZES:
        raise ValueError(
            f"Invalid size {size}. Must be one of {VALID_SIZES}"
        )

    # Train transforms: augmentation pipeline aligned with MedViTV2 (SOTA)
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(size),
        transforms.AugMix(severity=3, mixture_width=3, alpha=0.4),
        transforms.RandomHorizontalFlip(p=0.4),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEDMNIST_MEAN, std=MEDMNIST_STD),
    ])

    # Test/Val transforms: just resize and normalize
    eval_transform = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEDMNIST_MEAN, std=MEDMNIST_STD),
    ])

    if dataset_lower == "dermamnist":
        from medmnist import DermaMNIST

        train_dataset = DermaMNIST(
            split="train",
            root=root,
            download=download,
            transform=train_transform,
            as_rgb=True,
            size=size,
        )
        val_dataset = DermaMNIST(
            split="val",
            root=root,
            download=download,
            transform=eval_transform,
            as_rgb=True,
            size=size,
        )
        test_dataset = DermaMNIST(
            split="test",
            root=root,
            download=download,
            transform=eval_transform,
            as_rgb=True,
            size=size,
        )
    elif dataset_lower == "tissuemnist":
        from medmnist import TissueMNIST

        train_dataset = TissueMNIST(
            split="train",
            root=root,
            download=download,
            transform=train_transform,
            as_rgb=True,
            size=size,
        )
        val_dataset = TissueMNIST(
            split="val",
            root=root,
            download=download,
            transform=eval_transform,
            as_rgb=True,
            size=size,
        )
        test_dataset = TissueMNIST(
            split="test",
            root=root,
            download=download,
            transform=eval_transform,
            as_rgb=True,
            size=size,
        )
    elif dataset_lower == "organsmnist":
        from medmnist import OrganSMNIST

        train_dataset = OrganSMNIST(
            split="train",
            root=root,
            download=download,
            transform=train_transform,
            as_rgb=True,
            size=size,
        )
        val_dataset = OrganSMNIST(
            split="val",
            root=root,
            download=download,
            transform=eval_transform,
            as_rgb=True,
            size=size,
        )
        test_dataset = OrganSMNIST(
            split="test",
            root=root,
            download=download,
            transform=eval_transform,
            as_rgb=True,
            size=size,
        )
    elif dataset_lower == "retinamnist":
        from medmnist import RetinaMNIST

        train_dataset = RetinaMNIST(
            split="train",
            root=root,
            download=download,
            transform=train_transform,
            as_rgb=True,
            size=size,
        )
        val_dataset = RetinaMNIST(
            split="val",
            root=root,
            download=download,
            transform=eval_transform,
            as_rgb=True,
            size=size,
        )
        test_dataset = RetinaMNIST(
            split="test",
            root=root,
            download=download,
            transform=eval_transform,
            as_rgb=True,
            size=size,
        )
    elif dataset_lower == "breastmnist":
        from medmnist import BreastMNIST

        train_dataset = BreastMNIST(
            split="train",
            root=root,
            download=download,
            transform=train_transform,
            as_rgb=True,
            size=size,
        )
        val_dataset = BreastMNIST(
            split="val",
            root=root,
            download=download,
            transform=eval_transform,
            as_rgb=True,
            size=size,
        )
        test_dataset = BreastMNIST(
            split="test",
            root=root,
            download=download,
            transform=eval_transform,
            as_rgb=True,
            size=size,
        )
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")

    persistent = num_workers > 0

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=persistent,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=persistent,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=persistent,
    )

    return train_loader, val_loader, test_loader


def get_dataset_info(dataset: str, size: int = MEDMNIST_IMAGE_SIZE) -> dict:
    """Return num_classes, in_channels, and image_size for a dataset."""
    info = DATASET_INFO.get(dataset.lower(), {"num_classes": 10, "in_channels": 3})
    info = dict(info)  # Copy to avoid mutating module-level DATASET_INFO
    info.setdefault("image_size", size)
    return info
