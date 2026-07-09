"""Dataset validation, transforms, and data loader construction."""

from pathlib import Path

import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, transforms

from .constants import CLASS_NAMES, IMAGE_SIZE, NORMALIZE_MEAN, NORMALIZE_STD


class RandomTimeShift:
    """Shift a tensor horizontally without wrapping pixels around."""

    def __init__(self, max_fraction: float = 0.1) -> None:
        if not 0 <= max_fraction <= 1:
            raise ValueError("max_fraction must be between 0 and 1")
        self.max_fraction = max_fraction

    def __call__(self, image: torch.Tensor) -> torch.Tensor:
        max_pixels = int(image.shape[-1] * self.max_fraction)
        if max_pixels == 0:
            return image
        shift = int(torch.randint(-max_pixels, max_pixels + 1, (1,)).item())
        if shift == 0:
            return image

        shifted = torch.roll(image, shifts=shift, dims=-1)
        if shift > 0:
            shifted[..., :shift] = 0
        else:
            shifted[..., shift:] = 0
        return shifted


def build_transform(training: bool) -> transforms.Compose:
    steps: list[object] = [
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
    ]
    if training:
        steps.extend(
            (
                RandomTimeShift(max_fraction=0.1),
                transforms.RandomErasing(
                    p=0.25,
                    scale=(0.02, 0.12),
                    ratio=(0.5, 2.0),
                    value=0,
                ),
            )
        )
    steps.append(transforms.Normalize(NORMALIZE_MEAN, NORMALIZE_STD))
    return transforms.Compose(steps)


def _validate_classes(dataset: datasets.ImageFolder, split: str) -> None:
    expected = list(CLASS_NAMES)
    if dataset.classes != expected:
        raise ValueError(
            f"{split} classes do not match the expected labels. "
            f"Expected {expected}, found {dataset.classes}."
        )


def _balanced_sampler(
    targets: list[int], num_classes: int, seed: int
) -> WeightedRandomSampler:
    counts = torch.bincount(torch.tensor(targets), minlength=num_classes).float()
    class_weights = counts.clamp_min(1).reciprocal()
    sample_weights = class_weights[torch.tensor(targets)]
    generator = torch.Generator().manual_seed(seed)
    return WeightedRandomSampler(
        sample_weights,
        num_samples=len(sample_weights),
        replacement=True,
        generator=generator,
    )


def build_dataloaders(
    data_dir: Path,
    batch_size: int,
    num_workers: int,
    balanced_sampling: bool,
    seed: int,
) -> tuple[DataLoader, DataLoader, datasets.ImageFolder, datasets.ImageFolder]:
    train_dataset = datasets.ImageFolder(
        data_dir / "train", transform=build_transform(training=True)
    )
    val_dataset = datasets.ImageFolder(
        data_dir / "val", transform=build_transform(training=False)
    )
    _validate_classes(train_dataset, "train")
    _validate_classes(val_dataset, "val")

    sampler = None
    shuffle = True
    if balanced_sampling:
        sampler = _balanced_sampler(train_dataset.targets, len(CLASS_NAMES), seed)
        shuffle = False

    common = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": torch.cuda.is_available(),
        "persistent_workers": num_workers > 0,
    }
    train_loader = DataLoader(
        train_dataset, shuffle=shuffle, sampler=sampler, **common
    )
    val_loader = DataLoader(val_dataset, shuffle=False, **common)
    return train_loader, val_loader, train_dataset, val_dataset


def build_validation_loader(
    data_dir: Path, batch_size: int, num_workers: int
) -> tuple[DataLoader, datasets.ImageFolder]:
    dataset = datasets.ImageFolder(
        data_dir / "val", transform=build_transform(training=False)
    )
    _validate_classes(dataset, "val")
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
    )
    return loader, dataset


def normalized_class_weights(targets: list[int], num_classes: int) -> torch.Tensor:
    counts = torch.bincount(torch.tensor(targets), minlength=num_classes).float()
    weights = counts.clamp_min(1).reciprocal()
    return weights / weights.sum() * num_classes

