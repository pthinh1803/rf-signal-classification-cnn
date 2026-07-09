"""Shared training and inference loops."""

from collections.abc import Iterable

import torch
from torch import nn


def run_epoch(
    model: nn.Module,
    loader: Iterable,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    with torch.set_grad_enabled(training):
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, targets)
            if training:
                loss.backward()
                optimizer.step()

            batch_size = targets.size(0)
            total_loss += loss.item() * batch_size
            total_correct += (logits.argmax(dim=1) == targets).sum().item()
            total_samples += batch_size

    return {
        "loss": total_loss / max(1, total_samples),
        "accuracy": total_correct / max(1, total_samples),
    }


@torch.inference_mode()
def collect_predictions(
    model: nn.Module, loader: Iterable, device: torch.device
) -> tuple[list[int], list[int]]:
    model.eval()
    targets_all: list[int] = []
    predictions_all: list[int] = []
    for images, targets in loader:
        logits = model(images.to(device, non_blocking=True))
        predictions_all.extend(logits.argmax(dim=1).cpu().tolist())
        targets_all.extend(targets.tolist())
    return targets_all, predictions_all

