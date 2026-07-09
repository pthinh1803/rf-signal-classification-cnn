"""Evaluate a trained checkpoint and export classification artifacts."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
)

from .constants import CLASS_NAMES
from .data import build_validation_loader
from .engine import collect_predictions
from .model import RaCoMAdvanced
from .utils import load_checkpoint, save_json, select_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = select_device(args.device)
    checkpoint = load_checkpoint(args.checkpoint, device)
    class_names = checkpoint.get("class_names", list(CLASS_NAMES))
    if class_names != list(CLASS_NAMES):
        raise ValueError("Checkpoint class order does not match this project.")

    model = RaCoMAdvanced(
        num_classes=len(class_names),
        activation=checkpoint.get("activation", "aconc"),
        dropout=float(checkpoint.get("dropout", 0.4)),
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])

    loader, _ = build_validation_loader(
        args.data_dir, args.batch_size, args.num_workers
    )
    targets, predictions = collect_predictions(model, loader, device)
    report = classification_report(
        targets,
        predictions,
        labels=list(range(len(class_names))),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(
        targets, predictions, labels=list(range(len(class_names)))
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    save_json(args.output_dir / "classification_report.json", report)
    save_json(
        args.output_dir / "metrics.json",
        {
            "accuracy": accuracy_score(targets, predictions),
            "samples": len(targets),
            "checkpoint": str(args.checkpoint),
        },
    )

    figure, axis = plt.subplots(figsize=(11, 9))
    ConfusionMatrixDisplay(matrix, display_labels=class_names).plot(
        ax=axis, cmap="Blues", xticks_rotation=45, colorbar=False
    )
    figure.tight_layout()
    figure.savefig(args.output_dir / "confusion_matrix.png", dpi=180)
    plt.close(figure)

    print(f"accuracy={accuracy_score(targets, predictions):.4f}")


if __name__ == "__main__":
    main()

