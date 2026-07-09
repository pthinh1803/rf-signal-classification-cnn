"""Train TFDACA-Lite Net on an ImageFolder dataset."""

import argparse
import time
from pathlib import Path

import torch
from torch import nn

from .constants import CLASS_NAMES
from .data import build_dataloaders, normalized_class_weights
from .engine import run_epoch
from .model import RaCoMAdvanced
from .utils import save_json, select_device, set_global_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--activation", choices=("aconc", "relu"), default="aconc")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--min-learning-rate", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--dropout", type=float, default=0.4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--balanced-sampling", action="store_true")
    parser.add_argument(
        "--class-weighting",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_global_seed(args.seed)
    device = select_device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader, train_dataset, _ = build_dataloaders(
        args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        balanced_sampling=args.balanced_sampling,
        seed=args.seed,
    )
    model = RaCoMAdvanced(
        num_classes=len(CLASS_NAMES),
        activation=args.activation,
        dropout=args.dropout,
    ).to(device)

    weights = None
    if args.class_weighting:
        weights = normalized_class_weights(
            train_dataset.targets, len(CLASS_NAMES)
        ).to(device)
    criterion = nn.CrossEntropyLoss(
        weight=weights, label_smoothing=args.label_smoothing
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.min_learning_rate
    )

    print(f"device={device} parameters={model.num_parameters:,}")
    best_accuracy = -1.0
    history: list[dict[str, float | int]] = []
    started = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(
            model, train_loader, criterion, device, optimizer=optimizer
        )
        val_metrics = run_epoch(model, val_loader, criterion, device)
        learning_rate = optimizer.param_groups[0]["lr"]
        scheduler.step()

        row = {
            "epoch": epoch,
            "learning_rate": learning_rate,
            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
        }
        history.append(row)
        print(
            f"epoch={epoch:03d} "
            f"train_loss={train_metrics['loss']:.4f} "
            f"train_acc={train_metrics['accuracy']:.4f} "
            f"val_loss={val_metrics['loss']:.4f} "
            f"val_acc={val_metrics['accuracy']:.4f}"
        )

        checkpoint = {
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "epoch": epoch,
            "activation": args.activation,
            "dropout": args.dropout,
            "class_names": list(CLASS_NAMES),
            "val_accuracy": val_metrics["accuracy"],
        }
        torch.save(checkpoint, args.output_dir / "last.pt")
        if val_metrics["accuracy"] > best_accuracy:
            best_accuracy = val_metrics["accuracy"]
            torch.save(checkpoint, args.output_dir / "best.pt")

        save_json(args.output_dir / "history.json", history)

    summary = {
        "activation": args.activation,
        "parameters": model.num_parameters,
        "best_validation_accuracy": best_accuracy,
        "epochs": args.epochs,
        "elapsed_seconds": time.perf_counter() - started,
        "seed": args.seed,
    }
    save_json(args.output_dir / "summary.json", summary)


if __name__ == "__main__":
    main()

