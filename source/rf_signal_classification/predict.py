"""Predict the class probabilities for one spectrogram image."""

import argparse
from pathlib import Path

import torch
from PIL import Image

from .constants import CLASS_NAMES
from .data import build_transform
from .model import RaCoMAdvanced
from .utils import load_checkpoint, select_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


@torch.inference_mode()
def main() -> None:
    args = parse_args()
    device = select_device(args.device)
    checkpoint = load_checkpoint(args.checkpoint, device)
    class_names = checkpoint.get("class_names", list(CLASS_NAMES))
    model = RaCoMAdvanced(
        num_classes=len(class_names),
        activation=checkpoint.get("activation", "aconc"),
        dropout=float(checkpoint.get("dropout", 0.4)),
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    with Image.open(args.image) as source:
        image = source.convert("RGB")
    tensor = build_transform(training=False)(image).unsqueeze(0).to(device)
    probabilities = model(tensor).softmax(dim=1).squeeze(0)
    top_k = min(max(1, args.top_k), len(class_names))
    scores, indices = probabilities.topk(top_k)
    for score, index in zip(scores.tolist(), indices.tolist()):
        print(f"{class_names[index]}: {score:.4%}")


if __name__ == "__main__":
    main()

