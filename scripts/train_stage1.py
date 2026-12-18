"""CLI for R0-R4 Stage 1 training & D11 per-modality/day-night evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.action.trainer import train_and_evaluate


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & evaluate Stage 1 IWDD models (R0 / R1-R4).")
    parser.add_argument(
        "--arch",
        choices=("baseline", "spotter"),
        default="spotter",
        help="baseline = CleanSightNet (R0); spotter = Frozen ResNet18 + Motion Diff + Modality Router + Window Labels (R1-R4).",
    )
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--num-frames", type=int, default=32)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--cache-features", action="store_true", help="Cache frozen ResNet18 features once for fast CPU training.")
    args = parser.parse_args()

    res = train_and_evaluate(
        arch=args.arch,
        raw_dir=PROJECT_ROOT / "datasets" / "raw",
        annotations_dir=PROJECT_ROOT / "datasets" / "annotations",
        split_csv=PROJECT_ROOT / "datasets" / "metadata" / "recommended_video_split.csv",
        output_dir=PROJECT_ROOT / "outputs",
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        num_frames=args.num_frames,
        pretrained=not args.no_pretrained,
        cache_features=args.cache_features,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
