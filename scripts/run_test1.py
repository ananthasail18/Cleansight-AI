"""CLI entry point for CleanSight AI Test 1 (Trigger -> Backtrack -> Best-Shot)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.action.dumping_trigger import DumpingTrigger
from src.forensics.test1_runner import Test1Pipeline
from src.utils.config import CleanSightConfig


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CleanSight AI Test 1 Pipeline.")
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        help="Split name from recommended_video_split.csv (default: test; falls back to all local videos if none match).",
    )
    parser.add_argument(
        "--all-local",
        action="store_true",
        help="Run on all videos in datasets/raw/ regardless of split.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Optional path to trained CleanSightNet .pt checkpoint.",
    )
    parser.add_argument(
        "--max-videos",
        type=int,
        default=None,
        help="Optional cap on number of videos to evaluate.",
    )
    args = parser.parse_args()

    config = CleanSightConfig(project_root=PROJECT_ROOT)
    trigger = DumpingTrigger(checkpoint_path=args.checkpoint)
    pipeline = Test1Pipeline(config=config, trigger=trigger)

    split_arg = None if args.all_local else args.split
    summary = pipeline.run_batch(split_name=split_arg, max_videos=args.max_videos)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
