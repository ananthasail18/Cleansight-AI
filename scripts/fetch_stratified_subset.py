"""Fetch a stratified train/val/test subset from Google Drive for local CPU benchmarking."""

from __future__ import annotations

from pathlib import Path
import sys

import gdown
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "datasets" / "raw"
ANNOT_DIR = PROJECT_ROOT / "datasets" / "annotations"
SPLIT_CSV = PROJECT_ROOT / "datasets" / "metadata" / "recommended_video_split.csv"

VIDEOS_URL = "https://drive.google.com/drive/folders/1W7hJtL9PXrNGqHoRaSKO4ED2P3Y4fhhs"
LABELS_URL = "https://drive.google.com/drive/folders/1odCPziWwOmjNAd0NCaXM1RmGXFbik7Oe"


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    ANNOT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(SPLIT_CSV)
    # Pick balanced stratified counts: train=16 (4+4+8), val=8 (2+2+4), test=12 (3+3+6)
    targets = {
        ("train", "static dumping"): 4,
        ("train", "dynamic dumping"): 4,
        ("train", "normal"): 8,
        ("val", "static dumping"): 2,
        ("val", "dynamic dumping"): 2,
        ("val", "normal"): 4,
        ("test", "static dumping"): 3,
        ("test", "dynamic dumping"): 3,
        ("test", "normal"): 6,
    }
    wanted_vids: list[str] = []
    for (sp, et), k in targets.items():
        sub = df[(df["recommended_split"] == sp) & (df["event_type"] == et)]
        wanted_vids.extend(sub["video_id"].head(k).tolist())

    wanted_set = set(wanted_vids)
    wanted_jsons = {Path(v).with_suffix(".json").name for v in wanted_set}

    print(f"Target stratified subset: {len(wanted_set)} videos.")
    v_list = gdown.download_folder(url=VIDEOS_URL, quiet=True, skip_download=True)
    l_list = gdown.download_folder(url=LABELS_URL, quiet=True, skip_download=True)

    downloaded_v = 0
    for f in v_list:
        if f.path in wanted_set:
            out_p = RAW_DIR / f.path
            if not out_p.exists():
                print(f"Downloading video {f.path}...")
                gdown.download(id=f.id, output=str(out_p), quiet=True)
                downloaded_v += 1

    downloaded_l = 0
    for f in l_list:
        if f.path in wanted_jsons:
            out_p = ANNOT_DIR / f.path
            if not out_p.exists():
                gdown.download(id=f.id, output=str(out_p), quiet=True)
                downloaded_l += 1

    print(f"Done! Downloaded {downloaded_v} new videos, {downloaded_l} new annotations.")


if __name__ == "__main__":
    main()
