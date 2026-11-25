"""Video preprocessing and MIVIA-IWDD dataset inspection utilities."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Iterator

import cv2
import numpy as np

from src.utils.config import SUPPORTED_VIDEO_EXTENSIONS


@dataclass(frozen=True)
class VideoMetadata:
    """Immutable metadata extracted from a recorded CCTV video."""

    video_id: str
    path: Path
    extension: str
    width: int
    height: int
    fps: float
    frame_count: int
    duration_sec: float
    fourcc: str

    def to_dict(self) -> dict[str, Any]:
        """Convert metadata to a JSON-serializable dictionary."""
        return {
            "video_id": self.video_id,
            "path": str(self.path),
            "extension": self.extension,
            "width": self.width,
            "height": self.height,
            "fps": round(self.fps, 4),
            "frame_count": self.frame_count,
            "duration_sec": round(self.duration_sec, 4),
            "fourcc": self.fourcc,
        }


def _decode_fourcc(fourcc_int: int) -> str:
    """Decode OpenCV integer FOURCC code into printable string."""
    chars = [chr((fourcc_int >> (8 * i)) & 0xFF) for i in range(4)]
    decoded = "".join(c if 32 <= ord(c) <= 126 else "?" for c in chars)
    return decoded.strip() or "unknown"


def validate_video_path(
    video_path: str | Path,
    supported_extensions: tuple[str, ...] = SUPPORTED_VIDEO_EXTENSIONS,
) -> Path:
    """Validate that a video path exists, is a file, and uses a supported extension."""
    path = Path(video_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Video file not found: {path}")
    if not path.is_file():
        raise ValueError(f"Video path is not a file: {path}")

    allowed = {ext.lower() for ext in supported_extensions}
    if path.suffix.lower() not in allowed:
        raise ValueError(
            f"Unsupported video format {path.suffix!r} for {path.name}. "
            f"Supported formats: {sorted(allowed)}"
        )
    return path


def inspect_video(
    video_path: str | Path,
    supported_extensions: tuple[str, ...] = SUPPORTED_VIDEO_EXTENSIONS,
    fallback_fps: float | None = None,
) -> VideoMetadata:
    """Open a video read-only and extract validated FPS, resolution, and frame count."""
    path = validate_video_path(video_path, supported_extensions=supported_extensions)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"OpenCV could not open video file: {path}")

    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fourcc = _decode_fourcc(int(cap.get(cv2.CAP_PROP_FOURCC)))

        ok, first_frame = cap.read()
        if not ok or first_frame is None:
            raise RuntimeError(f"Video opened but contains no readable frames: {path}")

        if width <= 0 or height <= 0:
            height, width = first_frame.shape[:2]

        if not np.isfinite(fps) or fps <= 0.0:
            if fallback_fps is not None and fallback_fps > 0.0:
                fps = float(fallback_fps)
            else:
                raise ValueError(f"Invalid FPS ({fps}) reported by video metadata: {path}")

        duration_sec = (frame_count / fps) if frame_count > 0 else 0.0
    finally:
        cap.release()

    return VideoMetadata(
        video_id=path.stem,
        path=path,
        extension=path.suffix.lower(),
        width=width,
        height=height,
        fps=fps,
        frame_count=frame_count,
        duration_sec=duration_sec,
        fourcc=fourcc,
    )


class VideoReader:
    """Read-only OpenCV frame iterator yielding (frame_number, timestamp_sec, frame_bgr)."""

    def __init__(
        self,
        video_path: str | Path,
        supported_extensions: tuple[str, ...] = SUPPORTED_VIDEO_EXTENSIONS,
        fallback_fps: float | None = None,
        max_frames: int | None = None,
    ) -> None:
        self.metadata = inspect_video(
            video_path,
            supported_extensions=supported_extensions,
            fallback_fps=fallback_fps,
        )
        self.max_frames = max_frames
        self._cap: cv2.VideoCapture | None = None

    def __enter__(self) -> VideoReader:
        self._cap = cv2.VideoCapture(str(self.metadata.path))
        if not self._cap.isOpened():
            raise RuntimeError(f"Failed to reopen video for reading: {self.metadata.path}")
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def close(self) -> None:
        """Release underlying OpenCV capture handle."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __iter__(self) -> Iterator[tuple[int, float, np.ndarray]]:
        """Yield 0-based frame_number, timestamp in seconds, and BGR image array."""
        own_capture = self._cap is None
        cap = self._cap if self._cap is not None else cv2.VideoCapture(str(self.metadata.path))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video for iteration: {self.metadata.path}")

        frame_number = 0
        try:
            while True:
                if self.max_frames is not None and frame_number >= self.max_frames:
                    break
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                timestamp_sec = round(frame_number / self.metadata.fps, 6)
                yield frame_number, timestamp_sec, frame
                frame_number += 1
        finally:
            if own_capture:
                cap.release()


def discover_videos(
    dataset_dir: str | Path,
    selected_videos: list[str] | None = None,
    supported_extensions: tuple[str, ...] = SUPPORTED_VIDEO_EXTENSIONS,
) -> list[Path]:
    """Discover or resolve configurable video selections inside a dataset directory."""
    root = Path(dataset_dir).expanduser().resolve()
    allowed = {ext.lower() for ext in supported_extensions}

    if selected_videos:
        resolved: list[Path] = []
        for item in selected_videos:
            candidate = Path(item).expanduser()
            if not candidate.is_absolute():
                candidate = root / candidate
            resolved.append(validate_video_path(candidate, supported_extensions=supported_extensions))
        return resolved

    if not root.exists():
        raise FileNotFoundError(f"Dataset directory does not exist: {root}")

    videos = [
        p.resolve()
        for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in allowed
    ]
    return sorted(videos)


def inspect_mivia_iwdd_dataset(
    raw_dir: str | Path,
    annotations_dir: str | Path | None = None,
    expected_total_videos: int = 400,
    supported_extensions: tuple[str, ...] = SUPPORTED_VIDEO_EXTENSIONS,
    sample_annotation_limit: int = 3,
) -> dict[str, Any]:
    """Inspect existing MIVIA-IWDD videos and annotations without modifying or inventing files."""
    raw_path = Path(raw_dir).expanduser().resolve()
    ann_path = Path(annotations_dir).expanduser().resolve() if annotations_dir is not None else None
    allowed = {ext.lower() for ext in supported_extensions}

    if not raw_path.exists():
        return {
            "raw_dir": str(raw_path),
            "exists": False,
            "total_videos_found": 0,
            "expected_total_videos": expected_total_videos,
            "version_status": "missing_directory",
            "warnings": [f"Dataset directory does not exist: {raw_path}"],
            "videos_by_extension": {},
            "videos_by_subfolder": {},
            "annotation_files_found": 0,
            "annotation_samples": [],
        }

    video_files = sorted(
        p for p in raw_path.rglob("*") if p.is_file() and p.suffix.lower() in allowed
    )
    ext_counts = Counter(p.suffix.lower() for p in video_files)
    subfolder_counts = Counter(
        p.relative_to(raw_path).parts[0] if len(p.relative_to(raw_path).parts) > 1 else "."
        for p in video_files
    )

    ann_extensions = {".json", ".txt", ".csv", ".xml", ".yaml", ".yml"}
    search_roots = [raw_path]
    if ann_path is not None and ann_path.exists() and ann_path != raw_path:
        search_roots.append(ann_path)

    annotation_files: list[Path] = []
    for base in search_roots:
        for p in sorted(base.rglob("*")):
            if p.is_file() and p.suffix.lower() in ann_extensions and p.name != ".gitkeep":
                annotation_files.append(p)

    annotation_samples: list[dict[str, Any]] = []
    for sample_file in annotation_files[:sample_annotation_limit]:
        sample_info: dict[str, Any] = {
            "path": str(sample_file),
            "extension": sample_file.suffix.lower(),
        }
        try:
            text = sample_file.read_text(encoding="utf-8", errors="replace")
            if sample_file.suffix.lower() == ".json":
                parsed = json.loads(text)
                sample_info["top_level_keys"] = (
                    list(parsed.keys()) if isinstance(parsed, dict) else type(parsed).__name__
                )
                sample_info["preview"] = parsed
            else:
                lines = text.splitlines()[:5]
                sample_info["preview_lines"] = lines
        except Exception as exc:
            sample_info["read_error"] = str(exc)
        annotation_samples.append(sample_info)

    warnings: list[str] = []
    total_found = len(video_files)
    if total_found == 0:
        version_status = "empty_dataset_directory"
        warnings.append(
            "No videos found in raw_dir. Place the original 400-video MIVIA-IWDD dataset here."
        )
    elif total_found == expected_total_videos:
        version_status = "matches_original_400"
    elif total_found == 500:
        version_status = "detected_500_video_version_mismatch"
        warnings.append(
            "Detected 500 videos, which matches the newer Mivia-IWDD-500 release rather than "
            "the original 400-video dataset required for primary Module 1 experiments."
        )
    else:
        version_status = "partial_or_custom_count"
        warnings.append(
            f"Found {total_found} video(s); original MIVIA-IWDD contains {expected_total_videos} "
            "(200 positive + 200 negative). Verify dataset subset or split before benchmarking."
        )

    return {
        "raw_dir": str(raw_path),
        "exists": True,
        "total_videos_found": total_found,
        "expected_total_videos": expected_total_videos,
        "version_status": version_status,
        "warnings": warnings,
        "videos_by_extension": dict(ext_counts),
        "videos_by_subfolder": dict(subfolder_counts),
        "annotation_files_found": len(annotation_files),
        "annotation_samples": annotation_samples,
    }
