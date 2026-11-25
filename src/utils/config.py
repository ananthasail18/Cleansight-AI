"""Configuration schemas and defaults for CleanSight AI Module 1."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch

SUPPORTED_VIDEO_EXTENSIONS: tuple[str, ...] = (".mp4", ".avi", ".mov", ".mkv")

# Verified against Ultralytics COCO 2017 class mapping (coco.yaml).
COCO_TARGET_CLASS_MAP: dict[int, str] = {
    0: "person",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}

# COCO classes sometimes confused with carried/dropped bags; used ONLY for
# documenting pretrained limitations when evaluating garbage bag coverage.
COCO_PROXY_BAG_CLASS_MAP: dict[int, str] = {
    24: "backpack",
    26: "handbag",
    28: "suitcase",
}

TARGET_CLASS_NAMES: tuple[str, ...] = ("person", "car", "motorcycle", "bus", "truck")


def resolve_project_root(start_path: str | Path | None = None) -> Path:
    """Resolve the CleanSight AI project root directory."""
    if start_path is not None:
        return Path(start_path).expanduser().resolve()
    return Path(__file__).resolve().parents[2]


@dataclass
class DatasetConfig:
    """Dataset location and MIVIA-IWDD version guardrails."""

    name: str = "MIVIA-IWDD"
    version: str = "original-400"
    expected_positive_videos: int = 200
    expected_negative_videos: int = 200
    expected_total_videos: int = 400
    raw_dir: Path = Path("datasets/raw")
    processed_dir: Path = Path("datasets/processed")
    annotations_dir: Path = Path("datasets/annotations")
    supported_extensions: tuple[str, ...] = SUPPORTED_VIDEO_EXTENSIONS
    selected_videos: list[str] | None = None
    allow_non_standard_count: bool = True

    def validate(self) -> None:
        """Validate dataset policy constraints."""
        if self.version != "original-400":
            raise ValueError(
                f"Module 1 primary experiments require 'original-400' MIVIA-IWDD, got {self.version!r}."
            )
        if self.expected_positive_videos + self.expected_negative_videos != self.expected_total_videos:
            raise ValueError("Expected positive + negative video counts must equal expected_total_videos.")


@dataclass
class DetectionConfig:
    """YOLO11n object detection settings."""

    model_name: str = "yolo11n"
    model_version: str = "YOLO11n (COCO pretrained)"
    weights_path: str = "yolo11n.pt"
    custom_weights_path: str | None = None
    target_classes: tuple[str, ...] = TARGET_CLASS_NAMES
    class_id_map: dict[int, str] = field(default_factory=lambda: dict(COCO_TARGET_CLASS_MAP))
    proxy_bag_class_map: dict[int, str] = field(default_factory=lambda: dict(COCO_PROXY_BAG_CLASS_MAP))
    conf_threshold: float = 0.25
    iou_threshold: float = 0.45
    imgsz: int = 640
    device: str = "auto"
    use_half_on_cuda: bool = True
    max_det: int = 300

    def resolve_device(self) -> str:
        """Resolve execution device without assuming local NVIDIA GPU availability."""
        if self.device != "auto":
            return self.device
        return "cuda:0" if torch.cuda.is_available() else "cpu"


@dataclass
class TrackerConfig:
    """ByteTrack multi-object tracking configuration."""

    algorithm: str = "ByteTrack"
    track_high_thresh: float = 0.25
    track_low_thresh: float = 0.10
    new_track_thresh: float = 0.25
    track_buffer: int = 30
    match_thresh: float = 0.80
    second_match_thresh: float = 0.50
    unconfirmed_match_thresh: float = 0.70
    fuse_score: bool = True
    class_aware: bool = True
    min_box_area: float = 10.0

    def validate(self) -> None:
        """Validate ByteTrack threshold invariants."""
        if not (0.0 < self.track_low_thresh <= self.track_high_thresh <= 1.0):
            raise ValueError(
                "Tracker thresholds must satisfy 0 < track_low_thresh <= track_high_thresh <= 1."
            )
        if self.track_buffer < 1:
            raise ValueError("track_buffer must be >= 1.")


@dataclass
class TrajectoryConfig:
    """Trajectory history and visualization settings."""

    max_history_points: int = 60
    anchor_point: str = "bottom_center"  # "center" or "bottom_center"
    draw_boxes: bool = True
    draw_trajectories: bool = True
    draw_hud: bool = True
    box_thickness: int = 2
    trail_thickness: int = 2
    font_scale: float = 0.55

    def validate(self) -> None:
        """Validate trajectory rendering parameters."""
        if self.anchor_point not in {"center", "bottom_center"}:
            raise ValueError("anchor_point must be 'center' or 'bottom_center'.")
        if self.max_history_points < 2:
            raise ValueError("max_history_points must be >= 2.")


@dataclass
class ExportConfig:
    """Output paths and export formats for annotated videos, CSVs, and logs."""

    output_videos_dir: Path = Path("outputs/videos")
    output_tracking_dir: Path = Path("outputs/tracking")
    output_reports_dir: Path = Path("outputs/reports")
    experiments_dir: Path = Path("experiments")
    video_codec: str = "mp4v"
    save_video: bool = True
    save_csv: bool = True
    verify_exported_video: bool = True


@dataclass
class PrivacyConfig:
    """Explicit privacy-by-design invariants enforced in Module 1."""

    anonymous_ids_only: bool = True
    facial_recognition_enabled: bool = False
    biometric_storage_enabled: bool = False
    cross_camera_matching_enabled: bool = False
    aadhaar_integration_enabled: bool = False
    auto_penalty_enabled: bool = False
    reset_ids_per_video: bool = True

    def validate(self) -> None:
        """Ensure privacy guardrails cannot be disabled."""
        if not self.anonymous_ids_only or not self.reset_ids_per_video:
            raise ValueError("Module 1 requires temporary per-video anonymous IDs only.")
        if any(
            [
                self.facial_recognition_enabled,
                self.biometric_storage_enabled,
                self.cross_camera_matching_enabled,
                self.aadhaar_integration_enabled,
                self.auto_penalty_enabled,
            ]
        ):
            raise ValueError("Biometrics, facial recognition, identity matching, and auto-penalties are forbidden.")


@dataclass
class CleanSightConfig:
    """Top-level configuration container for CleanSight AI Module 1."""

    project_root: Path = field(default_factory=resolve_project_root)
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    tracker: TrackerConfig = field(default_factory=TrackerConfig)
    trajectory: TrajectoryConfig = field(default_factory=TrajectoryConfig)
    export: ExportConfig = field(default_factory=ExportConfig)
    privacy: PrivacyConfig = field(default_factory=PrivacyConfig)

    def __post_init__(self) -> None:
        self.project_root = Path(self.project_root).expanduser().resolve()
        self.resolve_paths()
        self.validate()

    def resolve_paths(self) -> None:
        """Resolve relative dataset and output paths against project_root."""
        for obj, attr in [
            (self.dataset, "raw_dir"),
            (self.dataset, "processed_dir"),
            (self.dataset, "annotations_dir"),
            (self.export, "output_videos_dir"),
            (self.export, "output_tracking_dir"),
            (self.export, "output_reports_dir"),
            (self.export, "experiments_dir"),
        ]:
            current = Path(getattr(obj, attr))
            if not current.is_absolute():
                setattr(obj, attr, (self.project_root / current).resolve())

    def validate(self) -> None:
        """Validate all sub-configurations."""
        self.dataset.validate()
        self.tracker.validate()
        self.trajectory.validate()
        self.privacy.validate()

    def ensure_directories(self) -> None:
        """Create required project directories if missing."""
        for directory in (
            self.dataset.raw_dir,
            self.dataset.processed_dir,
            self.dataset.annotations_dir,
            self.export.output_videos_dir,
            self.export.output_tracking_dir,
            self.export.output_reports_dir,
            self.export.experiments_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to JSON-safe dictionary."""

        def _convert(value: Any) -> Any:
            if isinstance(value, Path):
                return str(value)
            if isinstance(value, dict):
                return {str(k): _convert(v) for k, v in value.items()}
            if isinstance(value, (list, tuple)):
                return [_convert(v) for v in value]
            return value

        return _convert(asdict(self))
