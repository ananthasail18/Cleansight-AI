"""Tests for CleanSight AI Module 1."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import nbformat
import numpy as np
import pandas as pd
import pytest
import torch

from src.detection.detector import FrameDetections, YOLODetector
from src.pipeline import Module1Pipeline
from src.preprocessing.video_reader import (
    VideoReader,
    discover_videos,
    inspect_mivia_iwdd_dataset,
    inspect_video,
    validate_video_path,
)
from src.tracking.bytetrack import ByteTracker
from src.tracking.trajectory import TRACKING_CSV_COLUMNS, get_track_color
from src.utils.config import (
    COCO_PROXY_BAG_CLASS_MAP,
    COCO_TARGET_CLASS_MAP,
    CleanSightConfig,
    DatasetConfig,
    DetectionConfig,
    ExportConfig,
    PrivacyConfig,
    TrackerConfig,
)


class _FakeTensor:
    def __init__(self, arr: np.ndarray) -> None:
        self._arr = np.asarray(arr, dtype=np.float32)

    def detach(self) -> _FakeTensor:
        return self

    def cpu(self) -> _FakeTensor:
        return self

    def numpy(self) -> np.ndarray:
        return self._arr


class _FakeYOLOModel:
    """Deterministic stub simulating Ultralytics YOLO predictions from color-coded boxes."""

    def __init__(self) -> None:
        self.names = {
            **COCO_TARGET_CLASS_MAP,
            **COCO_PROXY_BAG_CLASS_MAP,
        }

    def predict(self, source: np.ndarray, conf: float = 0.25, classes=None, **kwargs):
        # Detect bright green rectangles as "person" (class 0) and bright red as "car" (class 2).
        # Detect dark gray rectangles as COCO proxy "backpack" (class 24) when probing all classes.
        boxes = []
        confs = []
        cls_ids = []

        # Person: BGR (0, 220, 0)
        green_mask = (source[:, :, 1] > 180) & (source[:, :, 0] < 60) & (source[:, :, 2] < 60)
        if np.any(green_mask):
            num_labels, _, stats, _ = cv2.connectedComponentsWithStats(green_mask.astype(np.uint8))
            for idx in range(1, num_labels):
                x, y, w, h, area = stats[idx]
                if area >= 80:
                    score = 0.88
                    if score >= conf and (classes is None or 0 in classes):
                        boxes.append([x, y, x + w, y + h])
                        confs.append(score)
                        cls_ids.append(0)

        # Low-confidence occluded person simulation: BGR (0, 110, 0)
        dim_green_mask = (
            (source[:, :, 1] >= 90)
            & (source[:, :, 1] <= 140)
            & (source[:, :, 0] < 40)
            & (source[:, :, 2] < 40)
        )
        if np.any(dim_green_mask):
            num_labels, _, stats, _ = cv2.connectedComponentsWithStats(dim_green_mask.astype(np.uint8))
            for idx in range(1, num_labels):
                x, y, w, h, area = stats[idx]
                if area >= 80:
                    score = 0.16
                    if score >= conf and (classes is None or 0 in classes):
                        boxes.append([x, y, x + w, y + h])
                        confs.append(score)
                        cls_ids.append(0)

        # Car: BGR (0, 0, 220)
        red_mask = (source[:, :, 2] > 180) & (source[:, :, 0] < 60) & (source[:, :, 1] < 60)
        if np.any(red_mask):
            num_labels, _, stats, _ = cv2.connectedComponentsWithStats(red_mask.astype(np.uint8))
            for idx in range(1, num_labels):
                x, y, w, h, area = stats[idx]
                if area >= 80:
                    score = 0.91
                    if score >= conf and (classes is None or 2 in classes):
                        boxes.append([x, y, x + w, y + h])
                        confs.append(score)
                        cls_ids.append(2)

        # Proxy bag: BGR (180, 180, 40) -> backpack (class 24)
        cyan_mask = (source[:, :, 0] > 150) & (source[:, :, 1] > 150) & (source[:, :, 2] < 60)
        if np.any(cyan_mask):
            num_labels, _, stats, _ = cv2.connectedComponentsWithStats(cyan_mask.astype(np.uint8))
            for idx in range(1, num_labels):
                x, y, w, h, area = stats[idx]
                if area >= 50:
                    score = 0.35
                    if score >= conf and (classes is None or 24 in classes):
                        boxes.append([x, y, x + w, y + h])
                        confs.append(score)
                        cls_ids.append(24)

        if not boxes:
            return [SimpleNamespace(boxes=None)]

        return [SimpleNamespace(boxes=_FakeBoxContainer(boxes, confs, cls_ids))]


class _FakeBoxContainer:
    def __init__(self, boxes, confs, cls_ids) -> None:
        self.xyxy = _FakeTensor(np.asarray(boxes, dtype=np.float32))
        self.conf = _FakeTensor(np.asarray(confs, dtype=np.float32))
        self.cls = _FakeTensor(np.asarray(cls_ids, dtype=np.float32))
        self._n = len(boxes)

    def __len__(self) -> int:
        return self._n


def _write_synthetic_video(
    output_path: Path,
    width: int = 640,
    height: int = 360,
    fps: float = 20.0,
    num_frames: int = 30,
    codec: str = "mp4v",
) -> Path:
    """Create a synthetic multi-person + car video with brief occlusion for pipeline tests."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*codec),
        fps,
        (width, height),
    )
    assert writer.isOpened(), f"Failed to open writer for {output_path}"

    for fidx in range(num_frames):
        frame = np.full((height, width, 3), 30, dtype=np.uint8)

        # Person 1: moves steadily right; frames 12..14 partially occluded (low-conf dim green)
        p1_x = 50 + fidx * 10
        p1_color = (0, 110, 0) if 12 <= fidx <= 14 else (0, 220, 0)
        cv2.rectangle(frame, (p1_x, 120), (p1_x + 36, 230), p1_color, -1)

        # Person 2: moves steadily left; frames 16..18 completely occluded (omitted)
        if not (16 <= fidx <= 18):
            p2_x = 520 - fidx * 8
            cv2.rectangle(frame, (p2_x, 140), (p2_x + 34, 240), (0, 220, 0), -1)

        # Car: moves right along bottom road lane
        car_x = 80 + fidx * 12
        cv2.rectangle(frame, (car_x, 260), (car_x + 110, 325), (0, 0, 220), -1)

        # Stationary object resembling a bag (for proxy bag evaluation test)
        cv2.rectangle(frame, (300, 290), (324, 315), (180, 180, 40), -1)

        writer.write(frame)

    writer.release()
    return output_path


def test_config_validation_and_privacy_guardrails(tmp_path: Path) -> None:
    cfg = CleanSightConfig(project_root=tmp_path)
    assert cfg.dataset.version == "original-400"
    assert cfg.detection.resolve_device() in {"cpu", "cuda:0"}

    with pytest.raises(ValueError):
        CleanSightConfig(project_root=tmp_path, dataset=DatasetConfig(version="mivia-500"))

    with pytest.raises(ValueError):
        CleanSightConfig(
            project_root=tmp_path,
            tracker=TrackerConfig(track_low_thresh=0.5, track_high_thresh=0.25),
        )

    with pytest.raises(ValueError):
        CleanSightConfig(
            project_root=tmp_path,
            privacy=PrivacyConfig(facial_recognition_enabled=True),
        )


def test_video_reader_validation_and_formats(tmp_path: Path) -> None:
    mp4_path = _write_synthetic_video(tmp_path / "clip.mp4", num_frames=10, fps=25.0, codec="mp4v")
    avi_path = _write_synthetic_video(tmp_path / "clip.avi", num_frames=8, fps=15.0, codec="MJPG")

    meta_mp4 = inspect_video(mp4_path)
    assert meta_mp4.width == 640
    assert meta_mp4.height == 360
    assert abs(meta_mp4.fps - 25.0) < 0.05
    assert meta_mp4.frame_count == 10

    meta_avi = inspect_video(avi_path)
    assert meta_avi.extension == ".avi"
    assert meta_avi.width == 640

    bad_file = tmp_path / "not_a_video.txt"
    bad_file.write_text("hello", encoding="utf-8")
    with pytest.raises(ValueError):
        validate_video_path(bad_file)

    with pytest.raises(FileNotFoundError):
        validate_video_path(tmp_path / "missing.mp4")

    frames_seen = []
    with VideoReader(mp4_path) as reader:
        for fnum, ts, frame in reader:
            frames_seen.append((fnum, ts, frame.shape))
    assert len(frames_seen) == 10
    assert frames_seen[0][0] == 0
    assert frames_seen[0][1] == 0.0


def test_mivia_iwdd_dataset_audit_and_version_warning(tmp_path: Path) -> None:
    raw_dir = tmp_path / "datasets" / "raw"
    ann_dir = tmp_path / "datasets" / "annotations"
    raw_dir.mkdir(parents=True)
    ann_dir.mkdir(parents=True)

    empty_audit = inspect_mivia_iwdd_dataset(raw_dir, ann_dir)
    assert empty_audit["version_status"] == "empty_dataset_directory"

    # Simulate 500 empty placeholder .mp4 files to confirm mismatch guard works
    for i in range(500):
        (raw_dir / f"vid_{i:03d}.mp4").write_bytes(b"")
    (ann_dir / "vid_000.json").write_text(
        json.dumps({"Dumping": True, "DumpingDetails": {"Timestamp": 4.2}}),
        encoding="utf-8",
    )

    audit_500 = inspect_mivia_iwdd_dataset(raw_dir, ann_dir, expected_total_videos=400)
    assert audit_500["total_videos_found"] == 500
    assert audit_500["version_status"] == "detected_500_video_version_mismatch"
    assert audit_500["annotation_files_found"] == 1
    assert "Dumping" in audit_500["annotation_samples"][0]["top_level_keys"]


def test_bytetrack_multi_object_class_isolation_and_occlusion() -> None:
    tracker = ByteTracker(
        config=TrackerConfig(
            track_high_thresh=0.25,
            track_low_thresh=0.10,
            new_track_thresh=0.25,
            track_buffer=30,
            match_thresh=0.80,
            class_aware=True,
        ),
        frame_rate=30.0,
    )

    # Frame 0..5: 2 people and 1 car moving smoothly
    id_history_p1 = []
    id_history_p2 = []
    id_history_car = []

    for fidx in range(12):
        boxes = []
        confs = []
        cids = []
        cnames = []

        # Person 1: frames 5..6 drop to low-confidence 0.15 (ByteTrack Stage-2 recovery)
        p1_x = 50.0 + fidx * 6.0
        boxes.append([p1_x, 100.0, p1_x + 40.0, 220.0])
        confs.append(0.15 if fidx in (5, 6) else 0.90)
        cids.append(0)
        cnames.append("person")

        # Person 2: completely missing on frames 6..7 (Kalman lost-track recovery)
        if fidx not in (6, 7):
            p2_x = 300.0 + fidx * 5.0
            boxes.append([p2_x, 110.0, p2_x + 40.0, 230.0])
            confs.append(0.88)
            cids.append(0)
            cnames.append("person")

        # Car: moves right overlapping near Person 1 X-range at different height/class
        car_x = 45.0 + fidx * 6.0
        boxes.append([car_x, 120.0, car_x + 90.0, 210.0])
        confs.append(0.92)
        cids.append(2)
        cnames.append("car")

        dets = FrameDetections(
            xyxy=np.asarray(boxes, dtype=np.float32),
            confidences=np.asarray(confs, dtype=np.float32),
            class_ids=np.asarray(cids, dtype=np.int32),
            class_names=cnames,
        )
        tracks = tracker.update(dets, frame_number=fidx)
        for tr in tracks:
            if tr.class_name == "car":
                id_history_car.append(tr.track_id)
            elif tr.bbox_xyxy[0] < 200:
                id_history_p1.append(tr.track_id)
            else:
                id_history_p2.append(tr.track_id)

    assert len(set(id_history_p1)) == 1, f"Person 1 ID changed during low-conf stage: {id_history_p1}"
    assert len(set(id_history_p2)) == 1, f"Person 2 ID changed after brief occlusion: {id_history_p2}"
    assert len(set(id_history_car)) == 1, f"Car ID changed: {id_history_car}"
    assert len({id_history_p1[0], id_history_p2[0], id_history_car[0]}) == 3

    # Verify reset enforces per-video anonymous ID isolation
    tracker.reset()
    assert tracker.frame_id == 0
    assert tracker._id_counter == 0


def test_detector_garbage_bag_limitation_probe(tmp_path: Path) -> None:
    video_path = _write_synthetic_video(tmp_path / "raw" / "sample.mp4", num_frames=10)
    detector = YOLODetector(config=DetectionConfig(device="cpu"), model=_FakeYOLOModel())

    report = detector.evaluate_garbage_bag_detection(video_path, max_frames=5, sample_stride=1)
    assert report["frames_evaluated"] == 5
    assert "backpack" in report["proxy_bag_detections"]
    assert report["coverage_analysis"]["dedicated_garbage_classes_present"] == []
    assert len(report["coverage_analysis"]["pretrained_limitations"]) >= 3


def test_end_to_end_pipeline_on_synthetic_video(tmp_path: Path) -> None:
    video_path = _write_synthetic_video(
        tmp_path / "datasets" / "raw" / "iwdd_synthetic_001.mp4",
        width=640,
        height=360,
        fps=20.0,
        num_frames=30,
    )

    cfg = CleanSightConfig(
        project_root=tmp_path,
        dataset=DatasetConfig(raw_dir=tmp_path / "datasets" / "raw"),
        detection=DetectionConfig(device="cpu", conf_threshold=0.25),
        tracker=TrackerConfig(track_high_thresh=0.25, track_low_thresh=0.10, track_buffer=30),
        export=ExportConfig(save_video=True, save_csv=True, verify_exported_video=True),
    )
    detector = YOLODetector(config=cfg.detection, model=_FakeYOLOModel())
    pipeline = Module1Pipeline(config=cfg, detector=detector, run_id="test_run_001")

    discovered = discover_videos(cfg.dataset.raw_dir)
    assert discovered == [video_path.resolve()]

    result = pipeline.process_video(video_path, show_progress=False, save_experiment=True)

    assert result.frames_processed == 30
    assert result.output_video_verified is True
    assert result.output_video_path is not None and result.output_video_path.exists()
    assert result.output_csv_path is not None and result.output_csv_path.exists()

    # Verify exported video preserves resolution and FPS and is playable
    out_meta = inspect_video(result.output_video_path)
    assert out_meta.width == 640
    assert out_meta.height == 360
    assert abs(out_meta.fps - 20.0) < 0.05
    assert out_meta.frame_count == 30

    # Verify CSV schema and multi-class tracking consistency
    df = pd.read_csv(result.output_csv_path)
    assert tuple(df.columns) == TRACKING_CSV_COLUMNS
    assert set(df["object_class"].unique()) == {"person", "car"}
    assert result.unique_track_ids_by_class.get("person", 0) == 2
    assert result.unique_track_ids_by_class.get("car", 0) == 1
    assert get_track_color(1) == get_track_color(1)
    assert get_track_color(1) != get_track_color(2)

    # Verify experiment logs and summary report files
    exp_json = cfg.export.experiments_dir / "test_run_001.json"
    rep_json = cfg.export.output_reports_dir / "test_run_001_summary.json"
    rep_csv = cfg.export.output_reports_dir / "test_run_001_summary.csv"
    assert exp_json.exists()
    assert rep_json.exists()
    assert rep_csv.exists()

    payload = json.loads(exp_json.read_text(encoding="utf-8"))
    assert payload["model"]["model_name"] == "yolo11n"
    assert payload["tracker_configuration"]["algorithm"] == "ByteTrack"
    assert payload["video_runs"][0]["total_frames_processed"] == 30


def test_colab_notebook_valid_schema() -> None:
    nb_path = Path(__file__).resolve().parents[1] / "notebooks" / "01_anonymous_tracking.ipynb"
    assert nb_path.exists()
    nb = nbformat.read(nb_path, as_version=4)
    nbformat.validate(nb)
    all_source = "\n".join(cell["source"] for cell in nb["cells"])
    assert "google.colab" in all_source
    assert "drive.mount" in all_source
    assert "torch.cuda.is_available()" in all_source
    assert "inspect_mivia_iwdd_dataset" in all_source
    assert "Module1Pipeline" in all_source
