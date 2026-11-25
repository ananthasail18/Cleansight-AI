"""End-to-end Module 1 orchestration: video input -> YOLO11n -> ByteTrack -> visualization & exports."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any

import cv2
from tqdm.auto import tqdm

from src.detection.detector import YOLODetector
from src.preprocessing.video_reader import (
    VideoMetadata,
    VideoReader,
    discover_videos,
    inspect_video,
)
from src.tracking.bytetrack import ByteTracker
from src.tracking.trajectory import TrajectoryManager
from src.utils.config import CleanSightConfig
from src.utils.logger import ExperimentLogger, collect_hardware_info, get_logger


@dataclass
class VideoProcessingResult:
    """Artifacts and metrics generated from processing a single video."""

    video_id: str
    source_metadata: VideoMetadata
    frames_processed: int
    elapsed_seconds: float
    processing_fps: float
    unique_track_ids_total: int
    unique_track_ids_by_class: dict[str, int]
    detection_statistics: dict[str, Any]
    trajectory_summary: dict[str, Any]
    output_video_path: Path | None
    output_csv_path: Path | None
    output_video_verified: bool

    def to_experiment_record(self) -> dict[str, Any]:
        """Serialize run metrics for ExperimentLogger."""
        return {
            "video_id": self.video_id,
            "video_path": str(self.source_metadata.path),
            "source_resolution": [self.source_metadata.width, self.source_metadata.height],
            "source_width": self.source_metadata.width,
            "source_height": self.source_metadata.height,
            "source_fps": round(self.source_metadata.fps, 4),
            "source_frame_count": self.source_metadata.frame_count,
            "total_frames_processed": self.frames_processed,
            "elapsed_seconds": round(self.elapsed_seconds, 4),
            "processing_fps": round(self.processing_fps, 2),
            "unique_track_ids_total": self.unique_track_ids_total,
            "unique_track_ids_by_class": self.unique_track_ids_by_class,
            "detection_statistics": self.detection_statistics,
            "output_video_path": str(self.output_video_path) if self.output_video_path else None,
            "output_csv_path": str(self.output_csv_path) if self.output_csv_path else None,
            "output_video_verified": self.output_video_verified,
        }


def _create_video_writer(
    output_path: Path,
    fps: float,
    width: int,
    height: int,
    preferred_codec: str = "mp4v",
) -> cv2.VideoWriter:
    """Create a validated OpenCV VideoWriter preserving original FPS and resolution."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    codecs_to_try = [preferred_codec]
    for fallback in ("mp4v", "XVID", "MJPG"):
        if fallback not in codecs_to_try:
            codecs_to_try.append(fallback)

    for codec in codecs_to_try:
        fourcc = cv2.VideoWriter_fourcc(*codec)
        writer = cv2.VideoWriter(str(output_path), fourcc, float(fps), (int(width), int(height)))
        if writer.isOpened():
            return writer
        writer.release()

    raise RuntimeError(
        f"Could not open OpenCV VideoWriter for {output_path} with codecs {codecs_to_try}."
    )


def verify_exported_video(
    output_path: Path,
    expected_width: int,
    expected_height: int,
    expected_fps: float,
) -> bool:
    """Verify exported annotated video exists, is non-empty, playable, and preserves geometry."""
    if not output_path.exists() or output_path.stat().st_size == 0:
        return False
    meta = inspect_video(output_path)
    dims_match = (meta.width == expected_width) and (meta.height == expected_height)
    fps_match = abs(meta.fps - expected_fps) <= 0.1
    return dims_match and fps_match and meta.frame_count >= 1


class Module1Pipeline:
    """Modular pipeline for anonymous person and vehicle detection and tracking."""

    def __init__(
        self,
        config: CleanSightConfig | None = None,
        detector: YOLODetector | None = None,
        run_id: str | None = None,
    ) -> None:
        self.config = config or CleanSightConfig()
        self.config.ensure_directories()
        self.logger = get_logger("cleansight.pipeline")
        self.hardware = collect_hardware_info()
        self.detector = detector or YOLODetector(config=self.config.detection)
        self.experiment_logger = ExperimentLogger(config=self.config, run_id=run_id, logger=self.logger)

    def process_video(
        self,
        video_path: str | Path,
        max_frames: int | None = None,
        show_progress: bool = True,
        save_experiment: bool = True,
    ) -> VideoProcessingResult:
        """Process a single recorded CCTV video through YOLO11n + ByteTrack."""
        reader = VideoReader(
            video_path,
            supported_extensions=self.config.dataset.supported_extensions,
            max_frames=max_frames,
        )
        meta = reader.metadata
        tracker = ByteTracker(config=self.config.tracker, frame_rate=meta.fps)
        tracker.reset(frame_rate=meta.fps)

        trajectory_manager = TrajectoryManager(
            video_id=meta.video_id,
            config=self.config.trajectory,
        )

        # Feed ByteTrack detections down to track_low_thresh so Stage-2 low-confidence
        # association can recover occluded targets.
        inference_conf = min(
            self.config.detection.conf_threshold,
            self.config.tracker.track_low_thresh,
        )

        output_video_path: Path | None = None
        output_csv_path: Path | None = None
        writer: cv2.VideoWriter | None = None

        if self.config.export.save_video:
            output_video_path = (
                self.config.export.output_videos_dir / f"{meta.video_id}_tracked.mp4"
            )
            writer = _create_video_writer(
                output_path=output_video_path,
                fps=meta.fps,
                width=meta.width,
                height=meta.height,
                preferred_codec=self.config.export.video_codec,
            )

        total_expected = meta.frame_count if meta.frame_count > 0 else None
        if max_frames is not None and total_expected is not None:
            total_expected = min(total_expected, max_frames)

        frames_processed = 0
        start_time = time.perf_counter()

        try:
            with reader:
                iterator = tqdm(
                    reader,
                    total=total_expected,
                    desc=f"Tracking {meta.video_id}",
                    unit="frame",
                    disable=not show_progress,
                )
                for frame_number, timestamp_sec, frame_bgr in iterator:
                    raw_detections = self.detector.detect(
                        frame_bgr,
                        conf_threshold=inference_conf,
                    )
                    active_tracks = tracker.update(raw_detections, frame_number=frame_number)

                    primary_detections = raw_detections.filter_by_confidence(
                        self.config.detection.conf_threshold
                    )
                    trajectory_manager.update(
                        frame_number=frame_number,
                        timestamp=timestamp_sec,
                        active_tracks=active_tracks,
                        raw_detections=primary_detections,
                    )

                    frames_processed += 1
                    elapsed_so_far = max(1e-6, time.perf_counter() - start_time)
                    current_proc_fps = frames_processed / elapsed_so_far

                    if writer is not None:
                        annotated = trajectory_manager.draw_annotations(
                            frame_bgr=frame_bgr,
                            active_tracks=active_tracks,
                            frame_number=frame_number,
                            total_frames=meta.frame_count,
                            processing_fps=current_proc_fps,
                            device_label=self.hardware["gpu_name"],
                        )
                        writer.write(annotated)
        finally:
            if writer is not None:
                writer.release()

        total_elapsed = max(1e-6, time.perf_counter() - start_time)
        processing_fps = frames_processed / total_elapsed

        if frames_processed == 0:
            raise RuntimeError(f"Zero frames were processed for video: {meta.path}")

        output_video_verified = False
        if output_video_path is not None and self.config.export.verify_exported_video:
            output_video_verified = verify_exported_video(
                output_path=output_video_path,
                expected_width=meta.width,
                expected_height=meta.height,
                expected_fps=meta.fps,
            )
            if not output_video_verified:
                raise RuntimeError(f"Exported video verification failed: {output_video_path}")

        if self.config.export.save_csv:
            output_csv_path = (
                self.config.export.output_tracking_dir / f"{meta.video_id}_tracking.csv"
            )
            trajectory_manager.export_csv(output_csv_path)

        summary = trajectory_manager.get_summary()
        result = VideoProcessingResult(
            video_id=meta.video_id,
            source_metadata=meta,
            frames_processed=frames_processed,
            elapsed_seconds=total_elapsed,
            processing_fps=processing_fps,
            unique_track_ids_total=summary["unique_track_ids_total"],
            unique_track_ids_by_class=summary["unique_track_ids_by_class"],
            detection_statistics=summary["detection_statistics"],
            trajectory_summary=summary["trajectory_summary"],
            output_video_path=output_video_path,
            output_csv_path=output_csv_path,
            output_video_verified=output_video_verified,
        )
        self.experiment_logger.log_video_run(result.to_experiment_record())
        if save_experiment:
            self.experiment_logger.save()

        return result

    def process_dataset(
        self,
        selected_videos: list[str] | None = None,
        max_videos: int | None = None,
        max_frames_per_video: int | None = None,
        show_progress: bool = True,
    ) -> list[VideoProcessingResult]:
        """Process configured selection of videos from dataset.raw_dir and save experiment report."""
        videos = discover_videos(
            dataset_dir=self.config.dataset.raw_dir,
            selected_videos=selected_videos or self.config.dataset.selected_videos,
            supported_extensions=self.config.dataset.supported_extensions,
        )
        if not videos:
            raise FileNotFoundError(
                f"No supported videos found in {self.config.dataset.raw_dir}. "
                "Place original MIVIA-IWDD clips there or configure selected_videos."
            )

        if max_videos is not None:
            videos = videos[:max_videos]

        results: list[VideoProcessingResult] = []
        for idx, video_path in enumerate(videos):
            is_last = idx == len(videos) - 1
            results.append(
                self.process_video(
                    video_path=video_path,
                    max_frames=max_frames_per_video,
                    show_progress=show_progress,
                    save_experiment=is_last,
                )
            )
        return results
