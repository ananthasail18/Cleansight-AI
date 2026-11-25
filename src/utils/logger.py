"""Structured logging and experiment tracking for CleanSight AI Module 1."""

from __future__ import annotations

import json
import logging
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import pandas as pd
import torch
import ultralytics

from .config import CleanSightConfig


def get_logger(
    name: str = "cleansight",
    log_file: str | Path | None = None,
    level: int = logging.INFO,
) -> logging.Logger:
    """Create or retrieve a configured console/file logger."""
    logger = logging.getLogger(name)
    logger.setLevel(level)

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    if not logger.handlers:
        stream_handler = logging.StreamHandler(sys.stdout)
        stream_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)

    if log_file is not None:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        resolved = str(log_path.resolve())
        existing_files = {
            getattr(h, "baseFilename", None)
            for h in logger.handlers
            if isinstance(h, logging.FileHandler)
        }
        if resolved not in existing_files:
            file_handler = logging.FileHandler(log_path, encoding="utf-8")
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)

    logger.propagate = False
    return logger


def collect_hardware_info() -> dict[str, Any]:
    """Inspect runtime CPU/GPU hardware and library versions safely."""
    cuda_available = torch.cuda.is_available()
    gpu_name = (
        torch.cuda.get_device_name(0)
        if cuda_available
        else "CPU (No CUDA GPU detected)"
    )
    gpu_count = torch.cuda.device_count() if cuda_available else 0
    return {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "cuda_available": cuda_available,
        "gpu_count": gpu_count,
        "gpu_name": gpu_name,
        "ultralytics_version": ultralytics.__version__,
        "opencv_version": cv2.__version__,
        "pandas_version": pd.__version__,
    }


class ExperimentLogger:
    """Records Module 1 runs, hardware details, tracker config, and metrics."""

    def __init__(
        self,
        config: CleanSightConfig,
        run_id: str | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self.config = config
        self.run_id = run_id or datetime.now(timezone.utc).strftime("run_%Y%m%dT%H%M%SZ")
        self.created_at_utc = datetime.now(timezone.utc).isoformat()
        self.hardware = collect_hardware_info()
        self.video_records: list[dict[str, Any]] = []
        self.notes: list[str] = []

        log_path = self.config.export.experiments_dir / f"{self.run_id}.log"
        self.logger = logger or get_logger("cleansight.experiment", log_file=log_path)

    def add_note(self, note: str) -> None:
        """Attach an operational or limitation note to the experiment payload."""
        self.notes.append(note)
        self.logger.info("Note: %s", note)

    def log_video_run(self, record: dict[str, Any]) -> None:
        """Record metrics from one processed video."""
        self.video_records.append(record)
        self.logger.info(
            "Processed video_id=%s | frames=%s | proc_fps=%.2f | unique_tracks=%s | gpu=%s",
            record.get("video_id"),
            record.get("total_frames_processed"),
            float(record.get("processing_fps", 0.0)),
            record.get("unique_track_ids_total"),
            self.hardware["gpu_name"],
        )

    def build_payload(self) -> dict[str, Any]:
        """Build complete structured experiment report dictionary."""
        total_frames = sum(int(r.get("total_frames_processed", 0)) for r in self.video_records)
        total_elapsed = sum(float(r.get("elapsed_seconds", 0.0)) for r in self.video_records)
        aggregate_fps = (total_frames / total_elapsed) if total_elapsed > 0 else 0.0

        return {
            "project_name": "CleanSight AI",
            "module": "Module 1 - Anonymous Person Detection and Tracking",
            "run_id": self.run_id,
            "created_at_utc": self.created_at_utc,
            "dataset": {
                "name": self.config.dataset.name,
                "version": self.config.dataset.version,
                "raw_dir": str(self.config.dataset.raw_dir),
            },
            "model": {
                "model_name": self.config.detection.model_name,
                "model_version": self.config.detection.model_version,
                "weights_path": self.config.detection.custom_weights_path
                or self.config.detection.weights_path,
                "target_classes": list(self.config.detection.target_classes),
                "conf_threshold": self.config.detection.conf_threshold,
                "iou_threshold": self.config.detection.iou_threshold,
                "imgsz": self.config.detection.imgsz,
            },
            "tracker_configuration": {
                "algorithm": self.config.tracker.algorithm,
                "track_high_thresh": self.config.tracker.track_high_thresh,
                "track_low_thresh": self.config.tracker.track_low_thresh,
                "new_track_thresh": self.config.tracker.new_track_thresh,
                "track_buffer": self.config.tracker.track_buffer,
                "match_thresh": self.config.tracker.match_thresh,
                "second_match_thresh": self.config.tracker.second_match_thresh,
                "unconfirmed_match_thresh": self.config.tracker.unconfirmed_match_thresh,
                "fuse_score": self.config.tracker.fuse_score,
                "class_aware": self.config.tracker.class_aware,
            },
            "hardware": self.hardware,
            "privacy_guardrails": {
                "anonymous_ids_only": self.config.privacy.anonymous_ids_only,
                "reset_ids_per_video": self.config.privacy.reset_ids_per_video,
                "facial_recognition_enabled": self.config.privacy.facial_recognition_enabled,
                "biometric_storage_enabled": self.config.privacy.biometric_storage_enabled,
                "cross_camera_matching_enabled": self.config.privacy.cross_camera_matching_enabled,
            },
            "aggregate_metrics": {
                "videos_processed": len(self.video_records),
                "total_frames_processed": total_frames,
                "total_elapsed_seconds": round(total_elapsed, 4),
                "aggregate_processing_fps": round(aggregate_fps, 2),
            },
            "video_runs": self.video_records,
            "notes": self.notes,
        }

    def save(self) -> tuple[Path, Path]:
        """Persist experiment JSON to experiments/ and summary report to outputs/reports/."""
        self.config.ensure_directories()
        payload = self.build_payload()

        exp_json_path = self.config.export.experiments_dir / f"{self.run_id}.json"
        exp_json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        report_json_path = self.config.export.output_reports_dir / f"{self.run_id}_summary.json"
        report_json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        if self.video_records:
            summary_rows = []
            for rec in self.video_records:
                det_stats = rec.get("detection_statistics", {})
                summary_rows.append(
                    {
                        "run_id": self.run_id,
                        "video_id": rec.get("video_id"),
                        "gpu_name": self.hardware["gpu_name"],
                        "model_name": self.config.detection.model_name,
                        "tracker_algorithm": self.config.tracker.algorithm,
                        "source_fps": rec.get("source_fps"),
                        "source_width": rec.get("source_width"),
                        "source_height": rec.get("source_height"),
                        "total_frames_processed": rec.get("total_frames_processed"),
                        "processing_fps": rec.get("processing_fps"),
                        "unique_track_ids_total": rec.get("unique_track_ids_total"),
                        "unique_track_ids_by_class": json.dumps(rec.get("unique_track_ids_by_class", {})),
                        "total_detections": det_stats.get("total_detections", 0),
                        "detections_by_class": json.dumps(det_stats.get("detections_by_class", {})),
                        "output_video_path": rec.get("output_video_path"),
                        "output_csv_path": rec.get("output_csv_path"),
                    }
                )
            report_csv_path = self.config.export.output_reports_dir / f"{self.run_id}_summary.csv"
            pd.DataFrame(summary_rows).to_csv(report_csv_path, index=False)

        self.logger.info("Saved experiment log to %s", exp_json_path)
        self.logger.info("Saved report summary to %s", report_json_path)
        return exp_json_path, report_json_path
