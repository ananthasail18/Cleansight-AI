"""Trajectory management, deterministic ID colors, CSV export, and OpenCV visualization."""

from __future__ import annotations

from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

from src.detection.detector import FrameDetections
from src.tracking.bytetrack import ActiveTrack
from src.utils.config import TrajectoryConfig

TRACKING_CSV_COLUMNS: tuple[str, ...] = (
    "video_id",
    "frame_number",
    "timestamp",
    "track_id",
    "object_class",
    "detection_confidence",
    "bounding_box_x1",
    "bounding_box_y1",
    "bounding_box_x2",
    "bounding_box_y2",
)


def get_track_color(track_id: int) -> tuple[int, int, int]:
    """Generate a vivid, deterministic BGR color for an anonymous track_id."""
    hue = (int(track_id) * 0.618033988749895) % 1.0
    hsv = np.uint8([[[int(hue * 179), 235, 240]]])
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
    return int(bgr[0]), int(bgr[1]), int(bgr[2])


def _compute_anchor(bbox_xyxy: np.ndarray, anchor_mode: str) -> tuple[int, int]:
    """Compute trajectory anchor coordinate (x, y) from [x1, y1, x2, y2]."""
    x1, y1, x2, y2 = [float(v) for v in bbox_xyxy]
    cx = int(round((x1 + x2) * 0.5))
    if anchor_mode == "bottom_center":
        cy = int(round(y2))
    else:
        cy = int(round((y1 + y2) * 0.5))
    return cx, cy


@dataclass
class TrajectoryPoint:
    """Single frame observation on a tracked object's movement path."""

    frame_number: int
    timestamp: float
    cx: int
    cy: int
    bbox_xyxy: tuple[float, float, float, float]
    confidence: float
    object_class: str


@dataclass
class TrackTrajectory:
    """Per-track trajectory history and kinematic summary."""

    track_id: int
    object_class: str
    max_history_points: int = 60
    recent_points: deque[TrajectoryPoint] = field(init=False)
    first_frame: int | None = None
    last_frame: int | None = None
    total_points: int = 0
    path_length_px: float = 0.0
    _first_center: tuple[int, int] | None = None
    _last_center: tuple[int, int] | None = None

    def __post_init__(self) -> None:
        self.recent_points = deque(maxlen=self.max_history_points)

    def add_point(self, point: TrajectoryPoint) -> None:
        """Append a new observation and update path length/span metrics."""
        if self.first_frame is None:
            self.first_frame = point.frame_number
            self._first_center = (point.cx, point.cy)
        if self._last_center is not None:
            dx = point.cx - self._last_center[0]
            dy = point.cy - self._last_center[1]
            self.path_length_px += math.hypot(dx, dy)

        self.last_frame = point.frame_number
        self._last_center = (point.cx, point.cy)
        self.total_points += 1
        self.object_class = point.object_class
        self.recent_points.append(point)

    @property
    def net_displacement_px(self) -> float:
        """Euclidean distance between first and latest observed anchor positions."""
        if self._first_center is None or self._last_center is None:
            return 0.0
        return math.hypot(
            self._last_center[0] - self._first_center[0],
            self._last_center[1] - self._first_center[1],
        )


class TrajectoryManager:
    """Coordinates trajectory trails, visualization overlays, CSV rows, and detection stats."""

    def __init__(
        self,
        video_id: str,
        config: TrajectoryConfig | None = None,
    ) -> None:
        self.video_id = video_id
        self.config = config or TrajectoryConfig()
        self.config.validate()

        self.trajectories: dict[int, TrackTrajectory] = {}
        self.unique_ids_by_class: defaultdict[str, set[int]] = defaultdict(set)
        self._csv_rows: list[dict[str, Any]] = []

        self._det_counts: Counter[str] = Counter()
        self._det_confs: defaultdict[str, list[float]] = defaultdict(list)

    def reset(self, video_id: str | None = None) -> None:
        """Clear accumulated trajectories and CSV rows for a new video."""
        if video_id is not None:
            self.video_id = video_id
        self.trajectories.clear()
        self.unique_ids_by_class.clear()
        self._csv_rows.clear()
        self._det_counts.clear()
        self._det_confs.clear()

    def update(
        self,
        frame_number: int,
        timestamp: float,
        active_tracks: list[ActiveTrack],
        raw_detections: FrameDetections | None = None,
    ) -> None:
        """Update trajectories, detection stats, and exportable CSV rows for one frame."""
        if raw_detections is not None and len(raw_detections) > 0:
            for cname, conf in zip(raw_detections.class_names, raw_detections.confidences):
                self._det_counts[cname] += 1
                self._det_confs[cname].append(float(conf))

        for track in active_tracks:
            cx, cy = _compute_anchor(track.bbox_xyxy, self.config.anchor_point)
            x1, y1, x2, y2 = [float(v) for v in track.bbox_xyxy]

            traj = self.trajectories.get(track.track_id)
            if traj is None:
                traj = TrackTrajectory(
                    track_id=track.track_id,
                    object_class=track.class_name,
                    max_history_points=self.config.max_history_points,
                )
                self.trajectories[track.track_id] = traj

            traj.add_point(
                TrajectoryPoint(
                    frame_number=frame_number,
                    timestamp=timestamp,
                    cx=cx,
                    cy=cy,
                    bbox_xyxy=(x1, y1, x2, y2),
                    confidence=track.confidence,
                    object_class=track.class_name,
                )
            )
            self.unique_ids_by_class[track.class_name].add(track.track_id)

            self._csv_rows.append(
                {
                    "video_id": self.video_id,
                    "frame_number": int(frame_number),
                    "timestamp": round(float(timestamp), 4),
                    "track_id": int(track.track_id),
                    "object_class": track.class_name,
                    "detection_confidence": round(float(track.confidence), 4),
                    "bounding_box_x1": round(x1, 2),
                    "bounding_box_y1": round(y1, 2),
                    "bounding_box_x2": round(x2, 2),
                    "bounding_box_y2": round(y2, 2),
                }
            )

    def draw_annotations(
        self,
        frame_bgr: np.ndarray,
        active_tracks: list[ActiveTrack],
        frame_number: int,
        total_frames: int,
        processing_fps: float,
        device_label: str = "",
    ) -> np.ndarray:
        """Render bounding boxes, anonymous IDs, labels, trajectories, and HUD onto a copy."""
        annotated = frame_bgr.copy()
        height, width = annotated.shape[:2]

        # Draw trajectories first so bounding boxes and labels stay crisp on top.
        if self.config.draw_trajectories:
            for track in active_tracks:
                traj = self.trajectories.get(track.track_id)
                if traj is None or len(traj.recent_points) < 2:
                    continue
                color = get_track_color(track.track_id)
                pts = np.asarray(
                    [[p.cx, p.cy] for p in traj.recent_points],
                    dtype=np.int32,
                ).reshape((-1, 1, 2))
                cv2.polylines(
                    annotated,
                    [pts],
                    isClosed=False,
                    color=color,
                    thickness=self.config.trail_thickness,
                    lineType=cv2.LINE_AA,
                )
                last_pt = traj.recent_points[-1]
                cv2.circle(
                    annotated,
                    (last_pt.cx, last_pt.cy),
                    radius=4,
                    color=color,
                    thickness=-1,
                    lineType=cv2.LINE_AA,
                )

        if self.config.draw_boxes:
            for track in active_tracks:
                color = get_track_color(track.track_id)
                x1, y1, x2, y2 = [int(round(v)) for v in track.bbox_xyxy]
                x1 = max(0, min(x1, width - 1))
                y1 = max(0, min(y1, height - 1))
                x2 = max(0, min(x2, width - 1))
                y2 = max(0, min(y2, height - 1))

                cv2.rectangle(
                    annotated,
                    (x1, y1),
                    (x2, y2),
                    color=color,
                    thickness=self.config.box_thickness,
                )

                label = f"ID:{track.track_id} | {track.class_name} | {track.confidence:.2f}"
                (tw, th), baseline = cv2.getTextSize(
                    label,
                    cv2.FONT_HERSHEY_SIMPLEX,
                    self.config.font_scale,
                    1,
                )
                label_y1 = max(0, y1 - th - baseline - 6)
                label_y2 = label_y1 + th + baseline + 6
                label_x2 = min(width - 1, x1 + tw + 8)
                cv2.rectangle(annotated, (x1, label_y1), (label_x2, label_y2), color, thickness=-1)
                cv2.putText(
                    annotated,
                    label,
                    (x1 + 4, label_y2 - baseline - 3),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    self.config.font_scale,
                    (15, 15, 15),
                    thickness=1,
                    lineType=cv2.LINE_AA,
                )

        if self.config.draw_hud:
            frame_label = (
                f"Frame: {frame_number}/{total_frames}"
                if total_frames > 0
                else f"Frame: {frame_number}"
            )
            lines = [
                f"CleanSight AI | Module 1 (Anonymous Tracking)",
                f"{frame_label} | Proc FPS: {processing_fps:.1f} | Active IDs: {len(active_tracks)}",
            ]
            if device_label:
                lines.append(f"Hardware: {device_label} | Privacy: Anon IDs Only")

            hud_pad = 8
            line_h = 20
            max_tw = max(
                cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)[0][0] for line in lines
            )
            box_w = min(width - 12, max_tw + hud_pad * 2)
            box_h = len(lines) * line_h + hud_pad * 2

            overlay = annotated.copy()
            cv2.rectangle(overlay, (8, 8), (8 + box_w, 8 + box_h), (20, 20, 20), thickness=-1)
            cv2.addWeighted(overlay, 0.65, annotated, 0.35, 0.0, dst=annotated)

            for idx, line in enumerate(lines):
                y_pos = 8 + hud_pad + (idx + 1) * line_h - 5
                cv2.putText(
                    annotated,
                    line,
                    (8 + hud_pad, y_pos),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.52,
                    (245, 245, 245),
                    thickness=1,
                    lineType=cv2.LINE_AA,
                )

        return annotated

    def to_dataframe(self) -> pd.DataFrame:
        """Return tracking observations as a Pandas DataFrame with exact Module 1 schema."""
        if not self._csv_rows:
            return pd.DataFrame(columns=list(TRACKING_CSV_COLUMNS))
        return pd.DataFrame(self._csv_rows, columns=list(TRACKING_CSV_COLUMNS))

    def export_csv(self, output_path: str | Path) -> Path:
        """Persist tracking DataFrame to CSV."""
        out = Path(output_path).expanduser().resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        self.to_dataframe().to_csv(out, index=False)
        return out

    def get_summary(self) -> dict[str, Any]:
        """Return unique track ID counts, per-class detection stats, and trajectory stats."""
        mean_conf = {
            cname: round(float(np.mean(confs)), 4)
            for cname, confs in self._det_confs.items()
            if confs
        }
        min_conf = {
            cname: round(float(np.min(confs)), 4)
            for cname, confs in self._det_confs.items()
            if confs
        }
        max_conf = {
            cname: round(float(np.max(confs)), 4)
            for cname, confs in self._det_confs.items()
            if confs
        }
        return {
            "unique_track_ids_total": len(self.trajectories),
            "unique_track_ids_by_class": {
                cname: len(ids) for cname, ids in sorted(self.unique_ids_by_class.items())
            },
            "csv_row_count": len(self._csv_rows),
            "detection_statistics": {
                "total_detections": int(sum(self._det_counts.values())),
                "detections_by_class": dict(sorted(self._det_counts.items())),
                "mean_confidence_by_class": mean_conf,
                "min_confidence_by_class": min_conf,
                "max_confidence_by_class": max_conf,
            },
            "trajectory_summary": {
                str(tid): {
                    "object_class": traj.object_class,
                    "first_frame": traj.first_frame,
                    "last_frame": traj.last_frame,
                    "observed_frames": traj.total_points,
                    "path_length_px": round(traj.path_length_px, 2),
                    "net_displacement_px": round(traj.net_displacement_px, 2),
                }
                for tid, traj in sorted(self.trajectories.items())
            },
        }
