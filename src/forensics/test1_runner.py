"""End-to-end Test 1 runner: Trigger -> Full-Res Ring-Buffer Backtrack -> Attire Re-ID -> Best-Shot."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd

from src.action.dumping_trigger import (
    DumpingDecision,
    DumpingTrigger,
    load_annotation_decision,
)
from src.detection.detector import YOLODetector
from src.forensics.best_shot import BestShotHarvester, BestShotResult
from src.preprocessing.ring_buffer import BufferedFrame, RollingRingBuffer
from src.preprocessing.video_reader import VideoReader, discover_videos
from src.tracking.reid import AttireAwareTracker, compute_exit_kinematics
from src.utils.config import CleanSightConfig

VEHICLE_CLASSES = {"car", "motorcycle", "bus", "truck"}


@dataclass
class Test1VideoReport:
    """Structured result from running Trigger -> Backtrack -> Best-Shot on one video."""

    video_id: str
    trigger: DumpingDecision
    frames_buffered: int
    frames_backtracked: int
    elapsed_seconds: float
    suspect_track_id: int | None
    suspect_class: str | None
    exit_kinematics: dict[str, Any] | None
    best_shot: BestShotResult | None
    privacy_buffer_discarded: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize video report to JSON/CSV-ready dictionary."""
        return {
            "video_id": self.video_id,
            "is_dumping": self.trigger.is_dumping,
            "event_type": self.trigger.event_type,
            "trigger_source": self.trigger.trigger_source,
            "trigger_confidence": self.trigger.confidence,
            "onset_timestamp_sec": self.trigger.onset_timestamp_sec,
            "frames_buffered": self.frames_buffered,
            "frames_backtracked": self.frames_backtracked,
            "elapsed_seconds": round(self.elapsed_seconds, 3),
            "privacy_buffer_discarded": self.privacy_buffer_discarded,
            "suspect_track_id": self.suspect_track_id,
            "suspect_class": self.suspect_class,
            "exit_direction": (
                self.exit_kinematics.get("cardinal_direction") if self.exit_kinematics else None
            ),
            "exit_speed_px_s": (
                self.exit_kinematics.get("speed_px_s") if self.exit_kinematics else None
            ),
            "best_shot_frame": self.best_shot.frame_number if self.best_shot else None,
            "best_shot_quality": (
                round(self.best_shot.quality_score, 2) if self.best_shot else None
            ),
            "best_shot_face_detected": self.best_shot.face_detected if self.best_shot else None,
            "best_shot_crop_path": (
                str(self.best_shot.crop_path) if self.best_shot and self.best_shot.crop_path else None
            ),
        }


def _select_suspect_track(
    track_observations: dict[int, list[tuple[int, float, np.ndarray, np.ndarray, str]]],
    onset_ts: float,
    event_type: str,
) -> tuple[int | None, str | None]:
    """Select the primary perpetrator (person or vehicle) active around onset_ts."""
    if not track_observations:
        return None, None

    is_dynamic = "dynamic" in event_type.lower()
    preferred_classes = VEHICLE_CLASSES if is_dynamic else {"person"}

    def _score_candidate(tid: int, obs: list[tuple[int, float, np.ndarray, np.ndarray, str]]) -> float:
        obj_cls = obs[0][4]
        min_dt = min(abs(o[1] - onset_ts) for o in obs)
        temporal_proximity = max(0.0, 5.0 - min_dt)
        # Reward tracks that move (non-parked cars / walking persons)
        pts = [(float(o[3][0] + o[3][2]) * 0.5, float(o[3][1] + o[3][3]) * 0.5, o[1]) for o in obs]
        kin = compute_exit_kinematics(pts)
        motion_bonus = 2.0 if kin["speed_px_s"] >= 10.0 else 0.0
        class_bonus = 10.0 if obj_cls in preferred_classes else 0.0
        return class_bonus + temporal_proximity + motion_bonus + min(len(obs), 60) * 0.05

    ranked = sorted(
        track_observations.items(),
        key=lambda item: _score_candidate(item[0], item[1]),
        reverse=True,
    )
    best_tid, best_obs = ranked[0]
    return best_tid, best_obs[0][4]


class Test1Pipeline:
    """Runs Trigger -> Full-Res Ring-Buffer Backtrack -> Attire Re-ID -> Best-Shot."""

    def __init__(
        self,
        config: CleanSightConfig | None = None,
        detector: YOLODetector | None = None,
        trigger: DumpingTrigger | None = None,
        backtrack_seconds: float = 10.0,
        ring_buffer_seconds: float = 35.0,
        use_annotation_oracle: bool = True,
    ) -> None:
        self.config = config or CleanSightConfig()
        self.config.ensure_directories()
        self.detector = detector or YOLODetector(config=self.config.detection)
        self.trigger = trigger or DumpingTrigger()
        self.harvester = BestShotHarvester()
        self.backtrack_seconds = float(backtrack_seconds)
        self.ring_buffer_seconds = float(ring_buffer_seconds)
        self.use_annotation_oracle = bool(use_annotation_oracle)
        self.best_shots_dir = self.config.project_root / "outputs" / "best_shots"
        self.best_shots_dir.mkdir(parents=True, exist_ok=True)

    def run_video(self, video_path: Path) -> Test1VideoReport:
        """Process one video with event-triggered retroactive backtracking."""
        t0 = time.perf_counter()
        reader = VideoReader(
            video_path,
            supported_extensions=self.config.dataset.supported_extensions,
        )
        meta = reader.metadata
        ring = RollingRingBuffer(max_seconds=self.ring_buffer_seconds, fps=meta.fps)

        for frame_idx, ts_sec, frame_bgr in reader:
            ring.push(frame_idx, ts_sec, frame_bgr)

        buffered: list[BufferedFrame] = ring.get_all()
        frames_buffered = len(buffered)

        # Stage 1: Trigger (CleanSightNet if checkpoint loaded, else MIVIA-IWDD oracle)
        decision: DumpingDecision | None = None
        if self.trigger.model is not None:
            decision = self.trigger.evaluate_frames(
                video_id=meta.video_id,
                frames_bgr=[bf.frame_bgr for bf in buffered],
                fps=meta.fps,
            )
        elif self.use_annotation_oracle:
            decision = load_annotation_decision(
                video_path=video_path,
                annotations_dir=self.config.dataset.annotations_dir,
            )

        if decision is None:
            decision = DumpingDecision(
                video_id=meta.video_id,
                is_dumping=False,
                confidence=0.0,
                event_type="normal",
                onset_timestamp_sec=-1.0,
                peak_frame_idx=0,
                trigger_source="none",
            )

        if not decision.is_dumping:
            ring.clear()
            return Test1VideoReport(
                video_id=meta.video_id,
                trigger=decision,
                frames_buffered=frames_buffered,
                frames_backtracked=0,
                elapsed_seconds=time.perf_counter() - t0,
                suspect_track_id=None,
                suspect_class=None,
                exit_kinematics=None,
                best_shot=None,
                privacy_buffer_discarded=True,
            )

        # Stage 2: Retroactive scrubbing on full-res frames [t* - backtrack_sec, end]
        start_sec = max(0.0, decision.onset_timestamp_sec - self.backtrack_seconds)
        window_frames = ring.slice_window(start_sec=start_sec)
        tracker = AttireAwareTracker(config=self.config.tracker, frame_rate=meta.fps)
        tracker.reset(frame_rate=meta.fps)

        inference_conf = min(
            self.config.detection.conf_threshold,
            self.config.tracker.track_low_thresh,
        )

        # track_id -> list of (frame_num, ts, frame_bgr, bbox_xyxy, class_name)
        track_obs: dict[int, list[tuple[int, float, np.ndarray, np.ndarray, str]]] = defaultdict(list)

        for bf in window_frames:
            dets = self.detector.detect(bf.frame_bgr, conf_threshold=inference_conf)
            tracks = tracker.update(dets, bf.frame_bgr, bf.frame_number)
            for trk in tracks:
                track_obs[trk.track_id].append(
                    (bf.frame_number, bf.timestamp_sec, bf.frame_bgr, trk.bbox_xyxy, trk.class_name)
                )

        suspect_id, suspect_cls = _select_suspect_track(
            track_obs,
            onset_ts=decision.onset_timestamp_sec,
            event_type=decision.event_type,
        )

        exit_kinematics: dict[str, Any] | None = None
        best_shot: BestShotResult | None = None

        if suspect_id is not None and suspect_cls is not None:
            obs = track_obs[suspect_id]
            pts = [
                (
                    float(o[3][0] + o[3][2]) * 0.5,
                    float(o[3][1] + o[3][3]) * 0.5,
                    o[1],
                )
                for o in obs
            ]
            exit_kinematics = compute_exit_kinematics(pts)
            best_shot = self.harvester.harvest(
                video_id=meta.video_id,
                track_id=suspect_id,
                object_class=suspect_cls,
                observations=[(o[0], o[1], o[2], o[3]) for o in obs],
                output_dir=self.best_shots_dir,
            )

        ring.clear()
        return Test1VideoReport(
            video_id=meta.video_id,
            trigger=decision,
            frames_buffered=frames_buffered,
            frames_backtracked=len(window_frames),
            elapsed_seconds=time.perf_counter() - t0,
            suspect_track_id=suspect_id,
            suspect_class=suspect_cls,
            exit_kinematics=exit_kinematics,
            best_shot=best_shot,
            privacy_buffer_discarded=False,
        )

    def run_batch(
        self,
        split_name: str | None = "test",
        max_videos: int | None = None,
    ) -> dict[str, Any]:
        """Run Test 1 on available local videos (optionally filtered by split CSV)."""
        available = {p.name: p for p in discover_videos(self.config.dataset.raw_dir)}
        split_csv = self.config.project_root / "datasets" / "metadata" / "recommended_video_split.csv"

        selected_paths: list[Path] = []
        if split_name and split_csv.exists():
            df = pd.read_csv(split_csv)
            subset = df[df["recommended_split"] == split_name]
            for vid_name in subset["video_id"]:
                if str(vid_name) in available:
                    selected_paths.append(available[str(vid_name)])

        # Fallback: if split filter matched 0 local files, run all discovered local videos
        if not selected_paths:
            selected_paths = sorted(available.values())

        if max_videos is not None:
            selected_paths = selected_paths[:max_videos]

        reports = [self.run_video(vp) for vp in selected_paths]
        rows = [r.to_dict() for r in reports]

        out_reports = self.config.export.output_reports_dir
        out_reports.mkdir(parents=True, exist_ok=True)
        json_path = out_reports / "test1_summary.json"
        csv_path = out_reports / "test1_summary.csv"

        summary = {
            "videos_evaluated": len(rows),
            "dumping_triggered": sum(1 for r in rows if r["is_dumping"]),
            "privacy_discarded": sum(1 for r in rows if r["privacy_buffer_discarded"]),
            "best_shots_captured": sum(1 for r in rows if r["best_shot_crop_path"] is not None),
            "results": rows,
        }
        json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        pd.DataFrame(rows).to_csv(csv_path, index=False)
        return summary
