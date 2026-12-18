"""Attire-aware appearance Re-ID and exit kinematics for CleanSight AI."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import cv2
import numpy as np

from src.detection.detector import FrameDetections
from src.tracking.bytetrack import ActiveTrack, ByteTracker
from src.utils.config import TrackerConfig


def extract_attire_embedding(
    frame_bgr: np.ndarray,
    bbox_xyxy: np.ndarray,
    object_class: str = "person",
) -> np.ndarray:
    """Extract an L2-normalized spatial HSV+edge appearance vector from a full-res crop.

    Splits the crop into upper/lower zones (e.g. shirt vs. pants for person, or
    roof/body for vehicles) so attire color and pattern remain distinct.
    """
    h_img, w_img = frame_bgr.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in bbox_xyxy]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w_img, x2), min(h_img, y2)

    if x2 - x1 < 4 or y2 - y1 < 4:
        return np.zeros((112,), dtype=np.float32)

    crop = frame_bgr[y1:y2, x1:x2]
    crop = cv2.resize(crop, (64, 128), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)

    # Split into upper (torso/shirt) and lower (legs/pants) or vehicle halves
    upper = hsv[:64, :, :]
    lower = hsv[64:, :, :]

    hist_u = cv2.calcHist([upper], [0, 1], None, [12, 4], [0, 180, 0, 256]).flatten()
    hist_l = cv2.calcHist([lower], [0, 1], None, [12, 4], [0, 180, 0, 256]).flatten()

    # Add coarse luminance/value histogram for robustness in night/IR footage
    v_hist = cv2.calcHist([hsv], [2], None, [16], [0, 256]).flatten()

    vec = np.concatenate([hist_u, hist_l, v_hist]).astype(np.float32)
    norm = float(np.linalg.norm(vec))
    if norm > 1e-6:
        vec /= norm
    return vec


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Compute cosine similarity between two L2-normalized vectors."""
    if vec_a.size == 0 or vec_b.size == 0:
        return 0.0
    denom = float(np.linalg.norm(vec_a) * np.linalg.norm(vec_b))
    if denom <= 1e-8:
        return 0.0
    return float(np.dot(vec_a, vec_b) / denom)


def compute_exit_kinematics(points: list[tuple[float, float, float]]) -> dict[str, Any]:
    """Compute exit velocity vector and cardinal direction from (x, y, timestamp) points."""
    if len(points) < 2:
        return {
            "vx_px_s": 0.0,
            "vy_px_s": 0.0,
            "speed_px_s": 0.0,
            "heading_deg": 0.0,
            "cardinal_direction": "STATIONARY",
        }

    # Use last K points (up to 15) to capture exit heading cleanly
    tail = points[-min(len(points), 15) :]
    x0, y0, t0 = tail[0]
    x1, y1, t1 = tail[-1]
    dt = max(1e-3, t1 - t0)
    vx = (x1 - x0) / dt
    vy = (y1 - y0) / dt
    speed = math.hypot(vx, vy)

    if speed < 5.0:
        return {
            "vx_px_s": round(vx, 2),
            "vy_px_s": round(vy, 2),
            "speed_px_s": round(speed, 2),
            "heading_deg": 0.0,
            "cardinal_direction": "STATIONARY",
        }

    # Image coords: +x is East (Right), +y is South (Down)
    angle = math.degrees(math.atan2(-vy, vx))
    if -45.0 <= angle < 45.0:
        cardinal = "EAST"
    elif 45.0 <= angle < 135.0:
        cardinal = "NORTH"
    elif -135.0 <= angle < -45.0:
        cardinal = "SOUTH"
    else:
        cardinal = "WEST"

    return {
        "vx_px_s": round(vx, 2),
        "vy_px_s": round(vy, 2),
        "speed_px_s": round(speed, 2),
        "heading_deg": round(angle, 2),
        "cardinal_direction": cardinal,
    }


@dataclass
class _ReIDGalleryEntry:
    canonical_id: int
    object_class: str
    embedding: np.ndarray
    last_seen_frame: int


class AttireAwareTracker:
    """Wraps ByteTracker with attire/appearance Re-ID to prevent ID switches."""

    def __init__(
        self,
        config: TrackerConfig | None = None,
        frame_rate: float = 30.0,
        reid_sim_threshold: float = 0.82,
        gallery_ttl_frames: int = 180,
    ) -> None:
        self.tracker = ByteTracker(config=config, frame_rate=frame_rate)
        self.reid_sim_threshold = float(reid_sim_threshold)
        self.gallery_ttl_frames = int(gallery_ttl_frames)
        self._raw_to_canonical: dict[int, int] = {}
        self._gallery: dict[int, _ReIDGalleryEntry] = {}

    def reset(self, frame_rate: float | None = None) -> None:
        """Reset both motion tracker and appearance gallery for a new video."""
        self.tracker.reset(frame_rate=frame_rate)
        self._raw_to_canonical.clear()
        self._gallery.clear()

    def update(
        self,
        detections: FrameDetections,
        frame_bgr: np.ndarray,
        frame_number: int,
    ) -> list[ActiveTrack]:
        """Run ByteTrack motion association and resolve ID continuity via appearance."""
        raw_tracks = self.tracker.update(detections)
        resolved: list[ActiveTrack] = []
        active_canonical_ids: set[int] = set()

        for trk in raw_tracks:
            emb = extract_attire_embedding(frame_bgr, trk.bbox_xyxy, trk.class_name)
            if trk.track_id in self._raw_to_canonical:
                canon_id = self._raw_to_canonical[trk.track_id]
            else:
                canon_id = self._match_or_register(
                    raw_id=trk.track_id,
                    object_class=trk.class_name,
                    embedding=emb,
                    frame_number=frame_number,
                    active_canonical_ids=active_canonical_ids,
                )
                self._raw_to_canonical[trk.track_id] = canon_id

            active_canonical_ids.add(canon_id)
            if canon_id in self._gallery:
                old = self._gallery[canon_id]
                # Exponential moving average update of attire embedding
                blended = 0.85 * old.embedding + 0.15 * emb
                norm = float(np.linalg.norm(blended))
                if norm > 1e-6:
                    blended /= norm
                self._gallery[canon_id] = _ReIDGalleryEntry(
                    canonical_id=canon_id,
                    object_class=trk.class_name,
                    embedding=blended,
                    last_seen_frame=frame_number,
                )
            else:
                self._gallery[canon_id] = _ReIDGalleryEntry(
                    canonical_id=canon_id,
                    object_class=trk.class_name,
                    embedding=emb,
                    last_seen_frame=frame_number,
                )

            resolved.append(
                ActiveTrack(
                    track_id=canon_id,
                    bbox_xyxy=trk.bbox_xyxy,
                    confidence=trk.confidence,
                    class_id=trk.class_id,
                    class_name=trk.class_name,
                    frame_number=trk.frame_number,
                    tracklet_len=trk.tracklet_len,
                )
            )

        return resolved

    def _match_or_register(
        self,
        raw_id: int,
        object_class: str,
        embedding: np.ndarray,
        frame_number: int,
        active_canonical_ids: set[int],
    ) -> int:
        best_id: int | None = None
        best_sim = self.reid_sim_threshold

        for cid, entry in self._gallery.items():
            if cid in active_canonical_ids:
                continue
            if entry.object_class != object_class:
                continue
            if (frame_number - entry.last_seen_frame) > self.gallery_ttl_frames:
                continue
            sim = cosine_similarity(embedding, entry.embedding)
            if sim >= best_sim:
                best_sim = sim
                best_id = cid

        return best_id if best_id is not None else raw_id

    def get_track_embedding(self, canonical_id: int) -> np.ndarray | None:
        """Return the pooled attire/appearance embedding for a suspect track."""
        entry = self._gallery.get(canonical_id)
        return entry.embedding if entry is not None else None
