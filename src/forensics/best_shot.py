"""Best-shot forensic crop harvesting using Laplacian sharpness and front/face visibility."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np


@dataclass(frozen=True)
class BestShotResult:
    """Selected highest-quality forensic evidence crop for a tracked suspect/vehicle."""

    track_id: int
    object_class: str
    frame_number: int
    timestamp_sec: float
    quality_score: float
    sharpness_laplacian: float
    face_detected: bool
    bbox_xyxy: tuple[float, float, float, float]
    crop_path: Path | None = None
    context_path: Path | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize best-shot metadata to JSON-friendly dict."""
        return {
            "track_id": self.track_id,
            "object_class": self.object_class,
            "frame_number": self.frame_number,
            "timestamp_sec": round(self.timestamp_sec, 4),
            "quality_score": round(self.quality_score, 3),
            "sharpness_laplacian": round(self.sharpness_laplacian, 3),
            "face_detected": self.face_detected,
            "bbox_xyxy": [round(float(v), 2) for v in self.bbox_xyxy],
            "crop_path": str(self.crop_path) if self.crop_path else None,
            "context_path": str(self.context_path) if self.context_path else None,
        }


class BestShotHarvester:
    """Scores suspect crops over a tracklet and extracts argmax quality evidence."""

    def __init__(self) -> None:
        cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        self._face_cascade: cv2.CascadeClassifier | None = None
        if cascade_path.exists():
            clf = cv2.CascadeClassifier(str(cascade_path))
            if not clf.empty():
                self._face_cascade = clf

    def score_crop(
        self,
        frame_bgr: np.ndarray,
        bbox_xyxy: np.ndarray | tuple[float, float, float, float],
        object_class: str,
    ) -> tuple[float, float, bool, np.ndarray | None]:
        """Return (combined_quality, laplacian_sharpness, face_detected, crop_bgr)."""
        h_img, w_img = frame_bgr.shape[:2]
        x1, y1, x2, y2 = [int(round(float(v))) for v in bbox_xyxy]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w_img, x2), min(h_img, y2)

        cw, ch = x2 - x1, y2 - y1
        if cw < 12 or ch < 12:
            return 0.0, 0.0, False, None

        crop = frame_bgr[y1:y2, x1:x2]
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        # Light 3x3 Gaussian blur suppresses raw night-IR grain before Laplacian variance
        denoised = cv2.GaussianBlur(gray, (3, 3), 0)
        sharpness = float(cv2.Laplacian(denoised, cv2.CV_64F).var())

        area_factor = min(2.0, math_sqrt_area_scale(cw * ch))
        face_detected = False
        visibility_multiplier = 1.0

        if object_class == "person" and self._face_cascade is not None:
            head_region = gray[: max(12, int(ch * 0.45)), :]
            faces = self._face_cascade.detectMultiScale(
                head_region,
                scaleFactor=1.15,
                minNeighbors=3,
                minSize=(14, 14),
            )
            if len(faces) > 0:
                face_detected = True
                visibility_multiplier = 2.5

        combined_score = sharpness * area_factor * visibility_multiplier
        return combined_score, sharpness, face_detected, crop

    def harvest(
        self,
        video_id: str,
        track_id: int,
        object_class: str,
        observations: list[tuple[int, float, np.ndarray, np.ndarray]],
        output_dir: Path | None = None,
    ) -> BestShotResult | None:
        """Select argmax quality crop from (frame_number, ts, frame_bgr, bbox_xyxy)."""
        best_score = -1.0
        best_meta: tuple[int, float, float, bool, np.ndarray, np.ndarray, np.ndarray] | None = None

        for frame_num, ts, frame_bgr, bbox in observations:
            score, sharp, face_ok, crop = self.score_crop(frame_bgr, bbox, object_class)
            if crop is None:
                continue
            if score > best_score:
                best_score = score
                best_meta = (frame_num, ts, sharp, face_ok, bbox, crop, frame_bgr)

        if best_meta is None:
            return None

        frame_num, ts, sharp, face_ok, bbox, crop, frame_bgr = best_meta
        crop_path: Path | None = None
        context_path: Path | None = None

        if output_dir is not None:
            output_dir.mkdir(parents=True, exist_ok=True)
            crop_path = output_dir / f"{video_id}_suspect_{track_id}_{object_class}_crop.jpg"
            context_path = output_dir / f"{video_id}_suspect_{track_id}_{object_class}_context.jpg"
            cv2.imwrite(str(crop_path), crop)

            annotated = frame_bgr.copy()
            x1, y1, x2, y2 = [int(round(float(v))) for v in bbox]
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 215, 255), 3)
            label = f"BEST SHOT | ID {track_id} ({object_class}) | Q={best_score:.1f}"
            cv2.putText(
                annotated,
                label,
                (max(10, x1), max(25, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 215, 255),
                2,
            )
            cv2.imwrite(str(context_path), annotated)

        return BestShotResult(
            track_id=track_id,
            object_class=object_class,
            frame_number=frame_num,
            timestamp_sec=ts,
            quality_score=best_score,
            sharpness_laplacian=sharp,
            face_detected=face_ok,
            bbox_xyxy=(float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])),
            crop_path=crop_path,
            context_path=context_path,
        )


def math_sqrt_area_scale(area_px: float) -> float:
    """Scale reward smoothly with crop resolution around 120x120 reference."""
    return float(np.sqrt(max(area_px, 1.0)) / 120.0)
