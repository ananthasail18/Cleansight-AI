"""YOLO11n person/vehicle detector and pretrained garbage-bag limitation analyzer."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from ultralytics import YOLO

from src.preprocessing.video_reader import VideoReader
from src.utils.config import (
    COCO_PROXY_BAG_CLASS_MAP,
    COCO_TARGET_CLASS_MAP,
    DetectionConfig,
)


@dataclass
class FrameDetections:
    """Normalized per-frame object detections ready for ByteTrack association."""

    xyxy: np.ndarray
    confidences: np.ndarray
    class_ids: np.ndarray
    class_names: list[str]

    @classmethod
    def empty(cls) -> FrameDetections:
        """Create an empty FrameDetections container."""
        return cls(
            xyxy=np.empty((0, 4), dtype=np.float32),
            confidences=np.empty((0,), dtype=np.float32),
            class_ids=np.empty((0,), dtype=np.int32),
            class_names=[],
        )

    def __len__(self) -> int:
        return int(len(self.confidences))

    def filter_by_confidence(self, min_conf: float) -> FrameDetections:
        """Return detections with confidence >= min_conf."""
        if len(self) == 0:
            return FrameDetections.empty()
        mask = self.confidences >= min_conf
        indices = np.flatnonzero(mask)
        return FrameDetections(
            xyxy=self.xyxy[indices],
            confidences=self.confidences[indices],
            class_ids=self.class_ids[indices],
            class_names=[self.class_names[i] for i in indices],
        )


def _clip_xyxy(xyxy: np.ndarray, width: int, height: int) -> np.ndarray:
    """Clip bounding boxes to image dimensions [0, width] x [0, height]."""
    if xyxy.size == 0:
        return xyxy
    clipped = xyxy.copy()
    clipped[:, [0, 2]] = np.clip(clipped[:, [0, 2]], 0.0, float(width))
    clipped[:, [1, 3]] = np.clip(clipped[:, [1, 3]], 0.0, float(height))
    return clipped


class YOLODetector:
    """Wrapper around Ultralytics YOLO11n for people/vehicle detection and waste evaluation."""

    GARBAGE_KEYWORDS = (
        "garbage",
        "trash",
        "waste",
        "rubbish",
        "litter",
        "dumpster",
        "garbage_bag",
        "trash_bag",
        "waste_bag",
    )

    def __init__(
        self,
        config: DetectionConfig | None = None,
        model: Any | None = None,
    ) -> None:
        self.config = config or DetectionConfig()
        self.device = self.config.resolve_device()
        self.use_half = bool(self.config.use_half_on_cuda and self.device.startswith("cuda"))
        self.weights_source = self.config.custom_weights_path or self.config.weights_path

        self.model = model if model is not None else YOLO(self.weights_source)
        self.model_names = self._extract_model_names()
        self.active_class_map = self._resolve_active_class_map()
        self.active_class_ids = sorted(self.active_class_map.keys())

    def _extract_model_names(self) -> dict[int, str]:
        """Extract integer->name class mapping from loaded YOLO model."""
        raw_names = getattr(self.model, "names", None)
        if isinstance(raw_names, dict):
            return {int(k): str(v) for k, v in raw_names.items()}
        if isinstance(raw_names, (list, tuple)):
            return {idx: str(name) for idx, name in enumerate(raw_names)}
        return dict(self.config.class_id_map)

    def _resolve_active_class_map(self) -> dict[int, str]:
        """Map target class names to actual model class IDs (supports custom weights too)."""
        desired = set(self.config.target_classes)
        matched = {
            cid: name for cid, name in self.model_names.items() if name in desired
        }
        if matched:
            return matched

        # Fallback to configured map when testing with minimal stubs
        return dict(self.config.class_id_map)

    def detect(
        self,
        frame_bgr: np.ndarray,
        conf_threshold: float | None = None,
        include_proxy_bag_classes: bool = False,
    ) -> FrameDetections:
        """Run YOLO11n inference on a single BGR OpenCV frame."""
        if frame_bgr is None or frame_bgr.size == 0:
            raise ValueError("Input frame is empty or None.")

        height, width = frame_bgr.shape[:2]
        conf = float(self.config.conf_threshold if conf_threshold is None else conf_threshold)

        class_map = dict(self.active_class_map)
        if include_proxy_bag_classes:
            for cid, cname in self.config.proxy_bag_class_map.items():
                if self.model_names.get(cid) == cname:
                    class_map[cid] = cname

        target_ids = sorted(class_map.keys())

        with torch.inference_mode():
            results = self.model.predict(
                source=frame_bgr,
                conf=conf,
                iou=self.config.iou_threshold,
                imgsz=self.config.imgsz,
                classes=target_ids,
                device=self.device,
                half=self.use_half,
                max_det=self.config.max_det,
                verbose=False,
            )

        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            return FrameDetections.empty()

        boxes = results[0].boxes
        xyxy = boxes.xyxy.detach().cpu().numpy().astype(np.float32)
        confs = boxes.conf.detach().cpu().numpy().astype(np.float32)
        cls_ids = boxes.cls.detach().cpu().numpy().astype(np.int32)

        # Keep only valid positive-area boxes belonging to our class map
        keep_indices = [
            i
            for i, cid in enumerate(cls_ids)
            if int(cid) in class_map and xyxy[i, 2] > xyxy[i, 0] and xyxy[i, 3] > xyxy[i, 1]
        ]
        if not keep_indices:
            return FrameDetections.empty()

        xyxy = _clip_xyxy(xyxy[keep_indices], width=width, height=height)
        confs = confs[keep_indices]
        cls_ids = cls_ids[keep_indices]
        cls_names = [class_map[int(cid)] for cid in cls_ids]

        return FrameDetections(
            xyxy=xyxy,
            confidences=confs,
            class_ids=cls_ids,
            class_names=cls_names,
        )

    def inspect_pretrained_class_coverage(self) -> dict[str, Any]:
        """Document which Module 1 and waste-related classes exist in the loaded model."""
        all_names = list(self.model_names.values())
        garbage_matches = [
            name
            for name in all_names
            if any(keyword in name.lower() for keyword in self.GARBAGE_KEYWORDS)
        ]
        proxy_present = {
            cid: cname
            for cid, cname in COCO_PROXY_BAG_CLASS_MAP.items()
            if self.model_names.get(cid) == cname
        }
        missing_targets = [
            name for name in self.config.target_classes if name not in set(self.active_class_map.values())
        ]

        return {
            "weights_source": str(self.weights_source),
            "total_model_classes": len(self.model_names),
            "target_person_vehicle_classes": dict(self.active_class_map),
            "missing_target_classes": missing_targets,
            "dedicated_garbage_classes_present": garbage_matches,
            "coco_proxy_bag_classes_present": proxy_present,
            "pretrained_limitations": [
                "COCO 80-class YOLO11n has NO 'garbage_bag', 'trash', 'waste', or 'litter' class.",
                "Black/tied plastic garbage bags and irregular waste piles are frequently missed or "
                "misclassified as 'backpack', 'handbag', or 'suitcase' at low confidence.",
                "Pretrained COCO weights cannot distinguish legitimate luggage/backpacks from dumped waste.",
                "Small thrown items during dynamic roadside dumping suffer low recall at 640px CCTV scale.",
            ],
            "future_custom_training_readiness": {
                "hook_config_field": "DetectionConfig.custom_weights_path",
                "recommended_custom_classes": ["garbage_bag", "waste_pile", "cardboard_box", "tire", "debris"],
                "recommended_combined_classes": [
                    *COCO_TARGET_CLASS_MAP.values(),
                    "garbage_bag",
                    "waste_pile",
                ],
                "note": "Module 1 keeps detector class mapping configurable so custom weights can be "
                "plugged in later without changing ByteTrack or trajectory interfaces.",
            },
        }

    def evaluate_garbage_bag_detection(
        self,
        source: str | Path | Iterable[np.ndarray],
        max_frames: int = 120,
        sample_stride: int = 5,
        conf_threshold: float = 0.15,
    ) -> dict[str, Any]:
        """Empirically probe pretrained YOLO11n across all classes on a clip to evaluate bag coverage."""
        coverage = self.inspect_pretrained_class_coverage()
        class_counts: Counter[str] = Counter()
        confidences_by_class: defaultdict[str, list[float]] = defaultdict(list)
        frames_evaluated = 0

        if isinstance(source, (str, Path)):
            frame_iter: Iterable[tuple[int, float, np.ndarray]] = VideoReader(
                source, max_frames=max_frames * max(sample_stride, 1)
            )
            frames_source = (
                frame for idx, _, frame in frame_iter if idx % max(sample_stride, 1) == 0
            )
        else:
            frames_source = source

        for frame_bgr in frames_source:
            if frames_evaluated >= max_frames:
                break
            with torch.inference_mode():
                results = self.model.predict(
                    source=frame_bgr,
                    conf=conf_threshold,
                    iou=self.config.iou_threshold,
                    imgsz=self.config.imgsz,
                    device=self.device,
                    half=self.use_half,
                    verbose=False,
                )
            frames_evaluated += 1
            if not results or results[0].boxes is None or len(results[0].boxes) == 0:
                continue

            boxes = results[0].boxes
            confs = boxes.conf.detach().cpu().numpy()
            cls_ids = boxes.cls.detach().cpu().numpy().astype(int)
            for cid, score in zip(cls_ids, confs):
                cname = self.model_names.get(int(cid), f"class_{cid}")
                class_counts[cname] += 1
                confidences_by_class[cname].append(float(score))

        proxy_names = set(COCO_PROXY_BAG_CLASS_MAP.values())
        proxy_summary = {
            cname: {
                "detections": class_counts[cname],
                "mean_confidence": round(float(np.mean(confidences_by_class[cname])), 4),
                "max_confidence": round(float(np.max(confidences_by_class[cname])), 4),
            }
            for cname in sorted(proxy_names)
            if class_counts[cname] > 0
        }

        return {
            "frames_evaluated": frames_evaluated,
            "confidence_threshold": conf_threshold,
            "all_detected_coco_classes": dict(class_counts.most_common()),
            "proxy_bag_detections": proxy_summary,
            "coverage_analysis": coverage,
        }
