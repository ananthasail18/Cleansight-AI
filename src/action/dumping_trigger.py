"""Stage 1 Dumping Event Trigger: CleanSightNet (R0) + CleanSightSpotter (R1-R4, D1, D8)."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import models

MODALITY_TO_IDX: dict[str, int] = {
    "normal": 0,
    "static dumping": 1,
    "dynamic dumping": 2,
}
IDX_TO_MODALITY: dict[int, str] = {v: k for k, v in MODALITY_TO_IDX.items()}


@dataclass(frozen=True)
class DumpingDecision:
    """Output of Stage 1 dumping detection for a single video or buffer window."""

    video_id: str
    is_dumping: bool
    confidence: float
    event_type: str
    onset_timestamp_sec: float
    peak_frame_idx: int
    trigger_source: str  # "cleansight_net", "cleansight_spotter", "annotation_oracle", or "none"
    decision_state: str = "CONFIRMED"  # "CONFIRMED", "ABSTAIN", or "NORMAL"


class CleanSightNet(nn.Module):
    """R0 Baseline: Spatiotemporal dual-head classifier (ResNet18 + Attention)."""

    def __init__(
        self,
        num_modalities: int = 3,
        attn_dim: int = 128,
        dropout: float = 0.35,
        pretrained_backbone: bool = False,
    ) -> None:
        super().__init__()
        weights = models.ResNet18_Weights.DEFAULT if pretrained_backbone else None
        backbone = models.resnet18(weights=weights)
        feat_dim = int(backbone.fc.in_features)
        backbone.fc = nn.Identity()
        self.encoder = backbone
        self.attn = nn.Sequential(
            nn.Linear(feat_dim, attn_dim),
            nn.Tanh(),
            nn.Linear(attn_dim, 1),
        )
        self.drop = nn.Dropout(dropout)
        self.bin_head = nn.Linear(feat_dim, 1)
        self.mod_head = nn.Linear(feat_dim, num_modalities)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass over (B, T, C, H, W) tensor returning bin_logit, mod_logits, attn."""
        b, t, c, h, w = x.shape
        feats = self.encoder(x.view(b * t, c, h, w)).view(b, t, -1)
        attn_scores = self.attn(feats).squeeze(-1)
        attn_weights = torch.softmax(attn_scores, dim=1)
        pooled = torch.sum(feats * attn_weights.unsqueeze(-1), dim=1)
        pooled = self.drop(pooled)
        bin_logit = self.bin_head(pooled).squeeze(-1)
        mod_logits = self.mod_head(pooled)
        return bin_logit, mod_logits, attn_weights


class CleanSightSpotter(nn.Module):
    """Research-backed R1-R4 + D1 spotter: Frozen encoder + motion diff + modality-routed curves."""

    def __init__(
        self,
        num_modalities: int = 3,
        hidden_dim: int = 256,
        dropout: float = 0.35,
        pretrained_backbone: bool = False,
        freeze_encoder: bool = True,
    ) -> None:
        super().__init__()
        weights = models.ResNet18_Weights.DEFAULT if pretrained_backbone else None
        backbone = models.resnet18(weights=weights)
        feat_dim = int(backbone.fc.in_features)
        backbone.fc = nn.Identity()
        self.encoder = backbone
        self.freeze_encoder = bool(freeze_encoder)

        if self.freeze_encoder:
            for param in self.encoder.parameters():
                param.requires_grad = False
            self.encoder.eval()

        # Concatenates spatial feature f_t and temporal difference (f_t - f_{t-1}) -> 2 * feat_dim
        self.motion_proj = nn.Sequential(
            nn.Linear(feat_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Light modality router supervised by static/dynamic/normal labels (D1)
        self.mod_router = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.GELU(),
            nn.Linear(64, num_modalities),
        )

        # Slow stationarity-confirming head for static dumping (wider receptive field)
        self.static_head = nn.Sequential(
            nn.Conv1d(hidden_dim, hidden_dim // 2, kernel_size=5, padding=4, dilation=2),
            nn.GELU(),
            nn.Conv1d(hidden_dim // 2, 1, kernel_size=1),
        )

        # Fast release-sensitive head for dynamic dumping (sharp local receptive field)
        self.dynamic_head = nn.Sequential(
            nn.Conv1d(hidden_dim, hidden_dim // 2, kernel_size=3, padding=1, dilation=1),
            nn.GELU(),
            nn.Conv1d(hidden_dim // 2, 1, kernel_size=1),
        )

    def train(self, mode: bool = True) -> CleanSightSpotter:
        """Keep frozen encoder in eval mode so BatchNorm running stats stay intact."""
        super().train(mode)
        if self.freeze_encoder:
            self.encoder.eval()
        return self

    def forward_from_features(
        self, feats: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run temporal heads directly on pre-extracted (B, T, D) encoder features."""
        b, t, _ = feats.shape
        # R2: First-order temporal-difference motion encoding (IMSLAB insight)
        diffs = torch.zeros_like(feats)
        if t > 1:
            diffs[:, 1:, :] = feats[:, 1:, :] - feats[:, :-1, :]

        seq = self.motion_proj(torch.cat([feats, diffs], dim=-1))  # (B, T, H)
        pooled = seq.mean(dim=1)  # (B, H)
        mod_logits = self.mod_router(pooled)  # (B, 3)

        # Route positive dumping probability between static (idx 1) and dynamic (idx 2)
        sd_weights = torch.softmax(mod_logits[:, 1:3], dim=-1)  # (B, 2)

        seq_t = seq.transpose(1, 2)  # (B, H, T)
        static_curve = self.static_head(seq_t).squeeze(1)   # (B, T)
        dynamic_curve = self.dynamic_head(seq_t).squeeze(1)  # (B, T)

        frame_logits = (
            sd_weights[:, 0:1] * static_curve + sd_weights[:, 1:2] * dynamic_curve
        )
        return frame_logits, mod_logits, sd_weights

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass over (B, T, C, H, W).

        Returns:
            frame_logits: (B, T) routed onset evidence curve logits.
            mod_logits:   (B, 3) video-level modality logits (normal/static/dynamic).
            route_weights:(B, 2) normalized [static_weight, dynamic_weight].
        """
        b, t, c, h, w = x.shape
        if self.freeze_encoder:
            with torch.no_grad():
                feats = self.encoder(x.view(b * t, c, h, w)).view(b, t, -1)
        else:
            feats = self.encoder(x.view(b * t, c, h, w)).view(b, t, -1)
        return self.forward_from_features(feats)


def build_window_targets(
    frame_timestamps_sec: np.ndarray | list[float],
    is_positive: bool,
    onset_sec: float,
    early_tol_sec: float = 3.0,
    late_tol_sec: float = 10.0,
) -> np.ndarray:
    """R1 Window Supervision: mark [g - 3s, g + 10s] around onset as positive targets."""
    ts = np.asarray(frame_timestamps_sec, dtype=np.float32)
    if not is_positive or onset_sec < 0.0:
        return np.zeros_like(ts, dtype=np.float32)
    mask = (ts >= (onset_sec - early_tol_sec)) & (ts <= (onset_sec + late_tol_sec))
    targets = mask.astype(np.float32)
    # Fallback to nearest frame if video is shorter/sparse relative to sampled timestamps
    if float(targets.sum()) == 0.0 and ts.size > 0:
        nearest = int(np.argmin(np.abs(ts - onset_sec)))
        targets[nearest] = 1.0
    return targets


def decode_evidence_curve(
    video_id: str,
    frame_probs: np.ndarray,
    frame_indices: np.ndarray,
    fps: float,
    mod_probs: np.ndarray,
    enter_thresh: float = 0.45,
    exit_thresh: float = 0.25,
    abstain_low: float = 0.25,
    min_duration_frames: int = 2,
    trigger_source: str = "cleansight_spotter",
) -> DumpingDecision:
    """D8 Hysteresis & Abstain-Band decoder over per-frame onset probabilities."""
    probs = np.asarray(frame_probs, dtype=np.float32)
    if probs.size == 0:
        return DumpingDecision(
            video_id=video_id,
            is_dumping=False,
            confidence=0.0,
            event_type="normal",
            onset_timestamp_sec=-1.0,
            peak_frame_idx=0,
            trigger_source=trigger_source,
            decision_state="NORMAL",
        )

    peak_pos = int(np.argmax(probs))
    peak_prob = float(probs[peak_pos])
    peak_frame = int(frame_indices[peak_pos])

    # Hysteresis segment detection around enter/exit thresholds
    in_event = False
    best_segment: tuple[int, int] | None = None
    cur_start = 0
    for i, p in enumerate(probs):
        if not in_event and p >= enter_thresh:
            in_event = True
            cur_start = i
        elif in_event and p < exit_thresh:
            in_event = False
            if (i - cur_start) >= min_duration_frames:
                best_segment = (cur_start, i - 1)
                break
    if in_event and (len(probs) - cur_start) >= min_duration_frames and best_segment is None:
        best_segment = (cur_start, len(probs) - 1)

    pred_mod = IDX_TO_MODALITY[int(np.argmax(mod_probs))]

    if best_segment is not None:
        seg_start, seg_end = best_segment
        seg_peak = seg_start + int(np.argmax(probs[seg_start : seg_end + 1]))
        onset_frame = int(frame_indices[seg_peak])
        onset_sec = round(onset_frame / fps, 2) if fps > 0 else 0.0
        if pred_mod == "normal":
            pred_mod = "static dumping" if mod_probs[1] >= mod_probs[2] else "dynamic dumping"
        return DumpingDecision(
            video_id=video_id,
            is_dumping=True,
            confidence=round(float(probs[seg_peak]), 4),
            event_type=pred_mod,
            onset_timestamp_sec=onset_sec,
            peak_frame_idx=onset_frame,
            trigger_source=trigger_source,
            decision_state="CONFIRMED",
        )

    if peak_prob >= abstain_low:
        onset_sec = round(peak_frame / fps, 2) if fps > 0 else 0.0
        if pred_mod == "normal":
            pred_mod = "static dumping" if mod_probs[1] >= mod_probs[2] else "dynamic dumping"
        return DumpingDecision(
            video_id=video_id,
            is_dumping=True,  # High-recall trigger hands uncertain clips to Stage 2/3
            confidence=round(peak_prob, 4),
            event_type=pred_mod,
            onset_timestamp_sec=onset_sec,
            peak_frame_idx=peak_frame,
            trigger_source=trigger_source,
            decision_state="ABSTAIN",
        )

    return DumpingDecision(
        video_id=video_id,
        is_dumping=False,
        confidence=round(peak_prob, 4),
        event_type="normal",
        onset_timestamp_sec=-1.0,
        peak_frame_idx=0,
        trigger_source=trigger_source,
        decision_state="NORMAL",
    )


def load_annotation_decision(
    video_path: Path,
    annotations_dir: Path | None = None,
) -> DumpingDecision | None:
    """Load ground-truth MIVIA-IWDD JSON annotation if available."""
    video_id = video_path.stem
    candidates = [video_path.with_suffix(".json")]
    if annotations_dir is not None:
        candidates.append(annotations_dir / f"{video_id}.json")

    for cand in candidates:
        if cand.exists():
            data: dict[str, Any] = json.loads(cand.read_text(encoding="utf-8"))
            raw_label = str(data.get("label", "false")).strip().lower()
            is_pos = raw_label in {"true", "1", "yes"}
            meta = data.get("metadata", {}) if isinstance(data.get("metadata"), dict) else {}
            fps = float(meta.get("frame_rate", 25.0) or 25.0)
            ts = float(data.get("timestamp", -1))
            event_type = str(meta.get("event_type", "static dumping" if is_pos else "normal"))
            peak_frame = max(0, int(round(ts * fps))) if is_pos and ts >= 0 else 0
            return DumpingDecision(
                video_id=video_id,
                is_dumping=is_pos,
                confidence=1.0 if is_pos else 0.0,
                event_type=event_type,
                onset_timestamp_sec=ts if is_pos else -1.0,
                peak_frame_idx=peak_frame,
                trigger_source="annotation_oracle",
                decision_state="CONFIRMED" if is_pos else "NORMAL",
            )
    return None


class DumpingTrigger:
    """Stage 1 event trigger supporting CleanSightNet (R0) and CleanSightSpotter (R1-R4)."""

    def __init__(
        self,
        checkpoint_path: str | Path | None = None,
        trigger_threshold: float = 0.30,
        enter_thresh: float = 0.45,
        exit_thresh: float = 0.25,
        num_frames: int = 32,
        img_size: int = 224,
        device: str | None = None,
    ) -> None:
        self.trigger_threshold = float(trigger_threshold)
        self.enter_thresh = float(enter_thresh)
        self.exit_thresh = float(exit_thresh)
        self.num_frames = int(num_frames)
        self.img_size = int(img_size)
        self.device = torch.device(
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.model: nn.Module | None = None
        self.arch_name: str = "none"
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else None
        if self.checkpoint_path and self.checkpoint_path.exists():
            self._load_model(self.checkpoint_path)

    def _load_model(self, ckpt_path: Path) -> None:
        ckpt = torch.load(ckpt_path, map_location=self.device)
        self.num_frames = int(ckpt.get("num_frames", self.num_frames))
        self.img_size = int(ckpt.get("img_size", self.img_size))
        self.arch_name = str(ckpt.get("arch", "cleansight_net"))
        if self.arch_name == "cleansight_spotter":
            model: nn.Module = CleanSightSpotter(pretrained_backbone=False).to(self.device)
        else:
            model = CleanSightNet(pretrained_backbone=False).to(self.device)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        self.model = model

    def evaluate_frames(
        self,
        video_id: str,
        frames_bgr: list[np.ndarray],
        fps: float,
    ) -> DumpingDecision:
        """Run Stage 1 inference on buffered frames if a checkpoint is loaded."""
        if self.model is None or not frames_bgr:
            return DumpingDecision(
                video_id=video_id,
                is_dumping=False,
                confidence=0.0,
                event_type="normal",
                onset_timestamp_sec=-1.0,
                peak_frame_idx=0,
                trigger_source="none",
                decision_state="NORMAL",
            )

        total = len(frames_bgr)
        indices = np.linspace(0, max(total - 1, 0), self.num_frames, dtype=int)
        sampled = []
        for idx in indices:
            rgb = cv2.cvtColor(frames_bgr[int(idx)], cv2.COLOR_BGR2RGB)
            rgb = cv2.resize(rgb, (self.img_size, self.img_size), interpolation=cv2.INTER_AREA)
            sampled.append(rgb)

        arr = np.stack(sampled, axis=0)
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        tensor = (torch.from_numpy(arr).permute(0, 3, 1, 2).float() / 255.0 - mean) / std
        tensor = tensor.unsqueeze(0).to(self.device)

        with torch.no_grad():
            if self.arch_name == "cleansight_spotter":
                frame_logits, mod_logits, _ = self.model(tensor)
                frame_probs = torch.sigmoid(frame_logits).squeeze(0).cpu().numpy()
                mod_probs = torch.softmax(mod_logits, dim=1).squeeze(0).cpu().numpy()
                return decode_evidence_curve(
                    video_id=video_id,
                    frame_probs=frame_probs,
                    frame_indices=indices,
                    fps=fps,
                    mod_probs=mod_probs,
                    enter_thresh=self.enter_thresh,
                    exit_thresh=self.exit_thresh,
                    abstain_low=self.trigger_threshold,
                    trigger_source="cleansight_spotter",
                )

            bin_logit, mod_logits, attn = self.model(tensor)
            prob = float(torch.sigmoid(bin_logit).item())
            mod_probs = torch.softmax(mod_logits, dim=1).squeeze(0).cpu().numpy()
            attn_np = attn.squeeze(0).cpu().numpy()

        is_dumping = prob >= self.trigger_threshold
        pred_mod = IDX_TO_MODALITY[int(np.argmax(mod_probs))]
        if is_dumping and pred_mod == "normal":
            pred_mod = "static dumping" if mod_probs[1] >= mod_probs[2] else "dynamic dumping"
        elif not is_dumping:
            pred_mod = "normal"

        peak_pos = int(np.argmax(attn_np))
        peak_frame_idx = int(indices[peak_pos])
        onset_sec = round(peak_frame_idx / fps, 2) if is_dumping and fps > 0 else -1.0

        return DumpingDecision(
            video_id=video_id,
            is_dumping=is_dumping,
            confidence=round(prob, 4),
            event_type=pred_mod,
            onset_timestamp_sec=onset_sec,
            peak_frame_idx=peak_frame_idx,
            trigger_source="cleansight_net",
            decision_state="CONFIRMED" if is_dumping else "NORMAL",
        )
