"""Stage 1 training (R0 baseline & R1-R4 CleanSightSpotter) + D11 stratified evaluation."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import random
import time
from typing import Any

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from src.action.dumping_trigger import (
    MODALITY_TO_IDX,
    CleanSightNet,
    CleanSightSpotter,
    build_window_targets,
    decode_evidence_curve,
)


@dataclass(frozen=True)
class IWDDPredictionRecord:
    """Single-video prediction and metadata for official IWDD & D11 evaluation."""

    video_id: str
    gt_is_positive: bool
    gt_event_type: str
    gt_onset_sec: float
    time_of_day: str
    duration_sec: float
    pred_is_positive: bool
    pred_onset_sec: float
    pred_confidence: float


def compute_iwdd_metrics(
    records: list[IWDDPredictionRecord],
    early_tol_sec: float = 3.0,
    late_tol_sec: float = 10.0,
) -> dict[str, Any]:
    """Compute official IWDD protocol metrics + D11 per-modality/condition breakdowns."""

    def _eval_subset(sub: list[IWDDPredictionRecord]) -> dict[str, Any]:
        tp = fp = fn = tn = time_mismatch = 0
        delays: list[float] = []
        neg_duration_sec = 0.0
        neg_alarms = 0

        for r in sub:
            if r.gt_is_positive:
                if r.pred_is_positive:
                    in_win = (
                        (r.gt_onset_sec - early_tol_sec)
                        <= r.pred_onset_sec
                        <= (r.gt_onset_sec + late_tol_sec)
                    )
                    if in_win:
                        tp += 1
                        delay = max(0.0, r.pred_onset_sec - r.gt_onset_sec)
                        delays.append(max(0.0, 1.0 - delay / max(late_tol_sec, 1e-3)))
                    else:
                        time_mismatch += 1
                        fp += 1
                        fn += 1
                else:
                    fn += 1
            else:
                neg_duration_sec += max(0.0, r.duration_sec)
                if r.pred_is_positive:
                    fp += 1
                    neg_alarms += 1
                else:
                    tn += 1

        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        pos_total = sum(1 for r in sub if r.gt_is_positive)
        win_acc = tp / pos_total if pos_total > 0 else 0.0
        d_norm = float(np.mean(delays)) if delays else 0.0
        alarms_per_hour = (
            (neg_alarms / (neg_duration_sec / 3600.0)) if neg_duration_sec > 0 else 0.0
        )

        return {
            "count": len(sub),
            "positives": pos_total,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "time_mismatch": time_mismatch,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "window_accuracy": round(win_acc, 4),
            "d_norm": round(d_norm, 4),
            "alarms_per_hour_neg": round(alarms_per_hour, 2),
        }

    overall = _eval_subset(records)
    negs = [r for r in records if not r.gt_is_positive]

    strata: dict[str, dict[str, Any]] = {}
    for mod in ("static dumping", "dynamic dumping"):
        pos_mod = [r for r in records if r.gt_is_positive and r.gt_event_type.lower() == mod]
        if pos_mod:
            strata[mod] = _eval_subset(pos_mod + negs)

    for tod in ("day", "night"):
        sub_tod = [r for r in records if r.time_of_day.lower() == tod]
        if sub_tod:
            strata[tod] = _eval_subset(sub_tod)

    return {
        "protocol": {"early_tol_sec": early_tol_sec, "late_tol_sec": late_tol_sec},
        "overall": overall,
        "d11_strata": strata,
    }


class MiviaStage1Dataset(Dataset):
    """Loads MIVIA-IWDD videos from split CSV + JSON metadata with window targets."""

    def __init__(
        self,
        rows: list[dict[str, Any]],
        num_frames: int = 32,
        img_size: int = 224,
        augment: bool = False,
    ) -> None:
        self.rows = rows
        self.num_frames = int(num_frames)
        self.img_size = int(img_size)
        self.augment = bool(augment)
        self._mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        self._std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.rows[idx]
        vpath = Path(row["video_path"])
        cap = cv2.VideoCapture(str(vpath))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or row.get("fps", 25.0) or 25.0)

        if total <= 0:
            cap.release()
            arr = np.zeros((self.num_frames, self.img_size, self.img_size, 3), dtype=np.uint8)
            indices = np.zeros((self.num_frames,), dtype=int)
        else:
            indices = np.linspace(0, max(total - 1, 0), self.num_frames, dtype=int)
            frames = []
            for f_i in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(f_i))
                ok, frame = cap.read()
                if not ok or frame is None:
                    frame = (
                        frames[-1]
                        if frames
                        else np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)
                    )
                else:
                    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    frame = cv2.resize(
                        frame, (self.img_size, self.img_size), interpolation=cv2.INTER_AREA
                    )
                frames.append(frame)
            cap.release()
            arr = np.stack(frames, axis=0)

        if self.augment and random.random() < 0.5:
            arr = arr[:, :, ::-1, :].copy()

        tensor = torch.from_numpy(arr).permute(0, 3, 1, 2).float() / 255.0
        tensor = (tensor - self._mean) / self._std

        ts_sec = indices.astype(np.float32) / max(fps, 1e-3)
        win_targets = build_window_targets(
            ts_sec,
            is_positive=bool(row["is_positive"]),
            onset_sec=float(row["onset_sec"]),
        )
        mod_idx = MODALITY_TO_IDX.get(str(row["event_type"]).strip().lower(), 0)

        return {
            "frames": tensor,
            "y_bin": torch.tensor(float(bool(row["is_positive"])), dtype=torch.float32),
            "y_mod": torch.tensor(mod_idx, dtype=torch.long),
            "y_win": torch.from_numpy(win_targets),
            "indices": torch.from_numpy(indices),
            "fps": torch.tensor(fps, dtype=torch.float32),
            "meta": row,
        }


def collect_split_rows(
    raw_dir: Path,
    annotations_dir: Path,
    split_csv: Path,
) -> dict[str, list[dict[str, Any]]]:
    """Match available local videos in raw_dir against recommended_video_split.csv."""
    available = {p.name: p for p in raw_dir.rglob("*") if p.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"}}
    df = pd.read_csv(split_csv)
    splits: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}

    for _, r in df.iterrows():
        vid_name = str(r["video_id"])
        if vid_name not in available:
            continue
        vpath = available[vid_name]
        jpath = annotations_dir / f"{vpath.stem}.json"
        if not jpath.exists():
            jpath = vpath.with_suffix(".json")
        meta = {}
        if jpath.exists():
            jdata = json.loads(jpath.read_text(encoding="utf-8"))
            meta = jdata.get("metadata", {}) if isinstance(jdata.get("metadata"), dict) else {}

        split_key = str(r["recommended_split"]).strip().lower()
        if split_key in splits:
            splits[split_key].append(
                {
                    "video_id": vpath.stem,
                    "video_path": str(vpath),
                    "is_positive": bool(r["is_positive"]),
                    "event_type": str(r["event_type"]).strip().lower(),
                    "onset_sec": float(r["timestamp_onset_sec"]),
                    "time_of_day": str(meta.get("time_of_day", "unknown")).lower(),
                    "fps": float(meta.get("frame_rate", 25.0) or 25.0),
                    "duration_sec": float(meta.get("duration", 20.0) or 20.0),
                }
            )
    return splits


def _extract_or_load_features(
    ds: MiviaStage1Dataset,
    encoder: nn.Module,
    cache_dir: Path,
    device: torch.device,
) -> list[dict[str, Any]]:
    """Extract frozen encoder features once per video and skip MP4 decode on cache hits."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cached_items: list[dict[str, Any]] = []
    encoder.eval()
    with torch.no_grad():
        for idx, row in enumerate(ds.rows):
            vid = str(row["video_id"])
            cache_file = cache_dir / f"{vid}_nf{ds.num_frames}.npz"
            if cache_file.exists():
                npz = np.load(cache_file)
                feats_np = npz["feats"].astype(np.float32)
                indices_np = npz["indices"].astype(np.int64)
                fps_val = float(npz["fps"][0])
                ts_sec = indices_np.astype(np.float32) / max(fps_val, 1e-3)
                win_targets = build_window_targets(
                    ts_sec,
                    is_positive=bool(row["is_positive"]),
                    onset_sec=float(row["onset_sec"]),
                )
                mod_idx = MODALITY_TO_IDX.get(str(row["event_type"]).strip().lower(), 0)
                cached_items.append(
                    {
                        "feats": torch.from_numpy(feats_np),
                        "y_bin": torch.tensor(float(bool(row["is_positive"])), dtype=torch.float32),
                        "y_mod": torch.tensor(mod_idx, dtype=torch.long),
                        "y_win": torch.from_numpy(win_targets),
                        "indices": torch.from_numpy(indices_np),
                        "fps": torch.tensor(fps_val, dtype=torch.float32),
                        "meta": {k: (str(v) if not isinstance(v, (int, float, bool)) else v) for k, v in row.items()},
                    }
                )
            else:
                sample = ds[idx]
                x = sample["frames"].unsqueeze(0).to(device)  # (1, T, C, H, W)
                b, t, c, h, w = x.shape
                feats = encoder(x.view(b * t, c, h, w)).view(t, -1).cpu().numpy()
                feats_np = feats.astype(np.float16)
                indices_np = sample["indices"].numpy()
                fps_val = float(sample["fps"].item())
                np.savez_compressed(
                    cache_file,
                    feats=feats_np,
                    indices=indices_np,
                    fps=np.array([fps_val], dtype=np.float32),
                )
                cached_items.append(
                    {
                        "feats": torch.from_numpy(feats_np.astype(np.float32)),
                        "y_bin": sample["y_bin"],
                        "y_mod": sample["y_mod"],
                        "y_win": sample["y_win"],
                        "indices": sample["indices"],
                        "fps": sample["fps"],
                        "meta": {k: (str(v) if not isinstance(v, (int, float, bool)) else v) for k, v in row.items()},
                    }
                )
    return cached_items


def train_and_evaluate(
    arch: str,
    raw_dir: Path,
    annotations_dir: Path,
    split_csv: Path,
    output_dir: Path,
    epochs: int = 15,
    batch_size: int = 8,
    lr: float = 2e-4,
    num_frames: int = 32,
    pretrained: bool = True,
    cache_features: bool = False,
) -> dict[str, Any]:
    """Train CleanSightNet (R0) or CleanSightSpotter (R1-R4) and output D11 metrics."""
    t_start = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    splits = collect_split_rows(raw_dir, annotations_dir, split_csv)
    if not splits["train"]:
        raise RuntimeError(
            f"No training videos matched in {raw_dir}. Download/mount the 280 train clips first."
        )

    use_feat_cache = bool(cache_features and arch == "spotter")
    train_ds = MiviaStage1Dataset(splits["train"], num_frames=num_frames, augment=not use_feat_cache)
    val_rows = splits["val"] if splits["val"] else splits["train"]
    test_rows = splits["test"] if splits["test"] else val_rows
    val_ds = MiviaStage1Dataset(val_rows, num_frames=num_frames, augment=False)
    test_ds = MiviaStage1Dataset(test_rows, num_frames=num_frames, augment=False)

    if arch == "spotter":
        model: nn.Module = CleanSightSpotter(
            pretrained_backbone=pretrained, freeze_encoder=True
        ).to(device)
        arch_tag = "cleansight_spotter"
    else:
        model = CleanSightNet(pretrained_backbone=pretrained).to(device)
        arch_tag = "cleansight_net"

    if use_feat_cache:
        cache_dir = output_dir / "feat_cache"
        train_items = _extract_or_load_features(train_ds, model.encoder, cache_dir, device)
        val_items = _extract_or_load_features(val_ds, model.encoder, cache_dir, device)
        test_items = _extract_or_load_features(test_ds, model.encoder, cache_dir, device)
        train_loader: Any = DataLoader(train_items, batch_size=batch_size, shuffle=True)
        val_loader: Any = DataLoader(val_items, batch_size=batch_size, shuffle=False)
        test_loader: Any = DataLoader(test_items, batch_size=batch_size, shuffle=False)
    else:
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
        test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-4)
    if use_feat_cache:
        pos_f = sum(float(it["y_win"].sum().item()) for it in train_items)
        tot_f = sum(int(it["y_win"].numel()) for it in train_items)
        neg_f = max(0.0, tot_f - pos_f)
        pw = min(5.0, max(1.0, neg_f / max(pos_f, 1.0)))
        bce_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pw], device=device))
    else:
        bce_fn = nn.BCEWithLogitsLoss()
    ce_fn = nn.CrossEntropyLoss()

    models_dir = output_dir / "models"
    reports_dir = output_dir / "reports"
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = models_dir / f"{arch_tag}_best.pt"
    best_val_f1 = -1.0

    def _eval_loader(loader: DataLoader) -> dict[str, Any]:
        model.eval()
        recs: list[IWDDPredictionRecord] = []
        with torch.no_grad():
            for batch in loader:
                if use_feat_cache:
                    feats_in = batch["feats"].to(device)
                    frame_logits, mod_logits, _ = model.forward_from_features(feats_in)
                    f_probs = torch.sigmoid(frame_logits).cpu().numpy()
                    m_probs = torch.softmax(mod_logits, dim=1).cpu().numpy()
                    bs = feats_in.size(0)
                elif arch == "spotter":
                    x = batch["frames"].to(device)
                    frame_logits, mod_logits, _ = model(x)
                    f_probs = torch.sigmoid(frame_logits).cpu().numpy()
                    m_probs = torch.softmax(mod_logits, dim=1).cpu().numpy()
                    bs = x.size(0)
                else:
                    x = batch["frames"].to(device)
                    bin_l, mod_logits, attn = model(x)
                    b_probs = torch.sigmoid(bin_l).cpu().numpy()
                    m_probs = torch.softmax(mod_logits, dim=1).cpu().numpy()
                    attn_np = attn.cpu().numpy()
                    bs = x.size(0)

                for i in range(bs):
                    vid = batch["meta"]["video_id"][i]
                    gt_pos = bool(batch["y_bin"][i].item() > 0.5)
                    gt_mod = str(batch["meta"]["event_type"][i])
                    gt_onset = float(batch["meta"]["onset_sec"][i])
                    tod = str(batch["meta"]["time_of_day"][i])
                    dur = float(batch["meta"]["duration_sec"][i])
                    fps_v = float(batch["fps"][i].item())
                    idxs = batch["indices"][i].numpy()

                    if arch == "spotter":
                        dec = decode_evidence_curve(
                            vid, f_probs[i], idxs, fps_v, m_probs[i]
                        )
                        pred_pos, pred_onset, pred_conf = (
                            dec.is_dumping, dec.onset_timestamp_sec, dec.confidence
                        )
                    else:
                        conf = float(b_probs[i])
                        pred_pos = conf >= 0.5
                        pk = int(np.argmax(attn_np[i]))
                        pred_onset = round(float(idxs[pk]) / max(fps_v, 1e-3), 2) if pred_pos else -1.0
                        pred_conf = conf

                    recs.append(
                        IWDDPredictionRecord(
                            video_id=vid,
                            gt_is_positive=gt_pos,
                            gt_event_type=gt_mod,
                            gt_onset_sec=gt_onset,
                            time_of_day=tod,
                            duration_sec=dur,
                            pred_is_positive=pred_pos,
                            pred_onset_sec=pred_onset,
                            pred_confidence=pred_conf,
                        )
                    )
        return compute_iwdd_metrics(recs)

    for _ in range(1, epochs + 1):
        model.train()
        for batch in train_loader:
            y_bin = batch["y_bin"].to(device)
            y_mod = batch["y_mod"].to(device)
            y_win = batch["y_win"].to(device)
            optimizer.zero_grad()
            if use_feat_cache:
                feats_in = batch["feats"].to(device)
                frame_logits, mod_logits, _ = model.forward_from_features(feats_in)
                loss = bce_fn(frame_logits, y_win) + 0.5 * ce_fn(mod_logits, y_mod)
            elif arch == "spotter":
                x = batch["frames"].to(device)
                frame_logits, mod_logits, _ = model(x)
                loss = bce_fn(frame_logits, y_win) + 0.5 * ce_fn(mod_logits, y_mod)
            else:
                x = batch["frames"].to(device)
                bin_l, mod_logits, _ = model(x)
                loss = bce_fn(bin_l, y_bin) + 0.5 * ce_fn(mod_logits, y_mod)
            loss.backward()
            optimizer.step()

        val_metrics = _eval_loader(val_loader)
        val_f1 = float(val_metrics["overall"]["f1"])
        if val_f1 >= best_val_f1:
            best_val_f1 = val_f1
            torch.save(
                {
                    "arch": arch_tag,
                    "model_state_dict": model.state_dict(),
                    "num_frames": num_frames,
                    "img_size": 224,
                    "best_val_f1": best_val_f1,
                },
                best_ckpt,
            )

    ckpt = torch.load(best_ckpt, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    test_metrics = _eval_loader(test_loader)
    elapsed_sec = round(time.perf_counter() - t_start, 2)
    payload = {
        "architecture": arch_tag,
        "device": str(device),
        "cached_features": use_feat_cache,
        "epochs": epochs,
        "elapsed_seconds": elapsed_sec,
        "checkpoint": str(best_ckpt),
        "split_counts": {k: len(v) for k, v in splits.items()},
        "test_metrics": test_metrics,
    }
    (reports_dir / f"{arch_tag}_d11_metrics.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    return payload
