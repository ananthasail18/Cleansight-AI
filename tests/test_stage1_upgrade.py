"""Unit and smoke tests for Stage 1 R0-R4 upgrades (Spotter, D1, D8, D11)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from src.action.dumping_trigger import (
    CleanSightSpotter,
    DumpingTrigger,
    build_window_targets,
    decode_evidence_curve,
)
from src.action.trainer import (
    IWDDPredictionRecord,
    compute_iwdd_metrics,
    train_and_evaluate,
)


def test_cleansight_spotter_frozen_encoder_and_shapes() -> None:
    model = CleanSightSpotter(pretrained_backbone=False, freeze_encoder=True)
    assert all(not p.requires_grad for p in model.encoder.parameters())
    assert any(p.requires_grad for p in model.motion_proj.parameters())

    x = torch.randn(2, 8, 3, 64, 64)
    frame_logits, mod_logits, sd_weights = model(x)
    assert frame_logits.shape == (2, 8)
    assert mod_logits.shape == (2, 3)
    assert sd_weights.shape == (2, 2)
    assert torch.allclose(sd_weights.sum(dim=1), torch.ones(2), atol=1e-5)


def test_window_targets_and_hysteresis_decoder() -> None:
    ts = np.arange(0.0, 20.0, 1.0)
    targets = build_window_targets(ts, is_positive=True, onset_sec=6.0)
    # [6-3, 6+10] = [3, 16] inclusive -> 14 frames
    assert int(targets.sum()) == 14
    assert targets[2] == 0.0 and targets[3] == 1.0 and targets[16] == 1.0 and targets[17] == 0.0

    neg_targets = build_window_targets(ts, is_positive=False, onset_sec=-1.0)
    assert float(neg_targets.sum()) == 0.0

    # Hysteresis CONFIRMED
    probs = np.array([0.1, 0.2, 0.55, 0.62, 0.30, 0.15], dtype=np.float32)
    idxs = np.array([0, 25, 50, 75, 100, 125], dtype=int)
    dec = decode_evidence_curve(
        "vid_test", probs, idxs, fps=25.0,
        mod_probs=np.array([0.1, 0.8, 0.1], dtype=np.float32),
    )
    assert dec.is_dumping is True
    assert dec.decision_state == "CONFIRMED"
    assert dec.event_type == "static dumping"
    assert dec.onset_timestamp_sec == 3.0

    # Hysteresis ABSTAIN (peak between abstain_low=0.25 and enter_thresh=0.45)
    probs_ab = np.array([0.1, 0.35, 0.1], dtype=np.float32)
    dec_ab = decode_evidence_curve(
        "vid_ab", probs_ab, np.array([0, 25, 50]), fps=25.0,
        mod_probs=np.array([0.2, 0.2, 0.6], dtype=np.float32),
    )
    assert dec_ab.is_dumping is True
    assert dec_ab.decision_state == "ABSTAIN"


def test_d11_stratified_iwdd_metrics() -> None:
    recs = [
        IWDDPredictionRecord("v1", True, "static dumping", 4.0, "day", 10.0, True, 5.0, 0.9),
        IWDDPredictionRecord("v2", True, "dynamic dumping", 10.0, "night", 20.0, False, -1.0, 0.1),
        IWDDPredictionRecord("v3", False, "normal", -1.0, "day", 1800.0, False, -1.0, 0.05),
        IWDDPredictionRecord("v4", False, "normal", -1.0, "night", 1800.0, True, 12.0, 0.6),
    ]
    res = compute_iwdd_metrics(recs)
    assert res["overall"]["tp"] == 1
    assert res["overall"]["fp"] == 1
    assert res["overall"]["fn"] == 1
    assert res["overall"]["tn"] == 1
    assert res["overall"]["alarms_per_hour_neg"] == 1.0
    assert "static dumping" in res["d11_strata"]
    assert "dynamic dumping" in res["d11_strata"]
    assert res["d11_strata"]["static dumping"]["recall"] == 1.0
    assert res["d11_strata"]["dynamic dumping"]["recall"] == 0.0
    assert "day" in res["d11_strata"]
    assert "night" in res["d11_strata"]


def test_spotter_smoke_train_and_reload(tmp_path: Path) -> None:
    raw_dir = Path("datasets/raw")
    annot_dir = Path("datasets/annotations")
    split_csv = Path("datasets/metadata/recommended_video_split.csv")
    if not (raw_dir / "vid0001.mp4").exists():
        return

    res = train_and_evaluate(
        arch="spotter",
        raw_dir=raw_dir,
        annotations_dir=annot_dir,
        split_csv=split_csv,
        output_dir=tmp_path,
        epochs=1,
        batch_size=2,
        num_frames=8,
        pretrained=False,
    )
    ckpt_path = Path(res["checkpoint"])
    assert ckpt_path.exists()

    trig = DumpingTrigger(checkpoint_path=ckpt_path)
    assert trig.arch_name == "cleansight_spotter"
    dec = trig.evaluate_frames("smoke", [np.zeros((64, 64, 3), dtype=np.uint8)] * 8, fps=25.0)
    assert dec.trigger_source == "cleansight_spotter"
