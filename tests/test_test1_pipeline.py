"""Unit and integration tests for Test 1 (Ring Buffer, Trigger, Re-ID, Best-Shot)."""

from __future__ import annotations

import numpy as np
import torch

from src.action.dumping_trigger import CleanSightNet, DumpingDecision, DumpingTrigger
from src.forensics.best_shot import BestShotHarvester
from src.preprocessing.ring_buffer import RollingRingBuffer
from src.tracking.reid import (
    compute_exit_kinematics,
    cosine_similarity,
    extract_attire_embedding,
)


def test_ring_buffer_slice_and_clear() -> None:
    buf = RollingRingBuffer(max_seconds=5.0, fps=2.0)
    for i in range(15):
        frame = np.full((64, 64, 3), i, dtype=np.uint8)
        buf.push(i, i * 0.5, frame)

    assert len(buf) == 10  # 5s * 2fps = 10 frames max
    sliced = buf.slice_window(start_sec=4.0, end_sec=6.0)
    assert [f.frame_number for f in sliced] == [8, 9, 10, 11, 12]

    buf.clear()
    assert len(buf) == 0


def test_cleansight_net_forward_shapes() -> None:
    model = CleanSightNet(num_modalities=3, pretrained_backbone=False)
    x = torch.randn(2, 4, 3, 64, 64)
    bin_logit, mod_logits, attn = model(x)
    assert bin_logit.shape == (2,)
    assert mod_logits.shape == (2, 3)
    assert attn.shape == (2, 4)
    assert torch.allclose(attn.sum(dim=1), torch.ones(2), atol=1e-5)


def test_attire_embedding_and_exit_kinematics() -> None:
    frame_a = np.zeros((200, 200, 3), dtype=np.uint8)
    frame_a[20:100, 40:120] = (0, 0, 220)   # Red shirt
    frame_a[100:180, 40:120] = (200, 0, 0)  # Blue pants

    frame_b = np.zeros((200, 200, 3), dtype=np.uint8)
    frame_b[20:100, 40:120] = (0, 220, 0)   # Green shirt
    frame_b[100:180, 40:120] = (200, 0, 0)  # Blue pants

    box = np.array([40, 20, 120, 180], dtype=np.float32)
    emb_a1 = extract_attire_embedding(frame_a, box, "person")
    emb_a2 = extract_attire_embedding(frame_a, box, "person")
    emb_b = extract_attire_embedding(frame_b, box, "person")

    assert cosine_similarity(emb_a1, emb_a2) > 0.99
    assert cosine_similarity(emb_a1, emb_b) < 0.90

    kin = compute_exit_kinematics([(10.0, 50.0, 0.0), (110.0, 50.0, 1.0)])
    assert kin["cardinal_direction"] == "EAST"
    assert kin["speed_px_s"] == 100.0


def test_best_shot_prefers_sharper_crop() -> None:
    harvester = BestShotHarvester()
    sharp_frame = np.zeros((240, 240, 3), dtype=np.uint8)
    # High-contrast checkerboard pattern inside bbox
    sharp_frame[40:180:4, 60:160:4] = 255
    blur_frame = np.full((240, 240, 3), 128, dtype=np.uint8)

    box = np.array([60, 40, 160, 180], dtype=np.float32)
    res = harvester.harvest(
        video_id="unit_test",
        track_id=7,
        object_class="person",
        observations=[
            (0, 0.0, blur_frame, box),
            (1, 0.04, sharp_frame, box),
        ],
        output_dir=None,
    )
    assert res is not None
    assert res.frame_number == 1
    assert res.sharpness_laplacian > 10.0


def test_dumping_trigger_no_checkpoint() -> None:
    trig = DumpingTrigger(checkpoint_path=None)
    dec = trig.evaluate_frames("vid_x", [np.zeros((64, 64, 3), dtype=np.uint8)], fps=25.0)
    assert isinstance(dec, DumpingDecision)
    assert dec.is_dumping is False
    assert dec.trigger_source == "none"
