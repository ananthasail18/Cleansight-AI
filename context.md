# CleanSight AI — Project Context & Architectures Reference

**Project:** CleanSight AI  
**Institution:** Department of Artificial Intelligence & Data Science, BMS College of Engineering, Bengaluru  
**Team:** Sangeetha S. (Guide), Sai Nieojitha, Ananthasai L., Nuha M N  
**Repository:** `https://github.com/ananthasail18/Cleansight-AI.git`

---

## 1. Core System Paradigm (Event-Triggered Retroactive Backtracking)

CleanSight AI avoids 24/7 mass surveillance and cascading multi-stage errors by decoupling **event triggering** from **identity tracking**:

```
[CCTV Stream (720p/1080p)]
        │
        ▼
[RollingRingBuffer (RAM, 30–35s full-res)]
        │
        ├──► Normal / No Dumping ──► Clear Buffer Immediately (0 frames tracked, Privacy-by-Design)
        │
        ▼ Dumping Triggered at t* (Static or Dynamic)
[Stage 2: Retroactive Scrubbing on [t* - 10s, end]]
        │  YOLO11n + ByteTrack + AttireAwareTracker (HSV/Luminance Re-ID)
        │  Modality Branching: person (Static) vs. car/motorcycle/truck (Dynamic)
        ▼
[Exit Kinematics (vx, vy, E/W/N/S)] ──► [Directional Topology Handover G=(V,E)]
        │
        ▼
[Stage 3: BestShotHarvester] ──► Denoised Laplacian × Scale × Frontal-Face Boost ──► Forensic Crop + Audit JSON/CSV
```

### Key Privacy & Engineering Guardrails (`src/utils/config.py`)
- `PrivacyConfig`: Temporary anonymous per-video track IDs only; no facial recognition database, no biometric storage, no Aadhaar integration, no autonomous penalties.
- **Full-Resolution Ring Buffer (`src/preprocessing/ring_buffer.py`):** Stage 1 downsamples to `224x224` for classification, while `RollingRingBuffer` keeps native `720p/1080p` frames in RAM so Stage 2 detection and Stage 3 cropping never lose resolution.

---

## 2. Implemented Module Architectures (`src/`)

| Stage | Module / File | Architecture & Key Details |
| :--- | :--- | :--- |
| **Buffer** | `src/preprocessing/ring_buffer.py` | `RollingRingBuffer`: bounded `deque` of `BufferedFrame(frame_number, timestamp_sec, frame_bgr)`, supports `slice_window()` and `clear()`. |
| **Stage 1 (`R0`)** | `src/action/dumping_trigger.py` | `CleanSightNet` (Friend's Baseline): `ResNet18` spatial encoder + 2-layer `Tanh` temporal attention pooling + binary & 3-class modality heads (`normal`, `static dumping`, `dynamic dumping`). |
| **Stage 1 (`R1–R4`)** | `src/action/dumping_trigger.py` | `CleanSightSpotter`: Frozen encoder (`requires_grad=False`) + first-order temporal-difference motion cues (`f_t - f_{t-1}`) + `mod_router` (`D1`) + slow `static_head` (`Conv1d k=5, d=2`) & fast `dynamic_head` (`Conv1d k=3, d=1`) + `[g-3s, g+10s]` window supervision (`R1`) + hysteresis/abstain decoder (`D8`). |
| **Stage 1 Trainer** | `src/action/trainer.py`, `scripts/train_stage1.py` | `MiviaStage1Dataset`, optional `--cache-features`, and `compute_iwdd_metrics()` reporting overall `P/R/F1`, `window_accuracy`, `D_norm`, `alarms_per_hour_neg`, and **`D11` strata** (`static dumping`, `dynamic dumping`, `day`, `night`). |
| **Stage 2 Detection** | `src/detection/detector.py` | `YOLODetector`: Ultralytics `YOLO11n` (COCO-pretrained `person`, `car`, `motorcycle`, `bus`, `truck`). Intentionally *not* relied on for `garbage_bag` detection. |
| **Stage 2 Tracking** | `src/tracking/bytetrack.py`, `src/tracking/reid.py` | `ByteTracker` (`KalmanFilterXYAH` + 2-stage IoU + SciPy assignment) wrapped by `AttireAwareTracker` (112-dim upper/lower HSV + V-luminance embedding, EMA $\alpha=0.15$, cosine $\ge 0.82$) + `compute_exit_kinematics()` (`EAST`/`WEST`/`NORTH`/`SOUTH`). |
| **Stage 3 Forensics** | `src/forensics/best_shot.py` | `BestShotHarvester`: `3x3` Gaussian denoising + Laplacian variance $\text{Var}(\nabla^2 I)$ × crop area scale × `2.5x` OpenCV Haar frontal-face visibility boost (persons), exporting argmax crop + annotated context frame. |
| **End-to-End Test 1** | `src/forensics/test1_runner.py`, `scripts/run_test1.py` | `Test1Pipeline`: Trigger $\rightarrow$ Ring-Buffer Backtrack $\rightarrow$ Modality-Branched Suspect Lock $\rightarrow$ Exit Kinematics $\rightarrow$ Best-Shot Export. |

---

## 3. IWDD 2026 Competition Architectures (WACV 2026 WasteVision)

Summary of the 10 participating architectures from the IWDD 2026 literature review (`Private Test: 100 unseen cross-scenario videos`):

| Rank | Team | Architecture | Test F1 (P / R) | Efficiency (PFR / MEM) | Key Lesson for CleanSight AI |
| :---: | :--- | :--- | :---: | :---: | :--- |
| **1** | **AGH-EVS** | Causal `MoViNet` + streaming state + peak pick | **0.57** (`0.47 / 0.74`) | `13.25 FPS` / `0.12 GB` | Causal streaming & high recall generalize best. |
| **2** | **GARBERUS** | Frozen `TimeSformer` (Kinetics-600) + 3 binary heads | **0.54** (`0.54 / 0.54`) | `63.59 FPS` / `0.65 GB` | Frozen video backbone + dedicated static/dynamic type head (`0.80 F1`). |
| **3** | **ARRAY** | `BLIP` (5 captions/frame) + `Sentence-BERT` + `Conv1D+BiGRU` | **0.46** (`0.49 / 0.44`) | `0.81 FPS` / `1.08 GB` | Language intent helps, but captioning is 89.7% of runtime. |
| **4** | **IMSLAB** | Frozen `VideoMAE` + motion diff + `TAM` + dual-gate/regressor | **0.42** (`0.47 / 0.38`) | `268.7 FPS` / `0.50 GB` | Motion-diff cues (`+0.139 F1`) & env-change/release cues (`D_norm 0.79`). |
| **5** | **SAFE:CAUTION** | 5-fold `Hiera` + `VideoMAEv2` ensemble (10 ckpts) | **0.42** (`0.62 / 0.32`) | `4.53 FPS` / `2.88 GB` | Only system above chance (`F1,corr 0.12`), but too heavy & conservative. |
| **6** | **WASTEBUSTERS** | Frozen `VideoMAEv2` + `Mamba` state-space model | **0.41** (`0.42 / 0.40`) | `6.97 FPS` / `1.00 GB` | Linear-time sequence head over frozen video features. |
| **7** | **SUDOPI** | `YOLOv8m` (`0.15` conf) + `BoT-SORT` + 4 novelty gates / MOG2 | **0.40** (`0.43 / 0.38`) | `15.02 FPS` / `0.33 GB` | Classical novelty gates transfer well across scenes. |
| **8** | **UNICASS** | Frozen `ResNet18` + `BiGRU` (64 frames, window labels) | **0.34** (`0.39 / 0.30`) | `744.8 FPS` / `0.53 GB` | Window supervision (`90–130` frames) beats point labels by `+0.50 F1`. |
| **9** | **WASTESCRAPPER** | Frozen `CLIP` + 1D Conv + self-attention | **0.34** (`0.50 / 0.26`) | `492.0 FPS` / `0.50 GB` | CLIP is semantically rich but action-blind (low recall). |
| **10** | **ALEXKNIGHTS** | Fine-tuned `X3D-M` (3s/16f) + sliding window (`tau=0.8`) | **0.11** (`0.50 / 0.06`) | `25.73 FPS` / `0.15 GB` | Fine-tuning deep backbones on 400 clips + hard `0.8` threshold collapses under shift. |

### Available Competition Video Backbones in Local Environment
Installed and ready to swap into `CleanSightSpotter.encoder`:
- **`transformers` (`5.14.1`):** `TimeSformer` (`facebook/timesformer-base-finetuned-k600`), `VideoMAE` (`MCG-NJU/videomae-base-finetuned-kinetics`).
- **`torchvision.models.video`:** `swin3d_t` (Video Swin), `mvit_v2_s` (MViTv2), `s3d`, `r2plus1d_18` (Kinetics-400 pretrained).

---

## 4. Dataset, Splits & Verified Results

- **Dataset:** MIVIA-IWDD (Original 400-video release: `200` positive [`100` static, `100` dynamic], `200` hard negative clips) + 400 JSON annotations (`label`, `timestamp`, `metadata`).
- **Official Stratified Split (`datasets/metadata/recommended_video_split.csv`):** `280` Train / `60` Validation / `60` Test (video-level stratified).
- **Automated Tests (`python -m pytest tests/`):** **16/16 passing** (`test_module1.py`, `test_test1_pipeline.py`, `test_stage1_upgrade.py`).
- **Test 1 End-to-End Verification (`vid0001`–`vid0004`, annotation oracle trigger):**
  - `vid0001` (`static dumping`, day): Backtracked `173` frames $\rightarrow$ `person ID 6` (`WEST`), Best-Shot Frame `168` (`Q=78.51`).
  - `vid0002` (`normal`, day): **`0` frames tracked**, ring buffer discarded in `0.446s`.
  - `vid0003` (`static dumping`, night): Backtracked `577` frames $\rightarrow$ `person ID 6` (`SOUTH`), Best-Shot Frame `386` (`Q=117.80`).
  - `vid0004` (`dynamic dumping`, day): Backtracked `332` frames $\rightarrow$ `car ID 1` (`SOUTH`), Best-Shot Frame `355` (`Q=399.56`).
- **Local 36-Video CPU Stage 1 Subset (`16 train / 8 val / 12 test`):**
  - `CleanSightNet` (`R0`): Timed out `>300s` on CPU (full backbone fine-tuning).
  - `CleanSightSpotter` (`R1–R4`, 15 epochs): Completed in `173.7s`; `D11` static recall `0.6667` (`D_norm=0.7185`), dynamic `time_mismatch=3`.

---

## 5. Immediate Next Steps
1. **Swap `CleanSightSpotter.encoder` to Kinetics-pretrained `TimeSformer` / `VideoMAE` / `swin3d_t`** + fix `.npz` cache-skip and `pos_weight` balancing.
2. **Train & evaluate on the full `280 / 60 / 60` MIVIA-IWDD split** (Kaggle free T4 GPU for one-time feature extraction, then instant CPU head ablations).
3. **Run `D12b` Coupling & Test 2 Multi-Camera Topology Handover** (`src/tracking/topology.py` + virtual camera split / Wildtrack / CityFlowV2).
