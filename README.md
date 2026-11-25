# CleanSight AI — Module 1: Anonymous Person Detection and Tracking

Module 1 implements a modular, privacy-preserving video pipeline that detects people and vehicles in recorded CCTV footage and tracks them with **temporary, per-video anonymous IDs** using **YOLO11n + ByteTrack**. This module forms the foundation for a multi-stage illegal roadside garbage dumping detection system.

> **Strict Module 1 Scope:** Only Module 1 is implemented here. Future stages (VideoMAE, CNN-LSTM, scene-change detection, hybrid event fusion, and the review dashboard) are intentionally excluded.

---

## Project Structure

```text
clean ai/
├── datasets/
│   ├── raw/                     # Place original 400-video MIVIA-IWDD clips here (read-only)
│   ├── processed/               # Reserved for downstream preprocessed artifacts
│   └── annotations/             # Existing MIVIA-IWDD annotations (inspect before creating new ones)
├── experiments/                 # Timestamped experiment JSON logs & run logs
├── notebooks/
│   └── 01_anonymous_tracking.ipynb
├── outputs/
│   ├── videos/                  # Exported annotated MP4 videos (original FPS & resolution)
│   ├── tracking/                # Per-video tracking CSV exports
│   └── reports/                 # Run summary reports (JSON & CSV)
├── src/
│   ├── __init__.py
│   ├── pipeline.py              # End-to-end Module 1 orchestrator
│   ├── detection/
│   │   ├── __init__.py
│   │   └── detector.py          # YOLO11n detector + garbage-bag limitation probe
│   ├── preprocessing/
│   │   ├── __init__.py
│   │   └── video_reader.py      # Video validation, metadata, read-only reader, dataset audit
│   ├── tracking/
│   │   ├── __init__.py
│   │   ├── bytetrack.py         # Two-stage ByteTrack + Kalman filter + class-aware gating
│   │   └── trajectory.py        # Trajectory trails, consistent colors, HUD, CSV export
│   └── utils/
│       ├── __init__.py
│       ├── config.py            # Typed configs & privacy/dataset guardrails
│       └── logger.py            # Console/file logging & hardware/experiment recorder
├── tests/
│   └── test_module1.py          # Unit & synthetic-video pipeline verification tests
├── README.md
└── requirements.txt
```

---

## Dataset Policy (MIVIA-IWDD Original 400-Video Version)

- **Benchmark:** MIVIA-IWDD Original 400-Video Version (`200` positive dumping clips + `200` negative clips).
- **References:**
  - Repository: <https://github.com/MiviaLab/IllegalWasteDumping>
  - Official Contest Page: <https://mivia.unisa.it/iwddcontest2026/index.html>
- **Guardrails enforced by `src/preprocessing/video_reader.py` and `src/utils/config.py`:**
  1. Do **not** silently switch to the newer 500-video release (`inspect_mivia_iwdd_dataset` warns explicitly if 500 videos are detected).
  2. Do **not** invent dataset paths or annotations—always inspect existing directory structure and annotations first.
  3. Keep original videos strictly read-only (`VideoReader` never modifies source files).
  4. Supported input formats: `.mp4`, `.avi`, `.mov`, `.mkv`.

---

## Core Capabilities

1. **Video Input (`src/preprocessing/video_reader.py`)**
   - Path validation, extension checks (`MP4`, `AVI`, `MOV`, `MKV`), FPS/resolution/frame-count extraction, and configurable video selection.
2. **Object Detection (`src/detection/detector.py`)**
   - **YOLO11n** (`yolo11n.pt`) filtered to COCO target classes:
     - `0: person`, `2: car`, `3: motorcycle`, `5: bus`, `7: truck`
   - Includes `inspect_pretrained_class_coverage()` and `evaluate_garbage_bag_detection()` to document pretrained COCO limitations for garbage bags and keep a clean `custom_weights_path` hook for future fine-tuned waste weights.
3. **Anonymous Tracking (`src/tracking/bytetrack.py`)**
   - Two-stage **ByteTrack** with Kalman filter (`KalmanFilterXYAH`):
     - Stage 1 associates high-confidence boxes (`>= 0.25`) with tracked + lost pools.
     - Stage 2 associates remaining active tracks with low-confidence boxes (`0.10 - 0.25`) to recover temporary occlusions.
     - Class-aware cost gating prevents cross-class ID swaps between people and vehicles.
     - Temporary IDs reset per video session (`tracker.reset()`).
4. **Visualization & Export (`src/tracking/trajectory.py`, `src/pipeline.py`)**
   - Deterministic color per `track_id`, bounding boxes, class + confidence labels, movement trajectory trails, frame counter, and live processing FPS HUD.
   - CSV export (`outputs/tracking/<video_id>_tracking.csv`) with exact columns:
     `video_id, frame_number, timestamp, track_id, object_class, detection_confidence, bounding_box_x1, bounding_box_y1, bounding_box_x2, bounding_box_y2`
   - Playable MP4 export (`outputs/videos/<video_id>_tracked.mp4`) preserving original FPS and resolution, verified via OpenCV readback.
5. **Experiment Logging (`src/utils/logger.py`)**
   - Logs model name/version, tracker parameters, GPU device name (or CPU fallback), processing FPS, frames processed, unique track IDs, and per-class detection statistics into `experiments/` and `outputs/reports/`.

---

## Privacy-by-Design Guarantees

- Temporary per-video anonymous IDs only (`reset_ids_per_video=True`).
- No facial recognition and no biometric feature extraction/storage.
- No cross-camera or cross-video identity matching.
- No Aadhaar integration and no automated penalty generation.

---

## Pretrained Detection & Tracking Limitations

1. **No Pretrained Garbage Bag Class:** COCO-pretrained YOLO11n contains 80 general classes (`person`, `car`, `motorcycle`, `bus`, `truck`, etc.) and has **no** `garbage_bag`, `waste`, `trash`, or `litter` class. Black or tied trash bags may go undetected or be misclassified as `backpack`, `handbag`, or `suitcase`. Custom fine-tuning will be needed in a subsequent module using `DetectionConfig.custom_weights_path`.
2. **Prolonged Occlusion:** ByteTrack maintains lost tracks for `max_time_lost = round(fps / 30 * track_buffer)` frames using linear constant-velocity Kalman predictions. Full occlusions longer than `max_time_lost` or abrupt direction changes while occluded can cause a new anonymous ID upon reappearance.
3. **CCTV Compression & Low Light:** Nighttime IR footage, severe rain, motion blur, or distant small pedestrians in MIVIA-IWDD clips can reduce YOLO11n recall at `imgsz=640`.
4. **Single-Camera Scope:** Because cross-camera tracking and appearance Re-ID are disabled for privacy, a person leaving and re-entering the frame later receives a new temporary anonymous ID.

---

## How to Execute in Google Colab (GPU)

1. **Open Google Colab** and upload this project folder to Google Drive (e.g., `MyDrive/CleanSightAI`) or clone your repository inside Colab (`/content/clean-ai`).
2. **Select a GPU Runtime:** In Colab, go to **Runtime → Change runtime type → Hardware accelerator → T4 GPU** (or L4 / A100), then click **Save**.
3. **Upload / Place Dataset:** Place the **original 400-video MIVIA-IWDD** dataset in Google Drive (e.g., `MyDrive/CleanSightAI/datasets/raw` or a dedicated Drive path) without altering original clips.
4. **Open `notebooks/01_anonymous_tracking.ipynb`** in Colab:
   - Run **Section 1** to install `ultralytics`, `lap`, `opencv-python-headless`, `pandas`, `matplotlib`, and `tqdm`.
   - Run **Section 2** to mount Google Drive and configure `PROJECT_ROOT` and `DATASET_RAW_DIR`.
   - Run **Section 3** to verify CUDA GPU availability (`torch.cuda.get_device_name(0)`).
   - Run **Section 4** to audit the 400-video MIVIA-IWDD folder and inspect existing annotations.
   - Run **Sections 5–9** to execute YOLO11n + ByteTrack on your selected clip, evaluate pretrained garbage-bag limitations, inspect trajectory plots and tracking CSVs, preview the annotated video, and inspect saved experiment logs.

---

## Local Setup & Running Unit Tests

```bash
pip install -r requirements.txt
pytest tests/ -v
```

> **Note on Local vs. Colab Verification:** Local development environments without an NVIDIA GPU, `yolo11n.pt` weights, or the MIVIA-IWDD dataset can validate code structure, ByteTrack occlusion logic, video I/O, CSV formatting, and MP4 encoding using synthetic tests (`tests/test_module1.py`). End-to-end real CCTV detection/tracking performance **must** be verified directly on actual MIVIA-IWDD footage in Google Colab GPU before drawing conclusions about real-world tracking accuracy.
