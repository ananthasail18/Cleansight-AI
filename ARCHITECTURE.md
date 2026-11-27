# CleanSight AI: Project Architecture & Technical Design Document

**Project Title:** CleanSight AI — Modular Multi-Stage Illegal Roadside Waste Dumping Detection & Surveillance System  
**Current Phase:** Module 1 Complete (Anonymous Tracking & Detection)  
**Academic Target / Alignment:** International Conference on Scientific Advances in Natural and Technological Sciences (SAINTS 2027) — *Track 4: From Innovation to Implementation*  
**Document Purpose:** System Overview, Architectural Rationale, Implementation Status, and Pilot Roadmap for Faculty & Project Reviewers.

---

## 1. Executive Summary & Problem Statement

### 1.1 The Civic & Environmental Problem
Illegal roadside waste dumping poses severe municipal hazards, soil contamination, and urban blight. While cities possess extensive CCTV camera networks, manual monitoring is unscalable, expensive, and error-prone. Municipal authorities need an automated, real-time alert system capable of detecting unlawful waste disposal events while strictly respecting citizen privacy and ethical AI standards.

### 1.2 The Core Technical Gap in Computer Vision
Existing academic works and competition baselines (such as those using pure action recognition models like VideoMAE, 3D-CNNs, or X-CLIP on the MIVIA-IWDD benchmark) achieve moderate baseline results (~0.79 $F_1$-score) but suffer from fundamental architectural bottlenecks when deployed in real-world surveillance:
1. **The Temporal Scale Mismatch:** Standard spatio-temporal video transformers process short sliding temporal windows (16–64 frames / 1–3 seconds). A dumping event, however, is a **state transition**: a vehicle arrives, idles, drops an object in 2 seconds, and the waste persists for hours. If an action model misses the fleeting 2-second drop gesture (due to occlusion or night blur), the entire incident is lost.
2. **The "Hard Negative" Confounding Challenge:** Routine civic actions visually mimic dumping (e.g., tying a shoelace, picking up dropped keys, setting down a heavy grocery bag temporarily, or municipal sanitation workers clearing bins). Pure action classifiers lack localized spatial tracking to verify if an item was *left behind* or *retrieved*.
3. **Severe Spatial Downsampling:** Transformer models require frames downsampled to $224 \times 224$ pixels. At that resolution, small thrown objects (bottles, bags) shrink to tiny $3 \times 3$ pixel noise patches in wide CCTV scenes.

### 1.3 The CleanSight AI Solution
CleanSight AI solves this by introducing a **decoupled, multi-stage hybrid architecture**. Instead of expecting one monolithic network to process everything, CleanSight AI separates **Spatial Tracking (Module 1)**, **Fine-Grained Action Recognition (Module 2)**, **Persistent Scene-Change Detection (Module 3)**, and **Multi-Modal Event Fusion (Module 4)**.

```mermaid
flowchart TD
    subgraph Inputs["1. Video Ingestion"]
        A["Surveillance CCTV Feeds\n(CCTV / MIVIA-IWDD / RTSP)"]
    end

    subgraph Mod1["Module 1: Anonymous Detection & Tracking (Completed)"]
        B["YOLO11n Detector\n(People & Vehicles at 640px)"]
        C["ByteTrack MOT + Kalman Filter\n(Two-Stage Association)"]
        D["Kinematic Trajectory Manager\n(Deterministic Color Trails & CSV)"]
        B --> C --> D
    end

    subgraph Mod2["Module 2: Action Recognition (Roadmap)"]
        E["Spatial RoI Cropping\n(Focus on Active Agents)"]
        F["VideoMAE / X-CLIP Classifier\n(Static vs. Dynamic Disposal Actions)"]
        E --> F
    end

    subgraph Mod3["Module 3: Scene Anomaly & Persistence (Roadmap)"]
        G["Temporal Scene-Change Engine\n(Pre-arrival vs. Post-departure)"]
        H["Stationary Waste Persistence Check\n(Confirms Abandoned Object)"]
        G --> H
    end

    subgraph Mod4["Module 4: Hybrid Event Fusion & Alerting"]
        I["Event Fusion Logic Engine\n(Track + Action + Persistent Object)"]
        J["Incident Alert & Review Dashboard\n(Exportable Telemetry & Video Log)"]
        I --> J
    end

    Inputs --> Mod1
    D -->|Target RoI Bounding Boxes| Mod2
    D -->|Temporal Arrival/Departure Timestamps| Mod3
    F -->|Disposal Action Confidence| I
    H -->|Stationary Object Confirmation| I
```

---

## 2. System Architecture: Modular Decomposition

| Module | Core Functionality | Primary Tech Stack | Status |
| :--- | :--- | :--- | :--- |
| **Module 1** | Anonymous Person & Vehicle Tracking, Trajectory Modeling | YOLO11n, ByteTrack, Kalman Filter, OpenCV, Pandas | **Complete & Verified** |
| **Module 2** | Localized Disposal Action Recognition (Static vs. Dynamic) | VideoMAE / X-CLIP, PyTorch, Sliding-Window RoI | Planned / Research Stage |
| **Module 3** | Background Modeling & Persistent Scene-Change Detection | Background Subtraction / Dual-Time Patch ViT | Planned |
| **Module 4** | Spatio-Temporal Hybrid Event Fusion & Review Dashboard | Rule/Bayesian Fusion Engine, FastAPI, Kafka / SQLite | Planned |

---

## 3. Deep-Dive: Module 1 (Currently Implemented)

Module 1 establishes the spatial and kinematic foundation of the system.

### 3.1 Object Detection (`src/detection/detector.py`)
* **Model:** Ultralytics YOLO11n (`yolo11n.pt`).
* **Active Classes:** Filtered strictly to urban mobility classes: `person (0)`, `car (2)`, `motorcycle (3)`, `bus (5)`, `truck (7)`.
* **Resolution:** Operates at $640 \times 640$, preserving spatial fidelity of small objects and pedestrians.
* **Pretrained Limitation Diagnostic:** Evaluates the absence of dedicated `garbage_bag` classes in COCO pretrained weights, documenting false triggers on proxy classes (`backpack`, `handbag`, `suitcase`) to justify custom waste detectors in subsequent stages.

### 3.2 Anonymous Tracking (`src/tracking/bytetrack.py`)
* **Algorithm:** High-performance two-stage ByteTrack.
  * **Stage 1 (High-Confidence):** Matches detections ($\ge 0.25$) against existing active/lost tracks via Kalman Filter state prediction and IoU distance.
  * **Stage 2 (Low-Confidence Recovery):** Matches remaining low-confidence detections ($0.10 \le \text{conf} < 0.25$) against unmatched tracks to seamlessly recover from brief occlusions (e.g., walking behind utility poles or vehicles).
* **Class-Aware Cost Gating:** Enforces an infinite assignment cost penalty across different classes, preventing ID swaps between pedestrians and vehicles.
* **Lifecycle Management:** Tracks remain alive during temporary occlusion for up to `track_buffer` frames (scaled by frame rate) before deletion.

### 3.3 Trajectory & Data Engine (`src/tracking/trajectory.py`)
* **Kinematics:** Calculates displacement distance, path length, and directional vectors using bottom-center anchor points.
* **Deterministic ID Visualization:** Color-codes bounding boxes and trajectory polylines deterministically from the anonymous track ID, accompanied by live processing FPS and frame HUD.
* **Standardized Data Schema:** Exports frame-by-frame CSV telemetry:
  $$\text{Columns: } [video\_id, frame\_number, timestamp, track\_id, object\_class, conf, x_1, y_1, x_2, y_2]$$

---

## 4. Privacy-by-Design & Ethical Guardrails

A defining strength of CleanSight AI is its strict compliance with ethical and trustworthy AI guidelines (aligning with SAINTS 2027 Track 4: *Trustworthy, Explainable, and Human-Centered AI*):

1. **Temporary Ephemeral IDs Only:** Track IDs are temporary integers assigned within a single video session. When a video terminates, all internal tracker counters reset to zero.
2. **Zero Biometrics / Facial Recognition:** The system relies strictly on 2D bounding boxes and geometric centroids. No face detection, facial embeddings, gait analysis, or biometric vectors are extracted or stored.
3. **No Cross-Camera Identity Stalking:** Citizens moving through a city are not linked across cameras during normal routine passage.
4. **No Autonomous Penalty Dispensation:** CleanSight AI serves as a decision-support filter for municipal officers, not an automated fine-issuing black box.

---

## 5. Dataset Strategy & Benchmarking

### 5.1 Primary Benchmark: MIVIA-IWDD
* **Dataset:** Original 400-video MIVIA-IWDD benchmark (200 positive dumping events, 200 hard negative control videos).
* **Integrity Guardrails:** Automated inspection scripts (`inspect_mivia_iwdd_dataset()`) ensure existing annotations are inspected before new ones are created, protect raw videos as read-only, and explicitly flag warnings if the newer 500-video version is mistakenly substituted.

### 5.2 Multi-Camera Pilot Strategy
Because no public dataset combines multi-camera synchronized streams with illegal dumping, CleanSight AI adopts a **tri-fold validation strategy**:
1. **Dumping Action & Anomaly Evaluation:** Validated against MIVIA-IWDD.
2. **Multi-Camera Vehicle/Pedestrian Tracking:** Validated against public multi-camera benchmarks (**CityFlowV2 / AI City Challenge** for vehicles; **Wildtrack** for pedestrians).
3. **Final End-to-End Pilot:** Staged 2-to-3 camera deployment in a controlled campus setting using non-biometric spatial-temporal handoffs.

---

## 6. Implementation & Verification Status

* **Language & Frameworks:** Python 3.11, PyTorch, OpenCV, Ultralytics, Pandas, Scipy, NumPy.
* **Unit & Integration Test Suite (`tests/test_module1.py`):** 7/7 comprehensive tests passing:
  * Configuration validation and privacy invariant locks.
  * Multi-format video reading (`.mp4`, `.avi`, `.mov`, `.mkv`) and FPS/resolution verification.
  * MIVIA-IWDD 400-vs-500 dataset audit logic.
  * ByteTrack Stage-2 low-confidence association and Kalman occlusion recovery.
  * End-to-end synthetic video generation, playable MP4 encoding, and CSV telemetry generation.
  * Notebook schema validation (`nbformat`).
* **Interactive Google Colab GPU Pipeline:** `notebooks/01_anonymous_tracking.ipynb` ready for immediate cloud execution on Tesla T4 GPUs.
* **Code Repository:** Publicly available on GitHub at `https://github.com/ananthasail18/Cleansight-AI`.

---

## 7. Immediate Next Steps (Roadmap)

1. **Run Module 1 Benchmarks on Real MIVIA Footage:** Process sample positive and negative clips from MIVIA-IWDD on Colab T4 GPU to establish empirical FPS throughput, tracking duration curves, and occlusion recovery metrics.
2. **Develop Module 2 (Action Recognition):** Integrate VideoMAE / X-CLIP fine-tuned on temporal RoI crops corresponding to active track trajectories.
3. **Prepare Conference Paper for SAINTS 2027:** Submit research under **Track 4 (From Innovation to Implementation)** focusing on *Privacy-Preserving Spatio-Temporal Video Tracking for Smart Municipal Waste Monitoring*.
