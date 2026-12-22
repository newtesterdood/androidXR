# Android XR Vision Platform Architecture

Unified capture, live HUD sync, and commercial-safe perception stack powering both **`DecompositionVision`** and **`ConditionVision`**, designed to run today in mobile/desktop browsers and port directly to **Jetpack XR (`XREAL Aura`)**.

---

## 1. Unified Sub-Projects

Both vertical applications share one core acquisition, guidance, WebSocket sync, and catalog pipeline ([`scanner-app/`](./scanner-app/) + [`server/main.py`](./server/main.py)):

| Sub-Project | Domain Focus | Primary Outputs | Workspace |
| :--- | :--- | :--- | :--- |
| **`DecompositionVision`** | Hardware components, electronics, tools, and field-serviceable assemblies (e.g., `DualSense_CFI_ZCT1W`) | Interactive 3D exploded `.glb` overlays, part leader lines, serial/model OCR, verified OEM maintenance manuals | [`DecompositionVision/`](./DecompositionVision/) |
| **`ConditionVision`** | Surface degradation and fixed infrastructure — metal corrosion/rust, asphalt potholes, road cracks, HVAC/pipe utilities | Condition severity grading (`None`/`Baseline`, `Fair`, `Poor`, `Severe`), `analysis_overlay.jpg` defect heatmaps, and `t0 → t1` topological change detection | [`ConditionVision/`](./ConditionVision/) |

---

## 2. 4-Tier Progressive Capability Matrix

The stack degrades gracefully without hardware lock-in and unlocks server/XR capabilities progressively:

| Tier | Topology | Capture & Guidance | Perception & Analysis | Spatial HUD & Assets |
| :--- | :--- | :--- | :--- | :--- |
| **Tier 1** | **Phone Only** *(offline)* | Live camera, 12-sector ring / 6-sector arc guidance, Laplacian sharpness gating | On-device MediaPipe (`ObjectDetector`, `ImageEmbedder`, `InteractiveSegmenter`, `GestureRecognizer`) | Local Three.js exploded 3D overlays & catalog cache |
| **Tier 2** | **Phone + Aura Glasses** *(direct HUD)* | Mirrored camera view + synced `% Capture` ring/arc on optical see-through HUD | Phone edge inference driving HUD annotations and remote commands | Synced 3D DualSense/part overlays (`overlay_state`) and gaze/tap triggers |
| **Tier 3** | **Phone + Server** *(laptop/edge)* | Burst keyframe upload (`POST /api/captures`) or MP4/WebM video capture (`POST /api/captures/video`) | `ffmpeg` sharp keyframe extraction, HSV/LAB/edge severity scoring + `analysis_overlay.jpg`, Step 2 ML & `.glb` builds | Persistent asset catalog (`GET /api/catalog`) with keyframe strips and source videos |
| **Tier 4** | **Phone + Aura + Server** *(full stack)* | Full 3-node real-time sync (`scanner` ↔ FastAPI hub ↔ `viewer`) | Live capture guidance + automated server analysis + instant `capture_saved` HUD catalog refresh | Remote HUD control (`start_capture`, `finish_capture`, `reset_capture`, `open_overlay`, `close_overlay`) + synced heatmaps & 3D `.glb` |

---

## 3. Capture Modes & Inspection Profiles

### Capture Modes (`captureMode`)

| Mode ID | HUD Label | Geometry | Sectors | Target Use Case |
| :--- | :--- | :--- | :---: | :--- |
| `orbit` | `Orbit 360°` | Full 360° radial ring | `12` | Walk around stationary equipment, furniture, or machinery |
| `rotate` | `Rotate Object` | Full 360° radial ring | `12` | Hold camera steady while rotating a handheld object/component |
| `surface` | `Fixed / Surface` | 180° front-arc fan | `6` | Fixed walls, pipes, roads, facades, and utilities that cannot be orbited 360° |

### Inspection Profiles (`inspectionProfile`)

| Profile ID | HUD Label | Analysis Focus | Severity Output |
| :--- | :--- | :--- | :--- |
| `general` | `General` | Baseline object cataloging and multi-view 3D reconstruction prep | Coverage `%`, sharp keyframes |
| `corrosion` | `Corrosion` | Rust/oxidation HSV + LAB chroma segmentation on metal, pipes, and HVAC | `affectedPercent`, grade (`None`/`Baseline`, `Fair`, `Poor`, `Severe`), `analysis_overlay.jpg` |
| `road_damage` | `Road / Crack` | Asphalt pothole contour and linear crack edge-density analysis | `affectedPercent`, grade (`None`/`Baseline`, `Fair`, `Poor`, `Severe`), `analysis_overlay.jpg` |

---

## 4. Commercial-Safe Model Stack (Apache 2.0 / CC BY 4.0)

All production models and reference training datasets exclude copyleft (**AGPL-3.0** Ultralytics `YOLOv8`/`YOLO11`/`YOLOE`) and non-commercial (**CC-BY-NC**, **Roboflow PML 1.0**) weights. See [`references/edge-detection-models.md`](./references/edge-detection-models.md) for licensing audits and dataset citations.

### Step 1 — Active Web & Server Baseline
- **Phone / Browser Edge (Apache 2.0):**
  - MediaPipe `ObjectDetector` (COCO-80 live boxes; upright `<canvas>` + CPU delegate on Android Chrome portrait video)
  - MediaPipe `ImageEmbedder` (local few-shot cosine matching)
  - MediaPipe `InteractiveSegmenter` (`MagicTouch` point/stroke segmentation for arbitrary pipes, surfaces, and parts)
  - MediaPipe `GestureRecognizer` (hands-free explode/capture triggers)
- **Server Pipeline ([`server/main.py`](./server/main.py)):**
  - `ffmpeg` temporal sampling + sharpness selection from uploaded video streams
  - Deterministic HSV / CIE LAB / edge-density condition analyzers emitting severity grades and `analysis_overlay.jpg` heatmaps

### Step 2 — Upgraded Perception, Retrieval & 3D Pipeline
- **Edge Detection & Instance Contours:** `RF-DETR-Seg` Nano (**Apache 2.0**; exclude `rfdetr[plus]` PML 1.0) exported to ONNX Runtime Mobile / LiteRT — NMS-free polygon masks for tools, potholes, and corrosion regions.
- **Monocular Surface Topology:** `Depth Anything V2 Small` (**Apache 2.0**; exclude Base/Large/Giant CC-BY-NC-4.0) for metric-relative depth cues and `t0 → t1` surface deformation tracking.
- **Few-Shot Catalog Retrieval:** `DINOv2` visual embeddings stored per catalog entry for zero-retraining object/asset re-identification.
- **OCR & Manual Grounding:** `Florence-2` (or Gemini Vision + Search grounding) for reading nameplate/serial codes and linking OEM service manuals.
- **On-Demand 3D Reconstruction:** `SF3D` (Stable Fast 3D) / `TripoSR` for fast `.glb` exterior shells from partial captures; photogrammetry / Gaussian splatting for 85–100% full orbits; authored multi-part `.glb` assemblies for internal exploded views.
- **Commercial-Safe Training Datasets:** RDD2022 (road cracks/potholes), Objects365, Open Images V7, and CC BY 4.0 Corrosion Instance Segmentation datasets.

### Step 3 — Native Jetpack XR (`XREAL Aura`) Port Map

Grounded in [`references/README.md`](./references/README.md) (Jetpack XR `1.0.0` / `1.1.0-alpha03`, OpenXR 1.1 + `XR_ANDROID_*`):

| Web / Prototype Primitive | Native Jetpack XR / OpenXR Equivalent | Notes |
| :--- | :--- | :--- |
| MediaPipe `ObjectDetector` + 2D boxes | `androidx.xr.arcore` (`AugmentedObject`) + Camera2/CameraX + `RF-DETR-Seg` → **`SpatialAnnotation`** (`XR_ANDROID_spatial_annotation_tracking`) | Lift arbitrary 2D detections into persistent 3D tracked quads |
| Three.js exploded `.glb` + leader lines | `androidx.xr.scenecore` (`GltfModelEntity`, `InteractableComponent`, `MovableComponent`, `SpatialPanel`) | Native 6DoF stereoscopic rendering & system gaze+pinch interaction |
| MediaPipe `GestureRecognizer` | `androidx.xr.arcore` `Hand` (26 `HandJointType` poses) + `XR_EXT_hand_tracking` | Sub-frame HMD-space skeletal poses without camera ML overhead |
| `ConditionVision` `t0 → t1` topology diff | `XR_ANDROID_scene_meshing` + `XR_ANDROID_depth_texture` + `Depth` / `hitTest` | Anchor surface meshes across inspection timestamps to quantify spalling, rust growth, or pothole depth delta |
| Aura HUD `viewer.html` | Compose XR (`Subspace`, `SpatialPanel`) / `androidx.xr.glimmer` (projected AI glasses) | Optical see-through dark-slate translucent glass and high-contrast severity semantics |

---

## 5. Server API & WebSocket Contract

Implemented in [`server/main.py`](./server/main.py) and consumed by [`scanner-app/`](./scanner-app/) (scanner + `viewer.html`):

### WebSocket Hub: `WS /ws?role=scanner|viewer`

| Direction | `type` | Payload Summary |
| :--- | :--- | :--- |
| Hub → All | `peers` | `{ scanners, viewers }` live peer counts |
| Scanner → Viewers | `frame` | `{ data }` base64 JPEG mirrored camera frame |
| Scanner → Viewers | `capture_state` | `{ active, captureMode, inspectionProfile, totalSectors, capturedIndices, capturePercent, activeSector, isBlurry, prompt }` (cached for late-joining viewers) |
| Scanner → Viewers | `overlay_state` | `{ active, explodeTarget, camPos }` (cached for late-joining viewers) |
| Viewer → Scanners | `command` | `{ action }` where `action ∈ { start_capture, finish_capture, reset_capture, open_overlay, close_overlay }` |
| Hub → Viewers | `capture_saved` | `{ entry }` newly saved catalog record; triggers automatic HUD catalog refresh |

### HTTP REST Endpoints

| Method & Path | Request | Response |
| :--- | :--- | :--- |
| `GET /api/catalog` | — | `{ items: [...], scanners, viewers }` — each item includes `id`, `name`, `captureMode`, `inspectionProfile`, `capturePercent`, `frameCount`, `frameUrls`, `createdAt`, and optional `videoUrl`, `overlayUrl`, and `analysis` (`affectedPercent`, `grade`, summary/metrics) |
| `POST /api/captures` | JSON `{ name, rawLabel, modelId, captureMode, inspectionProfile, capturePercent, frames[] }` | Persists JPEG keyframes (`frame_XX.jpg`), runs optional profile condition analysis (`analysis_overlay.jpg`), updates `server/catalog/index.json`, and broadcasts `capture_saved` |
| `POST /api/captures/video` | `multipart/form-data` (`video` file + `name`, `captureMode`, `inspectionProfile`, `capturePercent`) | Saves source video, extracts sharp keyframes via `ffmpeg`, runs profile condition analysis (`analysis_overlay.jpg`), updates catalog, and broadcasts `capture_saved` |

---

## 6. Repository Map

- [`scanner-app/`](./scanner-app/) — Phone scanner (`index.html`, `app.js`, `styles.css`) and Aura HUD Viewer (`viewer.html`)
- [`server/main.py`](./server/main.py) — FastAPI WebSocket relay, catalog store, video keyframe extraction, and condition analysis hub
- [`DecompositionVision/`](./DecompositionVision/) — Interactive 3D exploded hardware preview (`dualsense-preview/`) and AR maintenance references
- [`ConditionVision/`](./ConditionVision/) — Road damage, pothole, and corrosion segmentation references
- [`references/README.md`](./references/README.md) — Jetpack XR & OpenXR capability/permission matrix and dependency baseline
- [`references/edge-detection-models.md`](./references/edge-detection-models.md) — Commercial-safe (Apache 2.0 / CC BY 4.0) model stack, AGPL-3.0 exclusions, and industrial/road datasets
