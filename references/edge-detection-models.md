# Edge Detection, Segmentation & Commercial Licensing Reference

Snapshot: **December 2026**. Focus: commercial-safe (**Apache 2.0**) models for **`DecompositionVision`** (tools, electronics, equipment, exploded overlays) and **`ConditionVision`** (road conditions, potholes, hazard contours), plus laptop-server companions.

---

## 1. Commercial-Safe (Apache 2.0) Edge Models

| Model | License | Tasks | Strengths & Best Fit |
| :--- | :--- | :--- | :--- |
| **[RF-DETR](https://github.com/roboflow/rf-detr)** *(Nano / Small / Medium / Large; **all** Segmentation sizes)* | **Apache 2.0** *(avoid `rfdetr[plus]` Atto/Femto/Pico/XL/2XL — Roboflow PML 1.0)* | Object detection + **instance segmentation** | **Top pick.** NMS-free (eliminates duplicate boxes), DINOv2 backbone excels on cluttered tools/yards, produces crisp polygon contours for pothole & silhouette overlays |
| **[D-FINE](https://github.com/Peterande/D-FINE)** *(+ D-FINE-seg)* | **Apache 2.0** | Real-time detection + segmentation | Modern real-time alternative to YOLO11 with zero copyleft requirements |
| **[RT-DETRv2](https://github.com/lyuwenyu/RT-DETR)** | **Apache 2.0** | Real-time detection (NMS-free) | Battle-tested commercial choice for vehicles, heavy machinery, and equipment |
| **[YOLOX](https://github.com/Megvii-BaseDetection/YOLOX)** *(Nano / Tiny / S)* | **Apache 2.0** | Anchor-free CNN detection | Best ultra-lightweight mobile CNN for constrained phones / edge NPUs |
| **[MediaPipe (`tasks-vision`)](https://ai.google.dev/edge/mediapipe/solutions/vision/object_detector/android)** | **Apache 2.0** | Hand gestures, 21-pt hands, 478-pt face mesh, COCO-80 detection | Keep for **[GestureRecognizer](https://ai.google.dev/edge/mediapipe/solutions/vision/gesture_recognizer/android)** and **[FaceLandmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker/android)** until native Android XR `Hand` tracking takes over. *Caveat:* `efficientdet_lite0` is limited to COCO-80 |

### Models to Avoid for Closed-Source Commercial Apps
- **Ultralytics `YOLOv8` / `YOLO11` / `YOLOE` / `YOLO-World`:** **AGPL-3.0** — requires open-sourcing your application or purchasing a commercial license. Reference clones in `ConditionVision/references/` that use Ultralytics are useful for pipeline architecture, **not** drop-in commercial weights/code.
- **Sandflow `Dust` (`dust-research-v1-2b/4b/9b`):** **CC BY-NC 4.0** — non-commercial weights only; useful for R&D prototyping, while the companion **[Sand3D](https://github.com/Sandflow-ai/sand3d)** library is **Apache 2.0** (see [dust-9b-3d-as-code.md](./dust-9b-3d-as-code.md)).

---

## 2. MediaPipe vs. Detection/Segmentation Transformers & CNNs

| Factor | MediaPipe (`tasks-vision`) | `RF-DETR` / `D-FINE` / `RT-DETRv2` / `YOLOX` |
| :--- | :--- | :--- |
| **Setup (Web + Android)** | Drop-in JS/WASM & Kotlin APIs | Export to ONNX / LiteRT (`.tflite`) + preprocessing glue |
| **Default classes** | COCO-80 only (`efficientdet_lite0`) | Fine-tune on Objects365, Open Images V7, RDD2022, or custom classes |
| **Instance contours (`*-seg`)** | General foreground/selfie masks | Per-instance polygon masks (exact pothole & object silhouettes) |
| **Hands / Face Mesh** | Best out of the box | Not included |
| **Android Chrome GPU bug** | Avoid `GPU` delegate on portrait `<video>` (draw upright crop to `<canvas>` + `CPU` delegate) | Runs via ONNX Runtime Mobile / LiteRT with explicit upright preprocessing |

---

## 3. Recommended Phone + Laptop Two-Tier Architecture

- **Phone / Future Aura (Live Edge, 30+ FPS):**
  - Fast detector/segmenter ([RF-DETR](https://github.com/roboflow/rf-detr) Nano or [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) Nano; `RF-DETR-seg` for contours).
  - [MediaPipe GestureRecognizer](https://ai.google.dev/edge/mediapipe/solutions/vision/gesture_recognizer/android) (until native Android XR `Hand` tracking on XREAL Aura).
  - Guided **3–5 s orbit capture** (or cropped burst every ~300 ms) with a **24-bucket radial `% Capture` ring** + sharpness gating (Laplacian variance) and a **"Proceed Now"** button for partial scans.
- **Laptop Server (On-Demand / Registration / Heavy ML):**
  - **Few-shot registration:** [DINOv2](https://github.com/facebookresearch/dinov2) / CLIP embeddings stored in catalog → cosine-similarity matching with zero retraining.
  - **OCR & Manual Lookup:** Florence-2 ([microsoft/dstoolkit-finetuning-florence-2](https://github.com/microsoft/dstoolkit-finetuning-florence-2)) or Gemini Vision + Search grounding to read model/serial numbers (e.g., `CFI-ZCT1W`) and fetch verified official OEM manuals.
  - **3D Reconstruction:** Partial scans → Image-to-3D ([TripoSR](https://github.com/VAST-AI-Research/TripoSR), [Stable Fast 3D](https://github.com/Stability-AI/stable-fast-3d), [InstantMesh](https://github.com/TencentARC/InstantMesh) → `.glb`); full scans (85–100%) → 3D Gaussian Splatting / photogrammetry; structured multi-part 3D-as-code (R&D / named parts + joints → `.glb`) → **[Dust 9B & Sand3D](./dust-9b-3d-as-code.md)**. Ship `.glb` back to the phone for local 60–90 FPS rendering.
  - *Note:* Scanned `.glb` models capture exterior shells only; true internal **exploded views** (like `DualSense_CFI_ZCT1W`) use authored/CAD multi-part `.glb` assets.

---

## 4. Industrial & Road Datasets (Always Verify Dataset Licenses)

- **[Objects365](https://www.objects365.org/)** (~1.8M images, 365 classes) — broad hardware, tools, and vehicles.
- **[Open Images V7](https://storage.googleapis.com/openimages/web/index.html)** ([download guide](https://storage.googleapis.com/openimages/web/download.html)) — ~1.9M images, ~600 box classes including construction vehicles, trucks, excavators, forklifts, and handheld tools.
- **[Roboflow Universe](https://universe.roboflow.com/)** — heavy equipment, PPE/construction safety, warehouse tools *(check per-dataset license: `CC BY 4.0` allows commercial use with attribution; avoid `Non-Commercial` sets)*.
- **[RDD2022 (`sekilab/RoadDamageDetector`)](https://github.com/sekilab/RoadDamageDetector)** — road damage detection (cracks, potholes) for **`ConditionVision`**.
- **Corrosion & Rust Segmentation Datasets (`ConditionVision` — pipes, HVAC, metal utilities):**
  - [Corrosion Instance Segmentation (fair / poor / severe states)](https://universe.roboflow.com/experiments-mz2uz/corrosion-rrklz) — **CC BY 4.0**
  - [Corrosion Instance Segmentation CV Dataset](https://universe.roboflow.com/a-task/corrosion-instance-segmentation) — **CC BY 4.0**
  - [Roboflow 100 — Corrosion](https://universe.roboflow.com/roboflow-100/corrosion-bi3q3) — **CC BY 4.0**
  - [beric7/corrosion_cs_classification](https://github.com/beric7/corrosion_cs_classification) — structural corrosion condition states
  - [Industrial Complexes Corrosion Segmentation](https://github.com/matejfric/Corrosion-Segmentation-in-Industrial-Complexes-in-Ostrava) ([Zenodo dataset](https://doi.org/10.5281/zenodo.11235637))
- **Surface Topology / Depth (Apache 2.0):**
  - **[Depth Anything V2 Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Small)** — **Apache 2.0** *(note: Base/Large/Giant are CC-BY-NC-4.0; stick to Small for commercial use)*.
- **Tap-to-Segment Overlay (Apache 2.0):**
  - **[MediaPipe Interactive Segmenter (`MagicTouch`)](https://ai.google.dev/edge/mediapipe/solutions/vision/interactive_segmenter/web_js)** — point/stroke segmentation for any pipe, wall, ground, or handheld object.

---

## 5. Android Export Runtimes

- **[LiteRT (`.tflite`)](https://ai.google.dev/edge/litert)** — Google's successor to TensorFlow Lite; tiny runtime (~3.2 MB), best for CNNs (`YOLOX` INT8) and Android GPU/NPU delegation.
- **[ONNX Runtime Mobile (`.onnx`)](https://onnxruntime.ai/docs/tutorials/mobile/)** — Slightly larger (~8.5 MB), best operator compatibility for transformer detectors (`RF-DETR`, `D-FINE`, `RT-DETRv2`).
