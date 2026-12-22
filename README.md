# XR Spatial Scanner — DecompositionVision & ConditionVision

A phone-first spatial scanning, deterministic product lookup, and 3D overlay prototype designed for future porting to **XREAL Aura (Project Aura / Android XR)** glasses.

It combines two workflows in one progressive web + FastAPI stack:

- **DecompositionVision** — Identify physical objects (live camera detection, offline few-shot visual matching, or deterministic barcode/QR lookup), capture handheld or 360° scans with live hand-filtered segmentation, generate instant cutout previews + async closed 360° `.glb` meshes, and inspect/manipulate 3D overlays (including a procedural 13-part exploded **PS5 DualSense `CFI-ZCT1W`** with closest-5 dynamic callouts and official manual links).
- **ConditionVision** — Inspect fixed utilities and surfaces (pipes, HVAC, walls, roads) with live and server-side **corrosion/verdigris** segmentation, **Apache 2.0 RF-DETR pothole & road-crack detection**, severity grading, and neural depth-mapped surface reliefs.

All production ML models and datasets used by this repository are commercial-safe (**Apache 2.0 / MIT / CC BY 4.0**). See [ARCHITECTURE.md](ARCHITECTURE.md) for the full system design and [references/README.md](references/README.md) for Android XR & edge ML research notes.

---

## Screenshots & Capture Showcase

### Mobile Phone Scanner (One-Handed Thumb-Zone UI)

| Live Scan & Thumb Deck | Deterministic Barcode Lookup | Live-Segmented 3D Capture | Exploded 3D & Spatial Hand Grab |
| :---: | :---: | :---: | :---: |
| ![Mobile Scanner Home](docs/screenshots/01-scanner-mobile.png) | ![Deterministic Barcode Lookup](docs/screenshots/02-barcode-lookup.png) | ![Live-Segmented 3D Capture](docs/screenshots/03-live-segmentation-capture.png) | ![DualSense Exploded & Hand Grab](docs/screenshots/04-dualsense-hand-grab.png) |
| Centered `3D Capture` shutter, `Start Camera`, `Barcode`, and quick tool chips in the lower thumb arc | Hardware `BarcodeDetector` + deterministic `UPCitemdb` / `OpenLibrary` / `OpenFacts` lookup + OEM manual link | Direct glowing cyan contour hugging the target object (`MagicTouch` + live hand exclusion) with compact progress strip | 13-part exploded DualSense (`CFI-ZCT1W`) with pinch-to-hold part manipulation (`Holding: Front Faceplate`) |

### Multi-Angle 360° Reconstruction, Road Pothole Detection & 3D Gallery

**Closed 360° Watertight Mesh (`MIT TripoSR`, CPU async upgrade — Front · Side · Back):**

![360-Degree TripoSR Reconstruction — Front, Side, Back](docs/screenshots/07-360-capture-angles.png)

**Apache 2.0 `RF-DETR` Road Pothole Detection (`ConditionVision` — 8 potholes detected, `Severe`):**

![Apache 2.0 RF-DETR Road Pothole Detection Overlay](docs/screenshots/05-pothole-detection.jpg)

**Interactive 3D Model Gallery (`scanner-app/gallery.html`):**

![Interactive 3D Model Gallery](docs/screenshots/06-model-gallery.png)

---

## 4-Tier Capability Architecture

| Tier | Topology | Capabilities |
| :--- | :--- | :--- |
| **1** | **Phone Only (Offline)** | Live MediaPipe object detection, on-device `MobileNetV3` few-shot matching (`IndexedDB` cache), offline `BarcodeDetector` decoding, live-segmented capture + offline upload queue, DualSense exploded 3D + hand-grab manipulation |
| **2** | **Phone + Aura Glasses** | Hands-free HUD mirror, synced capture progress, optical see-through 3D overlays (currently simulated on laptop via `viewer.html`) |
| **3** | **Phone + Laptop Server** | `720p/1080p/4K` video upload, `12 fps` lucky-frame extraction, `u2netp` salient-object isolation + `selfie_multiclass` hand filtering, deterministic UPC/EAN/ISBN/QR lookup, `RF-DETR` road-defect detection, `Depth Anything V2 Small` previews, and async `TripoSR` 360° `.glb` reconstruction |
| **4** | **Phone + Aura Glasses + Server** | Full 3-node WebSocket loop (`/ws?role=scanner` ↔ FastAPI hub ↔ `/ws?role=viewer`) with live feed mirror, remote triggers, and hot-swapped HD 3D models |

---

## Prerequisites

- **Linux / macOS / WSL2** host (tested on Linux x86_64 CPU-only; no CUDA GPU required)
- **[`uv`](https://docs.astral.sh/uv/)** (manages PEP 723 dependencies automatically for `server/main.py`)
- **`ffmpeg`** on `PATH` (for video keyframe extraction)
- **Python 3.11+** (3.12 recommended)
- **Android Chrome** (recommended for phone camera, hardware `BarcodeDetector`, and `MediaRecorder`) or desktop Chromium

---

## Quick Start

### 1. Start the Laptop Sync & Processing Server

```bash
uv run server/main.py
```

The server binds to `http://0.0.0.0:8080`. Find your laptop's LAN IP:

```bash
hostname -I | awk '{print $1}'
```

### 2. Open the Apps

Replace `<LAN_IP>` with your laptop's IP (or `127.0.0.1` on the same machine):

| Surface | URL | Purpose |
| :--- | :--- | :--- |
| **Phone Scanner** | `http://<LAN_IP>:8080/scanner-app/` | Primary one-handed mobile scanner, barcode lookup, live-segmented 3D capture, and 3D hand-grab overlay |
| **Aura HUD Viewer** | `http://<LAN_IP>:8080/scanner-app/viewer.html` | Simulated Aura glasses HUD, live phone mirror, catalog drawer, severity overlays, and remote controls |
| **3D Model Gallery** | `http://<LAN_IP>:8080/scanner-app/gallery.html` | Filterable card gallery with interactive WebGL `<dialog>` inspector, `Upgrade HD`, and `.glb` download |
| **DualSense Preview** | `http://<LAN_IP>:8080/DecompositionVision/dualsense-preview/` | Standalone 13-part procedural PS5 DualSense exploded viewer with glass/see-through toggle and `.glb` export |

### 3. Enable Camera on Android Chrome over LAN HTTP

Modern browsers restrict `getUserMedia` to HTTPS or `localhost`. For LAN prototyping without a TLS certificate:

1. Open Chrome on your Android phone and go to `chrome://flags/#unsafely-treat-insecure-origin-as-secure`.
2. Set the flag to **Enabled**.
3. Enter `http://<LAN_IP>:8080` in the text box and tap **Relaunch**.
4. Open `http://<LAN_IP>:8080/scanner-app/` and grant camera permission.

*(For production or iOS Safari, terminate HTTPS in front of port `8080` using Caddy, mkcert, or Tailscale Serve.)*

---

## Optional ML Model Setup (Recommended)

The server runs out of the box with `u2netp` (auto-cached by `rembg` on first video upload) and photometric relief fallback. To enable **neural depth previews**, **hand-filtered masks**, **neural pothole/crack detection**, and **true 360° watertight `.glb` meshes**, download the commercial-safe weights below (all gitignored from the repo).

### 1. ONNX Models for `server/models/` (~260 MB total, Apache 2.0)

```bash
mkdir -p server/models

# Depth Anything V2 Small (quantized, ~26 MB, Apache 2.0) — neural 2.5D depth reliefs
curl -L -o server/models/depth_anything_v2_vits.onnx \
  https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model_quantized.onnx

# MediaPipe Selfie Multiclass ONNX (~16 MB, Apache 2.0) — hand/finger/sleeve subtraction
curl -L -o server/models/selfie_multiclass_256x256.onnx \
  https://huggingface.co/senty-au/selfie_multiclass_256x256-ONNX/resolve/main/onnx/model.onnx

# Pothole RF-DETR Nano (~103 MB, Apache 2.0) — wet/dry pothole detection
curl -L -o server/models/pothole_rfdetr_nano.onnx \
  https://huggingface.co/infra-intelligence/pothole-rfdetr-nano/resolve/main/pothole_rfdetr_nano_v4_r1.onnx
```

### 2. Optional: Full-360° Watertight 3D Meshes (`TripoSR`, MIT) & RDD2022 Crack ONNX

`TripoSR` runs inside an isolated CPU PyTorch environment (`server/.venv-ml`) spawned per async upgrade job so PyTorch RAM is released immediately when the `.glb` completes:

```bash
# Clone MIT-licensed TripoSR
mkdir -p server/vendor
git clone --depth 1 https://github.com/VAST-AI-Research/TripoSR.git server/vendor/TripoSR

# Create isolated CPU PyTorch ML environment
uv venv server/.venv-ml --python 3.12
uv pip install --python server/.venv-ml/bin/python \
  --index-url https://download.pytorch.org/whl/cpu \
  --extra-index-url https://pypi.org/simple \
  --index-strategy unsafe-best-match \
  torch torchvision omegaconf einops "transformers==4.46.3" \
  trimesh scikit-image scipy huggingface_hub onnx onnxscript rfdetr pillow numpy
```

**Two small CPU patches in `server/vendor/TripoSR/`:**
1. In `server/vendor/TripoSR/tsr/utils.py`, wrap `import rembg` in `try/except ImportError: rembg = None` (masks are already supplied by `server/video_pipeline.py`).
2. In `server/vendor/TripoSR/tsr/models/isosurface.py`, fall back to `skimage.measure.marching_cubes(vol, level=0.0)` with `faces[:, ::-1]` when `torchmcubes` is not installed.

**Optional RDD2022 road-crack ONNX export (`dronefreak/rdd2022-rfdetr-small`, Apache 2.0):**

```bash
server/.venv-ml/bin/python -c "
from huggingface_hub import hf_hub_download
import rfdetr
w = hf_hub_download('dronefreak/rdd2022-rfdetr-small', 'checkpoint_best_total.pth')
rfdetr.RFDETRSmall(pretrain_weights=w).export(output_dir='server/models')
" && mv server/models/rfdetr-small.onnx server/models/rdd2022_rfdetr_small.onnx
```

> **Note:** On the first `Upgrade HD` run for a `general` object, `TripoSR` automatically downloads its `1.6 GB` MIT checkpoint (`stabilityai/TripoSR`) to `~/.cache/huggingface/hub/`. Set `DISABLE_TRIPOSR=1` to force fast `Depth Anything V2` reliefs, or set `RECON_3D_CMD` to plug in a remote GPU pipeline.

---

## User Instructions (Mobile & Desktop)

The mobile scanner is built around a **one-handed bottom thumb deck** — all primary actions sit in the lower thumb arc, while the top bar stays passive (status, topology badge, **`?` Quick Guide**, and **`⚙` Settings**).

### 1. Live Object Scanning & Offline Recognition
1. Tap **Start Camera** (bottom-left).
2. Point at objects in your room:
   - **White box:** generic detector hit — tap it to **Register** or launch **Start 3D Capture**.
   - **Glowing cyan box:** registered object matched via on-device `MobileNetV3` embeddings (`IndexedDB`, 2-of-3 temporal confirmation) — tap it to open its **3D model** (or DualSense exploded view).
3. Tap **Demo** (tool chip above shutter) anytime to test the DualSense 3D overlay without pointing at hardware.
4. Tap **`⚙` Settings** (top-right) to choose **Record Resolution** (`720p`, `1080p`, `4K`) and **Detect Resolution** (`480px`, `640px`, `720px`, `1080px`), or check the offline upload queue.

### 2. Deterministic Barcode / QR Product Lookup
1. Tap **Barcode** (bottom-right) to enable live camera scanning (uses hardware `BarcodeDetector` on Android Chrome; auto-loads Apache 2.0 ZXing-C++ WASM fallback on desktop/Safari) — or type any UPC/EAN/ISBN/URL directly into the lookup box.
2. When a valid code is decoded (Mod-10 GTIN check digits are verified automatically):
   - Checks your **local catalog** first for an exact barcode match.
   - Queries **OpenLibrary** (`978`/`979` ISBNs), **UPCitemdb**, **Open Products Facts**, **Open Food Facts**, or **GS1 Digital Link / QR URLs** in parallel and caches results in `server/catalog/barcode_cache.json`.
3. From the verified product card, tap:
   - **Open 3D Model / Explode DualSense 3D** (when a matching 3D asset exists)
   - **Capture 3D as Product** (pre-fills the exact product name, brand, model, and barcode into 3D Capture)
   - **Find Manual ↗** (opens the OEM support page or deterministic PDF manual search)

### 3. Live-Segmented 3D Capture
1. Tap the center **`3D Capture`** shutter button.
2. Choose a capture mode at the bottom:
   - **Rotate Object (handheld):** Hold the item up, tap it to lock the glowing outline (hands and wrists are filtered out automatically on-device and on-server), and slowly turn it to show front, sides, and back.
   - **Orbit 360°:** Set the object on a table and walk slowly around it keeping it outlined.
   - **Surface:** Choose **General**, **Corrosion**, or **Road / Crack**, tap the surface (pipe, wall, road) to lock it, and pan slowly left ↔ right.
3. Watch the glowing outline on the object and the segmented progress bar at the top:
   - **Cyan outline:** actively scanning / tracking target.
   - **Amber outline:** motion blur detected — hold still for 1 second.
   - **Green flash / steady green:** new angle locked (`+` haptic tick) / capture ready (`≥ 85%`).
   - Tap anywhere on the object to re-aim the segmentation lock; tap **Center Lock** to reset.
4. Tap **Finish & Build** (enabled once ≥ 2 views are captured), name the object (if not pre-filled by barcode), and tap **Save to Registry**:
   - The server decodes at `12 fps` (lucky-frame sharpness selection), extracts up to `50` diverse keyframes (`56` hand-free tight+mid target-ID crops + `6` sharpest `vlmFrames`), runs surface inspection if applicable, and returns an instant `preview_relief.glb`.
   - Inside the preview 3D overlay, tap **Confirm ✓** to accept or **Upgrade HD** to build a closed 360° `TripoSR` `.glb` asynchronously (hot-swaps live over WebSocket when ready).

### 4. 3D Overlay & Spatial Hand Grab
- **Touch controls:** Drag to orbit, pinch to zoom, tap any DualSense part or label to inspect specs & open the official manual, drag the **Explode** slider, or tap **Reset Pose** / **Close 3D** at the bottom.
- **Spatial hand controls:** Tap **Hands: Off → Hands: On** (in scanning chips or inside the bottom 3D overlay bar):

| Hand Pose | Action in 3D Overlay |
| :--- | :--- |
| **Open hand hover** | Moves spatial cursor ring; highlights grabbable DualSense parts in amber |
| **Pinch (Thumb + Index) on a part** | Grabs and holds that individual DualSense part — move X/Y and push/pull depth (Z) via hand distance |
| **Pinch on a scanned `.glb` (or open space)** | Moves the entire 3D model in X/Y/Z overlay space |
| **Closed Fist + drag** | Rotates the whole 3D model in place (`yaw` / `pitch`) |
| **Two-Hand Pinch** | Spread/pinch both hands to scale (`0.35×`–`2.8×`), tilt to roll, drag midpoint to move |
| **✋ Open Palm** | Explode DualSense assembly |
| **✌️ Victory** | Reset 3D pose & camera |
| **👎 Thumb Down** | Close 3D overlay |

---

## API & WebSocket Reference

Defined in [server/main.py](server/main.py):

| Method & Endpoint | Description |
| :--- | :--- |
| `WS /ws?role=scanner\|viewer` | 3-node state relay (`frame`, `capture_state`, `overlay_state`, `capture_saved`, `capture_updated`, `model_status`, remote `command`) |
| `GET /api/catalog` | Lists all catalog entries with enriched `frameUrls`, `cropUrls`, `overlayUrl`, `previewGlbUrl`, `modelGlbUrl`, `model3dStatus`, `analysis`, and `barcode` metadata |
| `GET /api/barcode/lookup?code=...&format=...` | Deterministic GTIN/ISBN/QR lookup (`catalogMatch`, `source`, `title`, `brand`, `model`, `manualUrl`, `gtinValid`) |
| `POST /api/captures` | JSON multi-frame fallback upload (offline queue flush / photo-only capture) |
| `POST /api/captures/video` | Multipart video upload (`video`, `name`, `captureMode`, `inspectionProfile`, optional `mask`, `barcode`, `barcodeFormat`, `productInfo`, `lat`, `lng`) |
| `POST /api/captures/{id}/confirm` | Marks a capture confirmed and broadcasts `capture_updated` |
| `POST /api/captures/{id}/build-3d` | Triggers async HD 3D build (`TripoSR` 360° `.glb` for `general`, `Depth Anything V2` HD relief for surfaces, or custom `RECON_3D_CMD`) and broadcasts `model_status` |

### Custom External 3D Reconstruction Hook (`RECON_3D_CMD`)

Override the async `Upgrade HD` worker with any local GPU or cloud 3D command:

```bash
RECON_3D_CMD="python my_recon.py --input {image} --dir {capture_dir} --out {out_glb}" uv run server/main.py
```

Placeholders: `{image}` (path to `sharpestFrame`), `{capture_dir}` (directory containing all `frame_*.jpg` and `roi_mask.png`), `{out_glb}` (target path for `model_3d.glb`).

---

## Benchmarking with `test-media/`

Four openly licensed 5-second test clips are included in [test-media/](test-media/README.md):

```bash
# Test road pothole detection + Depth Anything V2 relief
curl -F "video=@test-media/pothole_road.mp4" \
     -F "name=Road Test" \
     -F "captureMode=surface" \
     -F "inspectionProfile=road_damage" \
     http://127.0.0.1:8080/api/captures/video

# Test corrosion analysis
curl -F "video=@test-media/corrosion_surface.mp4" \
     -F "name=Rust Test" \
     -F "captureMode=surface" \
     -F "inspectionProfile=corrosion" \
     http://127.0.0.1:8080/api/captures/video

# Test 360° turntable object isolation + TripoSR upgrade
curl -F "video=@test-media/turntable.mp4" \
     -F "name=Fruit Bowl Test" \
     -F "captureMode=rotate" \
     -F "inspectionProfile=general" \
     http://127.0.0.1:8080/api/captures/video
```

*(Note: If running behind an HTTP proxy that intercepts `127.0.0.1`, add `--noproxy 127.0.0.1` to `curl`.)*

---

## Repository Structure

```text
androidXR/
├── ARCHITECTURE.md                       # 4-tier architecture, capture modes & API spec
├── README.md                             # Setup, user guide & reference (this file)
├── scanner-app/
│   ├── index.html                        # Phone scanner UI (thumb-zone deck + Quick Guide)
│   ├── styles.css                        # Mobile-first glass HUD, segmentation & hand cursor styles
│   ├── app.js                            # MediaPipe detection/embeddings/hands/seg, BarcodeDetector, Three.js
│   ├── viewer.html                       # Simulated XREAL Aura HUD viewer + Catalog drawer
│   └── gallery.html                      # Interactive 3D model gallery + WebGL <dialog> inspector
├── server/
│   ├── main.py                           # FastAPI + WebSocket 3-node hub (PEP 723 uv script)
│   ├── video_pipeline.py                 # 12 fps lucky-frame decode, u2netp + hand filter, corrosion & RF-DETR road analysis
│   ├── relief_builder.py                 # glTF 2.0 .glb builder (Depth Anything V2 ONNX + TripoSR/RECON_3D_CMD dispatch)
│   ├── triposr_worker.py                 # Isolated MIT TripoSR CPU worker for closed 360° .glb meshes
│   └── barcode_lookup.py                 # Deterministic GTIN checksum, UPCitemdb, OpenLibrary, OpenFacts & QR resolver
├── DecompositionVision/
│   └── dualsense-preview/                # Procedural 13-part PS5 DualSense CFI-ZCT1W exploded Three.js model
├── references/                           # Android XR SDK, gestures, face mesh & Apache-2.0 edge ML guides
└── test-media/                           # 4 openly licensed benchmark clips (turntable, 360 orbit, corrosion, pothole)
```

---

## Commercial Licensing Summary

| Component | License |
| :--- | :--- |
| MediaPipe Tasks (`ObjectDetector`, `ImageEmbedder`, `GestureRecognizer`, `InteractiveSegmenter`, `selfie_multiclass_256x256`) | Apache 2.0 |
| `u2netp` (`rembg` salient segmentation) | Apache 2.0 |
| `Depth Anything V2 Small` (`onnx-community/depth-anything-v2-small`) | Apache 2.0 |
| `RF-DETR` (`pothole_rfdetr_nano`, `rdd2022_rfdetr_small`) | Apache 2.0 |
| `TripoSR` (`stabilityai/TripoSR`) | MIT |
| `Three.js` / `barcode-detector` (ZXing-C++ WASM ponyfill) | MIT / Apache 2.0 |

*(Ultralytics AGPL-3.0 models and CC-BY-NC Depth Anything V2 Base/Large/Giant weights are intentionally excluded.)*

---

## Troubleshooting

- **"Camera denied" on Android Chrome over LAN:** Plain HTTP blocks `getUserMedia`. Enable `chrome://flags/#unsafely-treat-insecure-origin-as-secure` with `http://<LAN_IP>:8080` and relaunch Chrome.
- **Phone can't reach `http://<LAN_IP>:8080`:** Confirm both devices are on the same Wi-Fi/LAN and port `8080/tcp` is allowed through your host firewall (`ufw allow 8080/tcp` or equivalent).
- **Old visual matches keep appearing after re-capturing an item:** Reload `/scanner-app/` — the phone automatically syncs the newest capture per object name into `IndexedDB` (`xr_scanner_embed_db` v4) and supersedes older duplicates.
- **Async 3D upgrade takes ~40–140 s:** Expected on CPU-only laptops for `TripoSR` (`mc_resolution=192`); the instant `preview_relief.glb` appears immediately so you can confirm the scan while HD builds in the background.
