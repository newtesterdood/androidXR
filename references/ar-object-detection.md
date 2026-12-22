# AR Object Detection & Spatial Tracking on Android XR

Object detection in Android XR splits into **four complementary mechanisms**, depending on whether you need built-in semantic workspace objects, known markers/images, 2D-to-3D tracked bounding quads, or open-vocabulary custom ML detectors.

---

## 1. Native Predefined Object Tracking (`AugmentedObject`)

Android XR provides built-in 3D object tracking with pose and 3D bounding box extents without requiring a developer-supplied ML model or reference scan.

### Capabilities & Limits
- **Output per object (`AugmentedObject.State`):**
  - `centerPose: androidx.xr.runtime.math.Pose` — 3D center position & orientation in session space
  - `extents: androidx.xr.runtime.math.Vector3` — width, height, depth bounding box dimensions
  - `category: AugmentedObjectCategory` — semantic class
  - `trackingState: TrackingState` — `TRACKING`, `PAUSED`, `STOPPED`
- **Known `AugmentedObjectCategory` / `XrObjectLabelANDROID` values:**
  - `UNKNOWN` (`XR_OBJECT_LABEL_UNKNOWN_ANDROID = 0`)
  - `KEYBOARD` (`XR_OBJECT_LABEL_KEYBOARD_ANDROID = 1`)
  - `MOUSE` (`XR_OBJECT_LABEL_MOUSE_ANDROID = 2`)
  - `LAPTOP` (`XR_OBJECT_LABEL_LAPTOP_ANDROID = 3`)
- **Hard limitation:** Only recognizes predefined categories supported by the device runtime. It is **not** a general-purpose object detector (e.g., COCO 80-class or custom 3D CAD scans).
- **Required permission:** `android.permission.SCENE_UNDERSTANDING_COARSE` (dangerous runtime permission).

### Jetpack XR Configuration (`androidx.xr.arcore` + `androidx.xr.runtime`)

Configure the desired `Set<AugmentedObjectCategory>` on `Session` via `Config`:

```kotlin
import androidx.xr.runtime.AugmentedObjectCategory
import androidx.xr.runtime.Config
import androidx.xr.runtime.Session
import androidx.xr.runtime.SessionConfigureSuccess
import androidx.xr.arcore.AugmentedObject

val config = Config.Builder(session.config)
    .setAugmentedObjectCategories(
        setOf(
            AugmentedObjectCategory.KEYBOARD,
            AugmentedObjectCategory.MOUSE,
            AugmentedObjectCategory.LAPTOP,
        )
    )
    .build()

when (session.configure(config)) {
    is SessionConfigureSuccess -> {
        // Subscribe to detected AugmentedObjects and collect each object's state
        // (centerPose, extents, category, trackingState)
    }
    else -> { /* Handle unsupported or denied permission */ }
}
```

### OpenXR Extensions (Native C/C++, Unity, Unreal, Godot)
- **`XR_ANDROID_trackables_object`** (paired with `XR_ANDROID_trackables`): Exposes physical objects via `XrTrackableObjectConfigurationANDROID` and `XrObjectLabelANDROID`. Integrated into Unity (`XRObjectTrackingFeature` in Android XR Extensions for Unity), Unreal Engine, and Godot.
- **`XR_ANDROID_spatial_object_tracking`**: Newer `XR_EXT_spatial_entity`-based instance extension exposing capability `XR_SPATIAL_CAPABILITY_OBJECT_TRACKING_ANDROID` (reports object poses and bounding box extents in the unified spatial entity model).

---

## 2. Arbitrary 2D-to-3D Object Tracking (`SpatialAnnotation`)

Introduced in **`androidx.xr.arcore:1.1.0-alpha03`** (Dec 2026) and backed by OpenXR **`XR_ANDROID_spatial_annotation_tracking`** (Extension #795, non-ratified proposal building on `XR_EXT_spatial_entity` + `XR_EXT_spatial_image_tracking`).

### Why It Matters for AR Object Detection
`SpatialAnnotation` bridges **custom 2D detectors** (MediaPipe, ML Kit, YOLO, Gemini Vision) with **native 3D spatial tracking**:
1. Run any 2D detector on a camera frame to obtain a 2D convex quadrilateral (`Quad`, 4 vertices — generalized bounding box).
2. Pass the camera image buffer, dimensions, format, stride, timestamp, alignment (`SpatialAnnotationQuadAlignment.SURFACE` for planar objects or `SCREEN`), and target `Quad` map into `SpatialAnnotationTrackingOptions.Builder`.
3. Hand off tracking to ARCore for Jetpack XR and observe `SpatialAnnotation.State` to anchor 3D overlays onto the tracked physical object without re-running heavy 2D detection every frame.

### Key Jetpack XR Types (`androidx.xr.arcore`)
- `SpatialAnnotation` / `SpatialAnnotation.State`
- `SpatialAnnotationTrackingOptions` / `SpatialAnnotationTrackingOptions.Builder` (in `1.1.0-alpha03`, `SpatialAnnotationQuadAlignment` is a required constructor argument)
- `SpatialAnnotationQuadAlignment` (`SURFACE`, `SCREEN`)
- `SpatialAnnotationTrackingMode`
- `SpatialAnnotationId`, `SpatialAnnotationImageFormat`, `TestSpatialAnnotation`

### OpenXR Workflow (`XR_ANDROID_spatial_annotation_tracking`)
1. Initialize `XrSpatialReferenceCacheANDROID` to record runtime references.
2. Capture an `XrSpatialReferenceImageEXT` reference and define the quad annotation (`XR_SPATIAL_COMPONENT_TYPE_ANNOTATION_QUAD_ANDROID`).
3. Create an `XrSpatialContextEXT` via `XrSpatialCapabilityConfigurationAnnotationTrackingANDROID`.
4. Destroy the reference cache to release memory and listen for `XR_TYPE_EVENT_DATA_SPATIAL_ANNOTATION_TRACKING_ANDROID`.

---

## 3. Related Environmental & Fiducial Trackables

When object detection can be framed as surface, room geometry, known image, or tag detection, prefer native runtime extensions over custom CV:

| Target | OpenXR Extension | Jetpack XR / Notes |
| :--- | :--- | :--- |
| **Planes (wall, floor, ceiling, table)** | `XR_ANDROID_trackables` | `androidx.xr.arcore.Plane` with semantic labels |
| **3D Room / Scene Mesh** | `XR_ANDROID_scene_meshing` | Built on `XR_EXT_spatial_entity`; triangle mesh of physical space for occlusion & physics |
| **Environment Depth & Hit-Testing** | `XR_ANDROID_depth_texture`, `XR_ANDROID_raycast` | `Depth.left` / `Depth.right` / `Depth.mono`, `hitTest`, `DepthPoint` (`1.1.0-alpha03`) |
| **2D Reference Images** | `XR_ANDROID_trackables_image` / `XR_EXT_spatial_image_tracking` | Planar image tracking against a reference image set |
| **QR Codes** | `XR_ANDROID_trackables_qr_code` | Pose + decoded QR payload |
| **Fiducial Markers** | `XR_ANDROID_trackables_marker` | Physical marker pose tracking |
| **Persistent / Shared Anchors** | `XR_ANDROID_device_anchor_persistence`, `XR_ANDROID_anchor_sharing_export`, `XR_ANDROID_geospatial` | Local persistence, cross-app sharing, and Google VPS earth anchors |

---

## 4. Custom ML / Computer Vision Object Detection Pipeline

For open-vocabulary or domain-specific object detection (e.g., industrial parts, retail products, COCO classes), combine **world-facing camera frames** + **on-device ML** + **ARCore 3D unprojection**.

### Camera Access by Form Factor

#### A. XR Headsets (`Camera2` / `CameraX`)
- Declare and request `android.permission.CAMERA` at runtime.
- Unlike some locked-down headsets, Android XR permits third-party native apps to open world-facing cameras via standard `Camera2` / `CameraX` camera IDs (subject to OEM camera configuration and user consent).
- Query passthrough camera availability via `XR_ANDROID_passthrough_camera_state` (OpenXR).
- **Privacy guardrails:**
  - Protected passthrough composition layers return black frames if screen-recorded (check `Session.isRecordingSupported`).
  - Inward-facing camera requests return a privacy-preserving avatar video feed, not raw video of the wearer's face.

#### B. AI Glasses (`androidx.xr.projected` + `CameraX`)
On tethered AI glasses, bind `CameraX` to the **projected device context** rather than the host phone's context:

```kotlin
@OptIn(ExperimentalCameraProviderConfiguration::class)
@RequiresApi(Build.VERSION_CODES.BAKLAVA)
fun setUpGlassesCamera(activity: ComponentActivity) {
    // Request CAMERA via ProjectedActivityCompat.requestPermissions() (from glasses)
    // or Activity.requestPermissions(permissions, reqCode, projectedDeviceId) (from phone)
    monitorProjectedDeviceConnectivity(activity) { projectedContext ->
        val cameraConfig = CameraXConfig.Builder
            .fromConfig(Camera2Config.defaultConfig())
            .setRepeatingStreamForced(false)
            .build()

        val cameraProvider = LifecycleCameraProvider.createInstance(projectedContext, cameraConfig)
        // Bind ImageAnalysis targeting modest resolution (e.g., 1024x768)
        // Avoid SENSOR_INFO_ACTIVE_ARRAY_SIZE due to wireless bandwidth/thermal/battery limits
    }
}
```

### On-Device Inference Options
1. **MediaPipe Tasks Vision (`ObjectDetector`)** — `com.google.mediapipe:tasks-vision:latest.release`, `RunningMode.LIVE_STREAM` with EfficientDet-Lite / SSD-MobileNet `.task` bundles.
2. **ML Kit Object Detection & Tracking** — coarse category + tracking IDs or custom TFLite classifier.
3. **LiteRT (TFLite) / ONNX Runtime (NNAPI / GPU / NPU delegate)** — custom YOLOv8/YOLO11/RT-DETR models.
4. **Cloud / Multimodal VLM (Gemini Live / Gemini Vision)** — low-frequency semantic labeling (e.g., 0.5–1 Hz) paired with local `SpatialAnnotation` or `Anchor` tracking at display framerate.

### Lifting 2D Detections into 3D Space
1. Capture camera frame timestamp `t` and sync with HMD pose (`ArDevice` / head pose at `t`) and camera intrinsics.
2. Run ML detector off the main/render thread to obtain 2D bounding box / center `(u, v)`.
3. Convert to 3D via either:
   - **`SpatialAnnotation`** (`1.1.0-alpha03`): feed the frame + 2D quad directly into ARCore's tracker, or
   - **Ray + Depth / Hit-Test**: unproject `(u, v)` through camera intrinsics into a 3D ray in world space -> call ARCore `hitTest` (uses `Plane` and `DepthPoint`) -> create an `Anchor` at the intersection pose.

### Hard XR Performance Rules
- **< 20 ms motion-to-photon latency:** Never block the render or UI thread with ML inference; decouple CV inference onto a background executor (e.g., 5–15 Hz detection feeding 60–90 Hz tracked anchors).
- **Zero-copy frames:** Use `HardwareBuffer` to pass camera images directly to GPU/ML delegates without CPU readback copies.
- **Resolution discipline:** Downscale analyzer streams (e.g., `640x480` or `1024x768` max on glasses) to avoid thermal throttling.

---

## References
- ARCore for Jetpack XR (`AugmentedObject`): https://developer.android.com/reference/androidx/xr/arcore/AugmentedObject
- ARCore for Jetpack XR Overview: https://developer.android.com/develop/xr/jetpack-xr-sdk/arcore
- OpenXR Extensions on Android XR: https://developer.android.com/develop/xr/openxr
- MediaPipe Object Detector (Android): https://ai.google.dev/edge/mediapipe/solutions/vision/object_detector/android
