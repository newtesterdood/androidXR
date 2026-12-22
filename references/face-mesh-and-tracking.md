# Face Mesh & Face Tracking on Android XR

## Critical Architectural Distinction

**Android XR does NOT expose a native 3D vertex face mesh for the headset wearer.**

| Use Case | Available API on Android XR | Output Format |
| :--- | :--- | :--- |
| **Wearer's facial expressions (avatars, telepresence, social XR)** | Native `androidx.xr.arcore.Face` / OpenXR `XR_ANDROID_face_tracking` | **68 normalized blendshape weights** (`[0.0, 1.0]`) + **3 regional confidence scores** — drives morph targets on a *developer-supplied* rigged 3D face mesh |
| **Mobile 468-point canonical face mesh (selfie AR filters)** | Legacy mobile ARCore Augmented Faces (`com.google.ar.core.AugmentedFace`) | **Mobile front-camera only** (Google Play Services for AR); not backed by Android XR headset inward face sensors |
| **3D face mesh of *another person* in AR (world-facing camera)** | `Camera2` / `CameraX` + **MediaPipe `FaceLandmarker`** | **478 3D face landmarks** (468 canonical face mesh + 10 iris points) + **52 ARKit blendshapes** + **4x4 head transformation matrix** |

> **Why no raw wearer face mesh or video?** Headset inward-facing sensors carry sensitive biometric data. Android XR protects privacy by returning only expression weights (`android.permission.FACE_TRACKING`) — and when an app requests a user-facing camera feed, the system supplies a generated avatar stream rather than raw face imagery.

---

## 1. Native Wearer Face Tracking (ARCore for Jetpack XR)

### Permissions
Declare in `AndroidManifest.xml` and request at runtime:
```xml
<uses-permission android:name="android.permission.FACE_TRACKING" />
<!-- Optional, depending on gaze or audio-assisted lip-sync data sources -->
<uses-permission android:name="android.permission.EYE_TRACKING_COARSE" />
<uses-permission android:name="android.permission.RECORD_AUDIO" />
```

### Session Configuration & Data Collection (`androidx.xr.arcore`)
Face tracking is disabled by default. Configure `FaceTrackingMode` on the session, then collect `Face.getUserFace(session).state` (non-nullable in `1.1.0-alpha03`):

```kotlin
import androidx.xr.arcore.Face
import androidx.xr.arcore.FaceBlendShapeType
import androidx.xr.arcore.FaceConfidenceRegion
import androidx.xr.runtime.Config
import androidx.xr.runtime.FaceTrackingMode
import androidx.xr.runtime.SessionConfigureSuccess
import androidx.xr.runtime.TrackingState

val config = Config.Builder(session.config)
    .setFaceTracking(FaceTrackingMode.BLEND_SHAPES)
    .build()

if (session.configure(config) is SessionConfigureSuccess) {
    val userFace = Face.getUserFace(session)
    userFace.state.collect { state ->
        if (state.trackingState != TrackingState.TRACKING) return@collect

        val lowerConfidence = state.getConfidence(FaceConfidenceRegion.LOWER)
        if (lowerConfidence > 0.5f) {
            val lipsToward = state.blendShapes[FaceBlendShapeType.LIPS_TOWARD] ?: 0f
            // Apply weight to rigged avatar morph target
        }
    }
}
```

> **API Migration Note:** Earlier Jetpack XR docs/alphas used `FaceTrackingMode.USER`, while current `Config.Builder` APIs use `FaceTrackingMode.BLEND_SHAPES` (with `FaceTrackingMode.DISABLED` to turn off). Verify exact enum constants against your pinned `androidx.xr.runtime` version.

### Output Structure
- **68 Blendshapes (`FaceBlendShapeType`):**
  - Range `[0.0, 1.0]` representing facial muscle deformations (FACS-style / ARKit-aligned superset).
  - Split into **upper face** (brows, eyes, cheeks, upper nose — e.g., `BROW_LOWERER_L`) and **lower face** (jaw, lips, mouth, chin — e.g., `LIPS_TOWARD`), plus **5 tongue parameters** (indices 63–67: tongue out, left, right, up, down).
- **3 Confidence Regions (`FaceConfidenceRegion`):**
  - Upper left, upper right, and `LOWER` face regions, each scored `[0.0, 1.0]`.
  - Gate or damp blendshape updates per region when confidence drops (e.g., hand occluding mouth, headset fit shifting, or audio-only fallback).

---

## 2. OpenXR & Cross-Engine Face Tracking

### OpenXR Vendor Extensions
| Extension | Spec Details |
| :--- | :--- |
| **`XR_ANDROID_face_tracking`** | Core face tracker (`XrFaceTrackerANDROID`, `xrGetFaceStateANDROID`). Defines `XR_FACE_PARAMETER_COUNT_ANDROID = 68` and `XrFaceParameterIndicesANDROID` (0–62 facial/eye/mouth expressions, 63–67 tongue). |
| **`XR_ANDROID_face_tracking_data_source`** (Ext #707) | Enumerates and queries active data sources (`xrEnumerateFaceTrackingDataSourcesANDROID`, `XrFaceTrackingDataSourceStateANDROID` chained to `xrGetFaceStateANDROID`) — e.g., vision-based inward sensors vs. audio-driven lip sync when sensors are unavailable. |
| **`XR_ANDROID_eye_tracking`** | Companion extension for precise eye position, orientation, and tracking state (pair with face blendshapes for realistic avatar eye darts and vergence). |

### Driving a Rigged 3D Face Mesh / Avatar
Because Android XR provides weights rather than mesh geometry, your rendering pipeline supplies the face mesh:
1. **Asset authoring:** Export a rigged head/face mesh (`.glb` / `.gltf` with morph targets, or FBX in Unity/Unreal) containing morph targets named/mapped to the 68 `FaceBlendShapeType` / `XrFaceParameterIndicesANDROID` channels (or map the standard 52 ARKit morph targets + optional tongue targets).
2. **Jetpack SceneCore / Filament:** Load the `.glb` via `GltfModelEntity` (or Filament `RenderableManager.setMorphWeights`) and push the 68 weights per frame, weighted by `FaceConfidenceRegion` confidence and lightly smoothed (exponential moving average) to eliminate micro-jitter.
3. **Unity:** Use **Android XR Extensions for Unity** + **AR Foundation** (`ARFace` update event -> `TryGetBlendShapes` mapped to `AndroidXRBlendShapeLocation`) -> drive `SkinnedMeshRenderer.SetBlendShapeWeight(...)`. Supports live streaming via Android XR Engine Hub Direct Preview.
4. **Unreal Engine / Godot:** Native Android XR OpenXR plugins consume `XR_ANDROID_face_tracking` directly into LiveLink / animation morph curves.

---

## 3. Outward-Facing 3D Face Mesh (Tracking Other People in AR)

If your XR headset or AI glasses app needs an actual **3D face mesh of another person** viewed through the world-facing camera (AR masks, medical/ergonomic overlay, social expression analysis):

### Pipeline: `Camera2`/`CameraX` + MediaPipe `FaceLandmarker`
1. **Acquire outward camera frames** via `Camera2` / `CameraX` (`android.permission.CAMERA`; use `createProjectedDeviceContext` on AI glasses).
2. **Run MediaPipe `FaceLandmarker`** (`com.google.mediapipe:tasks-vision:latest.release`, `face_landmarker.task`, `RunningMode.LIVE_STREAM`):
   - **478 3D normalized landmarks** (`468` canonical face mesh vertices matching the canonical MediaPipe/ARCore face mesh UV topology + `10` iris landmarks).
   - **52 ARKit-compatible blendshapes** (`outputFaceBlendshapes = true`).
   - **4x4 facial transformation matrix** (`outputFacialTransformationMatrixes = true`) mapping canonical face mesh coordinates into camera space.
3. **Place mesh in 3D XR world space:**
   - Synchronize camera frame timestamp with HMD pose (`ArDevice`).
   - Resolve metric depth of the face using ARCore `Depth` / `hitTest` at the nose-bridge landmark (monocular MediaPipe `z` is relative, not metric scale) + camera intrinsics.
   - Render the canonical 468-vertex mesh topology deformed by the 478 landmarks in SceneCore / Filament / OpenXR.

```kotlin
val options = FaceLandmarker.FaceLandmarkerOptions.builder()
    .setBaseOptions(BaseOptions.builder().setModelAssetPath("face_landmarker.task").build())
    .setRunningMode(RunningMode.LIVE_STREAM)
    .setNumFaces(1)
    .setOutputFaceBlendshapes(true)
    .setOutputFacialTransformationMatrixes(true)
    .setResultListener { result, _ ->
        val landmarks478 = result.faceLandmarks().firstOrNull() // 478 (x, y, z) points
        val blendshapes52 = result.faceBlendshapes().orElse(null)?.firstOrNull()
        val transform4x4 = result.facialTransformationMatrixes().orElse(null)?.firstOrNull()
        // Unproject & update 3D face mesh vertex buffer off-main-thread
    }
    .build()

val landmarker = FaceLandmarker.createFromOptions(context, options)
```

### Performance Guardrails
- Keep face mesh inference off the render thread to stay under the **< 20 ms motion-to-photon** XR budget.
- Use GPU delegate + `HardwareBuffer` where available; throttle inference to 30 Hz and interpolate/reproject via head pose at display refresh rate (72–90 Hz).

---

## References
- Android XR Face Tracking Guide (OpenXR): https://developer.android.com/develop/xr/openxr/face-tracking
- `FaceBlendShapeType` API Reference: https://developer.android.com/reference/androidx/xr/arcore/FaceBlendShapeType
- `FaceConfidenceRegion` API Reference: https://developer.android.com/reference/androidx/xr/arcore/FaceConfidenceRegion
- MediaPipe Face Landmarker (Android): https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker/android
