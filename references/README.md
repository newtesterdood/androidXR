# Android XR Technical References

Research snapshot: **December 2026** (Jetpack XR `1.0.0` / `1.1.0-alpha03`, OpenXR 1.1 + `XR_ANDROID_*` extensions).

## Contents

| Document | Scope |
| :--- | :--- |
| [ar-object-detection.md](./ar-object-detection.md) | Native `AugmentedObject`, `SpatialAnnotation` (2D-quad-to-3D tracking), OpenXR object/marker/QR/image/mesh extensions, and custom Camera2/CameraX + MediaPipe/ML Kit object detection pipelines |
| [gestures-and-hand-tracking.md](./gestures-and-hand-tracking.md) | System gestures, SceneCore & Compose XR interaction components, AI glasses touchpad gestures (`Glimmer`), ARCore 26-joint skeletal hand tracking, custom gesture heuristics, and OpenXR hand tracking/mesh |
| [face-mesh-and-tracking.md](./face-mesh-and-tracking.md) | Native wearer face tracking (68 blendshapes + 3 confidence regions, **no native 3D face mesh**), avatar morph-target rigging, mobile ARCore Augmented Faces vs Android XR, and outward-facing 478-landmark face mesh via MediaPipe |
| [edge-detection-models.md](./edge-detection-models.md) | Commercial-safe (Apache 2.0) edge detection & segmentation models (`RF-DETR`, `D-FINE`, `RT-DETRv2`, `YOLOX`, `MediaPipe`), AGPL-3.0 watch-outs, two-tier phone/laptop architecture, and industrial/road datasets |
| [dust-9b-3d-as-code.md](./dust-9b-3d-as-code.md) | Sandflow **Dust 9B** (`Sandflow/dust-research-v1-9b`, CC BY-NC 4.0) & **Sand3D** (Apache 2.0) — 1–4 photo to editable multi-part Python/Blender `.glb` pipeline for `DecompositionVision` |

---

## Android XR Stack & Form Factors

Android XR spans two distinct hardware classes with different perception and camera constraints:

| Form Factor | Primary SDK / Runtime | Perception & Input Profile |
| :--- | :--- | :--- |
| **XR Headsets & Wired XR Glasses** | Jetpack XR SDK (`androidx.xr.*`), OpenXR 1.1 + `XR_ANDROID_*`, Unity / Unreal / Godot | Full 6DoF spatial tracking, passthrough, depth, scene meshing, `AugmentedObject`, 26-joint `Hand` + `XR_ANDROID_hand_mesh`, 68-blendshape `Face`, eye tracking, gaze+pinch, controllers |
| **AI Glasses (Projected XR)** | `androidx.xr.projected`, `androidx.xr.glimmer`, CameraX/Camera2 via projected device context | Tethered to host phone; world-facing camera stream over projected context (bandwidth/thermal constrained), temple touchpad gestures (`onIndirectPointerGesture`), voice/Gemini Live, on-device CV via MediaPipe / ML Kit |

---

## Current Jetpack XR Dependencies (Dec 2026)

```kotlin
dependencies {
    // Perception: planes, depth, anchors, hands, face, AugmentedObject, SpatialAnnotation
    implementation("androidx.xr.arcore:arcore:1.1.0-alpha03") // 1.0.0 stable also available

    // Core session lifecycle, Config, XrDevice capability queries, shared math/enums
    implementation("androidx.xr.runtime:runtime:<matching-version>")

    // 3D entities, glTF rendering, InteractableComponent, MovableComponent, spatial pointers
    implementation("androidx.xr.scenecore:scenecore:<matching-version>")

    // Declarative spatial UI (Subspace, SpatialPanel, SubspaceModifier)
    implementation("androidx.xr.compose:compose:1.1.0-alpha01")

    // Optional: AI glasses UI & touchpad gesture modifiers
    implementation("androidx.xr.glimmer:glimmer:<matching-version>")

    // Optional: custom on-device ML (object detection, 478-point face mesh, gesture classifier)
    implementation("com.google.mediapipe:tasks-vision:latest.release")
}
```

**Baseline build requirements:**
- Kotlin 2.0 / Kotlin Gradle Plugin 2.0.0+
- `minSdk` can be as low as 24 for `scenecore`/`compose` (check runtime availability via `XrDevice` / API 34+ for XR perception features)
- Android Emulator `35.6.7+` for Android XR system images

---

## Capability & Permission Matrix

| Capability | Jetpack XR API | OpenXR Extension(s) | Runtime Permission |
| :--- | :--- | :--- | :--- |
| Predefined 3D Object Tracking | `AugmentedObject` (`androidx.xr.arcore`) | `XR_ANDROID_trackables_object`, `XR_ANDROID_spatial_object_tracking` | `android.permission.SCENE_UNDERSTANDING_COARSE` |
| Arbitrary 2D-Quad-to-3D Tracking | `SpatialAnnotation` (`1.1.0-alpha03`) | `XR_ANDROID_spatial_annotation_tracking` (#795) | `android.permission.SCENE_UNDERSTANDING_COARSE` |
| Planes / Scene Mesh / Depth / HitTest | `Plane`, `Depth`, `hitTest`, `DepthPoint` | `XR_ANDROID_trackables`, `XR_ANDROID_scene_meshing`, `XR_ANDROID_depth_texture`, `XR_ANDROID_raycast` | `android.permission.SCENE_UNDERSTANDING_COARSE` / `SCENE_UNDERSTANDING_FINE` |
| Images / Markers / QR Codes | ARCore / OpenXR trackables | `XR_ANDROID_trackables_image` / `XR_EXT_spatial_image_tracking`, `XR_ANDROID_trackables_marker`, `XR_ANDROID_trackables_qr_code` | `android.permission.SCENE_UNDERSTANDING_COARSE` |
| System Gaze+Pinch / Ray / Panel Input | `InteractableComponent`, `MovableComponent`, `SpatialPanel` | Core OpenXR / `XR_EXT_hand_interaction` | None (system-mediated) |
| Skeletal Hand Tracking (26 joints) | `Hand`, `HandJointType` | `XR_EXT_hand_tracking`, `XR_FB_hand_tracking_aim` | `android.permission.HAND_TRACKING` |
| Dynamic Hand Mesh | OpenXR / Unity Android XR Extensions | `XR_ANDROID_hand_mesh` | `android.permission.HAND_TRACKING` |
| Wearer Face Expression (68 blendshapes) | `Face.getUserFace`, `FaceBlendShapeType` | `XR_ANDROID_face_tracking`, `XR_ANDROID_face_tracking_data_source` (#707) | `android.permission.FACE_TRACKING` (+ optional `RECORD_AUDIO`) |
| Eye Tracking | `XrDevice` / Eye APIs | `XR_ANDROID_eye_tracking`, `XR_EXT_eye_gaze_interaction` | `android.permission.EYE_TRACKING_COARSE` (or fine) |
| Raw World-Facing Camera Frames (Custom ML) | `Camera2` / `CameraX` (+ projected context on glasses) | `XR_ANDROID_passthrough_camera_state` (state query) | `android.permission.CAMERA` |

---

## Decision Guide: Native XR API vs. Custom ML Pipeline

| Requirement | Recommended Path | Why |
| :--- | :--- | :--- |
| Detect keyboards, mice, laptops in 3D | Native `AugmentedObject` / `XR_ANDROID_spatial_object_tracking` | Zero model overhead; 3D `centerPose` + `extents` out of the box |
| Detect arbitrary objects (cups, tools, products) in 3D | Camera2/CameraX + MediaPipe/YOLO/ML Kit -> lift to 3D via `SpatialAnnotation` or `Depth` / `hitTest` | Native object tracker only recognizes a small predefined category set |
| Standard UI selection, drag, resize | SceneCore `InteractableComponent` / `MovableComponent` / Compose XR | Works across gaze, hand rays, poke, controllers, and mouse without `HAND_TRACKING` permission |
| Custom hand gestures (sign, hold, pinch distance, palm HUD) | `Hand` (26 `HandJointType` poses) + custom geometric state machine (or Unity XR Hands) | Native 3D skeletal poses synced to HMD space; far lower latency than camera ML |
| Animate wearer's 3D avatar face | `Face.getUserFace` / `XR_ANDROID_face_tracking` (68 blendshapes) -> morph targets on your rigged mesh | Native inward sensors; no raw wearer face video or native mesh exposed |
| 3D face mesh of *another person* in AR | World-facing `Camera2`/`CameraX` + MediaPipe `FaceLandmarker` (478 landmarks + 52 blendshapes) | Native `Face` tracks only the wearer; mobile ARCore Augmented Faces is smartphone-only |

---

## Primary Official Documentation

- Android XR Hub: https://developer.android.com/develop/xr
- Jetpack XR SDK: https://developer.android.com/develop/xr/jetpack-xr-sdk
- ARCore for Jetpack XR Reference: https://developer.android.com/reference/androidx/xr/arcore
- OpenXR for Android XR: https://developer.android.com/develop/xr/openxr
- AndroidX Latest Release Notes: https://developer.android.com/jetpack/androidx/releases/androidx-latest
- MediaPipe Tasks Vision (Android): https://ai.google.dev/edge/mediapipe/solutions/vision/object_detector/android
