# Gestures & Hand Tracking on Android XR

Android XR separates gesture handling into **system-mediated multimodal interaction** (zero extra permissions, works across hands, eye gaze, controllers, and mouse) and **raw skeletal hand tracking** (`HAND_TRACKING` permission, 26 OpenXR joints for custom gestures and hand-attached UI).

---

## 1. System Input Modalities & Built-In Gestures

On XR headsets and wired XR glasses, the OS handles core gestures and routes them to apps as standard pointer/input events:

| Gesture / Input | Behavior | Requires `HAND_TRACKING`? |
| :--- | :--- | :--- |
| **Eye Gaze + Pinch** | Look at target, pinch index + thumb to click/select | No |
| **Hand Ray + Pinch / Drag** | Indirect ray from hand; pinch-and-hold to drag panels or 3D objects | No |
| **Direct Poke** | Index finger physically intersects a near panel or 3D entity | No |
| **Two-Hand Pinch** | Scale/rotate spatial panels or entities | No |
| **System Navigation Gesture** | Turn primary palm inward, pinch-and-hold, move hand to choose Home/Back, release | No (OS-reserved; do not collide with custom gestures) |
| **6DoF Controllers / Mouse** | Standard pointer/ray and `XR_ANDROID_mouse_interaction` | No |
| **AI Glasses Temple Touchpad** | Click, swipe forward, swipe backward via `Glimmer` indirect pointer gestures | No |

---

## 2. High-Level Gesture & Interaction APIs

### A. Jetpack SceneCore (`androidx.xr.scenecore`)
Attach components directly to any 3D `Entity` (glTF models, panels, groups):

- **`MovableComponent`**: System-managed grab-and-move (supports optional distance scaling `scaleInZ`).
  ```kotlin
  val movable = MovableComponent.createSystemMovable(session)
  entity.addComponent(movable)
  ```
- **`ResizableComponent`**: Built-in corner/edge drag handles for resizing spatial entities.
- **`InteractableComponent`**: Receives raw spatial `InputEvent` callbacks (action, source, pointer, ray origin/direction, `HitInfo`) for custom tap/drag/hover logic on 3D entities:
  ```kotlin
  val interactable = InteractableComponent.create(session, executor) { event ->
      when (event.action) {
          InputEvent.Action.Down -> { /* Pinch / poke / trigger start */ }
          InputEvent.Action.Move -> { /* Continuous manipulation */ }
          InputEvent.Action.Up -> { /* Release */ }
          InputEvent.Action.HoverEnter -> { /* Gaze or ray hover enter */ }
          InputEvent.Action.HoverExit -> { /* Hover exit */ }
          else -> Unit
      }
  }
  entity.addComponent(interactable)
  ```
- **`SpatialPointerComponent` & `PointerCaptureComponent`**: Customize spatial cursor appearance or capture pointer streams within a scene.

### B. Jetpack Compose for XR (`androidx.xr.compose`)
- Inside a `SpatialPanel`, system eye-gaze+pinch, hand rays, and direct poke map seamlessly onto standard Compose modifiers (`clickable`, `pointerInput`, `detectTapGestures`, `detectDragGestures`).
- At the 3D `Subspace` level, use `SubspaceModifier` (e.g., `movable`, `resizable`) for volumetric positioning and resizing.

### C. AI Glasses Touchpad Gestures (`androidx.xr.glimmer`)
For lightweight glasses without full 3D hand tracking, use `Modifier.onIndirectPointerGesture` on a focusable composable:

```kotlin
Box(
    modifier = Modifier
        .focusable()
        .onIndirectPointerGesture(
            onClick = { /* Tap on temple touchpad */ },
            onSwipeForward = { /* Next item */ },
            onSwipeBackward = { /* Previous item */ },
        )
)
```

---

## 3. Low-Level Hand Tracking (`androidx.xr.arcore.Hand`)

Use skeletal hand tracking when you need custom gestures, sign recognition, direct hand-object physics, or palm/fingertip-anchored menus.

### Setup & Permission
1. Declare in `AndroidManifest.xml` and request at runtime:
   ```xml
   <uses-permission android:name="android.permission.HAND_TRACKING" />
   ```
2. Check hardware capability via `XrDevice`, then enable in session `Config` (disabled by default):
   ```kotlin
   val config = Config.Builder(session.config)
       .setHandTracking(HandTrackingMode.BOTH)
       .build()

   when (session.configure(config)) {
       is SessionConfigureSuccess -> { /* Ready */ }
       else -> { /* Fallback to system pointer input */ }
   }
   ```

### Streaming Hand Joint Poses
```kotlin
Hand.left(session).state.collect { handState ->
    if (handState.trackingState != TrackingState.TRACKING) return@collect

    val palmPose = handState.handJoints[HandJointType.PALM]
    val thumbTip = handState.handJoints[HandJointType.THUMB_TIP]
    val indexTip = handState.handJoints[HandJointType.INDEX_TIP]
    // ...
}
```

> **API Migration Note (Alpha -> 1.0/1.1):**
> - `HandJointType` and `TrackingState` migrated from `androidx.xr.arcore` into `androidx.xr.runtime` in recent releases.
> - `Hand.State.isActive` (Boolean) was replaced by `Hand.State.trackingState` (`TrackingState`).
> - Earlier alpha builds prefixed enum constants with `HAND_JOINT_TYPE_` (e.g., `HAND_JOINT_TYPE_PALM`); current docs/versions use concise names (`HandJointType.PALM`). Verify against your pinned `androidx.xr` artifact version.

### The 26 OpenXR-Compliant Hand Joints (`HandJointType`)

| Group | Count | Joint Names |
| :--- | :---: | :--- |
| **Root** | 2 | `PALM`, `WRIST` |
| **Thumb** | 4 | `THUMB_METACARPAL`, `THUMB_PROXIMAL`, `THUMB_DISTAL`, `THUMB_TIP` |
| **Index** | 5 | `INDEX_METACARPAL`, `INDEX_PROXIMAL`, `INDEX_INTERMEDIATE`, `INDEX_DISTAL`, `INDEX_TIP` |
| **Middle** | 5 | `MIDDLE_METACARPAL`, `MIDDLE_PROXIMAL`, `MIDDLE_INTERMEDIATE`, `MIDDLE_DISTAL`, `MIDDLE_TIP` |
| **Ring** | 5 | `RING_METACARPAL`, `RING_PROXIMAL`, `RING_INTERMEDIATE`, `RING_DISTAL`, `RING_TIP` |
| **Little** | 5 | `LITTLE_METACARPAL`, `LITTLE_PROXIMAL`, `LITTLE_INTERMEDIATE`, `LITTLE_DISTAL`, `LITTLE_TIP` |

---

## 4. Building Custom Hand Gesture Detectors

Jetpack XR does **not** ship a high-level custom gesture classifier (`onThumbsUp`, `onFist`, etc.); you compute custom gestures directly from the 26 joint poses.

### Practical Geometric Heuristics
- **Pinch (with hysteresis):** Measure `distance(THUMB_TIP, INDEX_TIP)`:
  - Enter pinch when `< 0.018 m` (1.8 cm); exit pinch when `> 0.030 m` (3.0 cm) to prevent jitter chatter.
  - Scale thresholds by user hand size (e.g., `distance(WRIST, MIDDLE_PROXIMAL)`) for ergonomic robustness across hand sizes.
- **Finger Curl / Extension:** Compute dot product between proximal bone vector `(PROXIMAL -> INTERMEDIATE)` and distal bone vector `(INTERMEDIATE -> TIP)` (or tip-to-palm distance vs MCP-to-palm distance):
  - **Open Palm:** All 4 fingers extended + thumb abducted.
  - **Closed Fist / Grab:** All 4 fingers curled toward `PALM`.
  - **Point:** Index extended, middle/ring/little curled.
  - **Thumbs Up:** Thumb extended pointing `+Y` world up, other 4 fingers curled.
- **Palm-Up Menu Trigger:** Compare `PALM` normal vector against vector from `PALM` to head pose (`ArDevice`). Require stability hold (e.g., 150–250 ms) and avoid colliding with Android XR's palm-inward pinch system navigation gesture.
- **Temporal Debouncing:** Apply a 2-state hysteresis machine + minimum dwell duration (50–150 ms) before firing discrete gesture events.

---

## 5. OpenXR & Cross-Engine Hand Support

### OpenXR Extensions on Android XR
| Extension | Purpose |
| :--- | :--- |
| **`XR_EXT_hand_tracking`** | Core 26-joint skeletal tracking (`xrLocateHandJointsEXT`) |
| **`XR_EXT_hand_interaction`** | Standardized interaction profile exposing `pinch_ext`, `aim_ext`, `grip_ext`, `poke_ext` action poses |
| **`XR_FB_hand_tracking_aim`** | Standard aim ray and pinch/menu gesture bitflags |
| **`XR_ANDROID_hand_mesh`** | Android XR vendor extension delivering a **dynamic, personalized low-polygon hand mesh** (vertex + index buffers) directly from the runtime for realistic hand rendering and depth occlusion (avoids custom rigged hand skinning) |

### Unity & Game Engines
- **Unity:** Combine **Android XR Extensions for Unity** + **XR Hands** + **XR Interaction Toolkit (XRI)**.
  - XR Hands provides declarative `XRHandShape` (finger curl/splay ranges) and `XRHandPose` (orientation relative to head/world) assets for no-code gesture detection.
  - `XR_ANDROID_hand_mesh` maps directly to Unity's Android XR Hand Mesh feature.
- **Unreal Engine / Godot:** Native Android XR OpenXR plugins expose `XR_EXT_hand_tracking` and `XR_ANDROID_hand_mesh`.

### Fallback for Camera-Only AI Glasses
If targeting camera-equipped AI glasses without onboard 6DoF hand tracking, run **MediaPipe `GestureRecognizer`** (`com.google.mediapipe:tasks-vision`, 21 3D hand landmarks + built-in classifier for Closed Fist, Open Palm, Pointing Up, Thumb Down, Thumb Up, Victory, ILoveYou + custom model support) on `CameraX` `ImageAnalysis` frames.

---

## References
- ARCore for Jetpack XR Hand Tracking: https://developer.android.com/develop/xr/jetpack-xr-sdk/arcore
- Jetpack XR Input & SceneCore (`InteractableComponent`, `MovableComponent`): https://developer.android.com/develop/xr/jetpack-xr-sdk
- OpenXR Hand Mesh (`XR_ANDROID_hand_mesh`): https://developer.android.com/develop/xr/openxr
- MediaPipe Gesture Recognizer (Android): https://ai.google.dev/edge/mediapipe/solutions/vision/gesture_recognizer/android
