# Test Media Suite

Four real, openly licensed, 5-second H.264 (`yuv420p`, `+faststart`, audio-stripped) test clips for end-to-end stress-testing of the 3D modeling and surface inspection pipeline.

## Clips

| File | Pipeline Target | Resolution | FPS | Duration | Frames | Size | Source | License |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `turntable.mp4` | `captureMode=rotate`, `inspectionProfile=general` | `1280×720` | `24` | `5.000s` | `120` | `1.54 MiB` (`1,609,899 B`) | Mixkit #10424 — *Rotating bowl with fruit on a white background* (`https://mixkit.co/free-stock-video/rotating-bowl-with-fruit-on-a-white-background-10424/`, trimmed `0s–5s` from `10424-720.mp4`) | Mixkit Stock Video Free License (royalty-free, commercial & non-commercial use) |
| `orbit_360.mp4` | `captureMode=orbit`, `inspectionProfile=general` | `720×960` | `24` | `5.000s` | `120` | `4.11 MiB` (`4,307,380 B`) | HuggingFace `akimanje/SplatPipe-3DGS-DataSets` — `captures/plant-20261216-144844` (`kf_000000.jpg`–`kf_000119.jpg`, real handheld iPhone 360° camera orbit around a potted bonsai plant, rotated upright `transpose=1`) | CC BY 4.0 (`https://creativecommons.org/licenses/by/4.0/`) |
| `corrosion_surface.mp4` | `captureMode=surface`, `inspectionProfile=corrosion` | `1280×720` | `30` | `5.000s` | `150` | `0.99 MiB` (`1,043,067 B`) | Mixkit #5290 — *Old rusty and deteriorated staircase seen in detail* (`https://mixkit.co/free-stock-video/old-rusty-and-deteriorated-staircase-seen-in-detail-5290/`, trimmed `4s–9s` from `5290-720.mp4`) | Mixkit Stock Video Free License (royalty-free, commercial & non-commercial use) |
| `pothole_road.mp4` | `captureMode=surface`, `inspectionProfile=road_damage` | `1280×720` | `25` | `5.000s` | `125` | `2.30 MiB` (`2,413,203 B`) | Local reference repo `ConditionVision/references/YOLOv8_Pothole_Segmentation_Road_Damage_Assessment/sample_video.mp4` (Farzad Nekouei, trimmed `6s–11s`) | MIT License |

## Verification Notes

- All four clips are real camera captures (no synthetic pan/zoom fallbacks) with zero watermarks or pre-rendered detection overlays.
- Verified with `ffprobe`: single valid `h264` (High profile, `yuv420p`) video stream per file, `5.000000s` exact duration, all under `6 MB`.
- Visual keyframe strips were inspected for every clip to confirm smooth motion, upright orientation, and subject clarity.
