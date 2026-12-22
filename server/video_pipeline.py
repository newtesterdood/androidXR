from __future__ import annotations

import io
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

DECODE_FPS = 12
MAX_KEYFRAMES = 50
MAX_CROP_VIEWS = 28
MAX_VLM_VIEWS = 6
DIVERSITY_COSINE_LIMIT = 0.955
SHARPNESS_P75_RATIO = 0.36
MIN_ABSOLUTE_SHARPNESS = 18.0
MIN_SHARP_FRAMES = 4
WINDOW_SIZE = 4
CROP_SIZE_PX = 224

_REMBG_SESSION: Any = None
_REMBG_CHECKED = False
_HUMAN_SEG_ONNX_PATH = Path(__file__).resolve().parent / "models" / "selfie_multiclass_256x256.onnx"
_HUMAN_SEG_SESSION: Any = None
_HUMAN_SEG_CHECKED = False
_POTHOLE_ONNX_PATH = Path(__file__).resolve().parent / "models" / "pothole_rfdetr_nano.onnx"
_RDD2022_ONNX_PATH = Path(__file__).resolve().parent / "models" / "rdd2022_rfdetr_small.onnx"
_POTHOLE_SESSION: Any = None
_POTHOLE_CHECKED = False
_RDD2022_SESSION: Any = None
_RDD2022_CHECKED = False
_RDD2022_CLASSES = ["longitudinal_crack", "transverse_crack", "alligator_crack", "pothole"]


def _get_human_seg_session() -> Any:
    global _HUMAN_SEG_SESSION, _HUMAN_SEG_CHECKED
    if not _HUMAN_SEG_CHECKED:
        _HUMAN_SEG_CHECKED = True
        if _HUMAN_SEG_ONNX_PATH.is_file():
            try:
                import onnxruntime as ort

                sess_opts = ort.SessionOptions()
                sess_opts.log_severity_level = 3
                _HUMAN_SEG_SESSION = ort.InferenceSession(
                    str(_HUMAN_SEG_ONNX_PATH),
                    sess_options=sess_opts,
                    providers=["CPUExecutionProvider"],
                )
            except Exception:
                _HUMAN_SEG_SESSION = None
    return _HUMAN_SEG_SESSION


def _detect_human_hand_mask(work_rgb: Image.Image) -> np.ndarray | None:
    """Segment hands, fingers, wrists, and sleeves via Apache-2.0 MediaPipe selfie_multiclass ONNX."""
    sess = _get_human_seg_session()
    if sess is None:
        return None
    try:
        inp = sess.get_inputs()[0]
        arr256 = np.asarray(work_rgb.resize((256, 256), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
        x = arr256[None, ...] if inp.shape[-1] == 3 else np.transpose(arr256, (2, 0, 1))[None, ...]
        raw = sess.run(None, {inp.name: x})[0][0]
        if raw.shape[0] == 6 and raw.shape[-1] != 6:
            raw = np.transpose(raw, (1, 2, 0))
        if float(raw.min()) < 0.0 or float(raw.max()) > 1.05:
            ex = np.exp(raw - raw.max(axis=-1, keepdims=True))
            probs = ex / np.maximum(ex.sum(axis=-1, keepdims=True), 1e-6)
        else:
            probs = raw

        skin_prob = np.maximum(probs[:, :, 2], probs[:, :, 3])
        if float(skin_prob.max()) < 0.60:
            return None

        clothes_prob = probs[:, :, 4]
        human_256 = (skin_prob >= 0.30) | (clothes_prob >= 0.55)
        if not human_256.any():
            return None

        human_w = (
            np.asarray(
                Image.fromarray((human_256.astype(np.uint8) * 255), mode="L").resize(
                    work_rgb.size, Image.Resampling.NEAREST
                ),
                dtype=np.uint8,
            )
            >= 128
        )
        human_mask = _binary_dilate3(_binary_dilate3(human_w))

        # Strip stray peeking fingertips matching the neural-confirmed skin chroma
        skin_w = (
            np.asarray(
                Image.fromarray(((skin_prob >= 0.55).astype(np.uint8) * 255), mode="L").resize(
                    work_rgb.size, Image.Resampling.NEAREST
                ),
                dtype=np.uint8,
            )
            >= 128
        )
        if int(skin_w.sum()) >= 25:
            ycbcr = np.asarray(work_rgb.convert("YCbCr"), dtype=np.float32)
            med_cb = float(np.median(ycbcr[:, :, 1][skin_w]))
            med_cr = float(np.median(ycbcr[:, :, 2][skin_w]))
            chroma_match = (
                (ycbcr[:, :, 0] >= 55.0)
                & (np.abs(ycbcr[:, :, 1] - med_cb) <= 11.0)
                & (np.abs(ycbcr[:, :, 2] - med_cr) <= 11.0)
            )
            human_mask = human_mask | _binary_dilate3(chroma_match)

        return human_mask
    except Exception:
        return None


def _get_pothole_session() -> Any:
    global _POTHOLE_SESSION, _POTHOLE_CHECKED
    if not _POTHOLE_CHECKED:
        _POTHOLE_CHECKED = True
        if _POTHOLE_ONNX_PATH.is_file():
            try:
                import onnxruntime as ort

                _POTHOLE_SESSION = ort.InferenceSession(
                    str(_POTHOLE_ONNX_PATH), providers=["CPUExecutionProvider"]
                )
            except Exception:
                _POTHOLE_SESSION = None
    return _POTHOLE_SESSION


def _get_rdd2022_session() -> Any:
    global _RDD2022_SESSION, _RDD2022_CHECKED
    if not _RDD2022_CHECKED:
        _RDD2022_CHECKED = True
        if _RDD2022_ONNX_PATH.is_file():
            try:
                import onnxruntime as ort

                _RDD2022_SESSION = ort.InferenceSession(
                    str(_RDD2022_ONNX_PATH), providers=["CPUExecutionProvider"]
                )
            except Exception:
                _RDD2022_SESSION = None
    return _RDD2022_SESSION


def _nms_boxes(detections: list[dict[str, Any]], iou_thresh: float = 0.45) -> list[dict[str, Any]]:
    ordered = sorted(detections, key=lambda d: d["score"], reverse=True)
    kept: list[dict[str, Any]] = []
    for det in ordered:
        ax1, ay1, ax2, ay2 = det["box"]
        area_a = max(1e-6, (ax2 - ax1) * (ay2 - ay1))
        duplicate = False
        for prev in kept:
            if prev["kind"] != det["kind"]:
                continue
            bx1, by1, bx2, by2 = prev["box"]
            ix1, iy1 = max(ax1, bx1), max(ay1, by1)
            ix2, iy2 = min(ax2, bx2), min(ay2, by2)
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            area_b = max(1e-6, (bx2 - bx1) * (by2 - by1))
            if inter / max(1e-6, area_a + area_b - inter) >= iou_thresh:
                duplicate = True
                break
        if not duplicate:
            kept.append(det)
    return kept


def _detect_road_defects_onnx(image_rgb: Image.Image) -> list[dict[str, Any]]:
    """Run Apache-2.0 RF-DETR pothole + RDD2022 crack ONNX models on CPU."""
    w, h = image_rgb.size
    found: list[dict[str, Any]] = []

    pothole_sess = _get_pothole_session()
    if pothole_sess is not None:
        try:
            x = (
                np.asarray(image_rgb.resize((384, 384), Image.Resampling.BILINEAR), dtype=np.float32)
                .transpose(2, 0, 1)[None]
            )
            dets6 = pothole_sess.run(["dets6"], {"image": x})[0][0]
            for x1, y1, x2, y2, score, _ in dets6:
                sc = float(score)
                if sc < 0.35:
                    continue
                bx1 = max(0.0, min(1.0, float(x1)))
                by1 = max(0.0, min(1.0, float(y1)))
                bx2 = max(0.0, min(1.0, float(x2)))
                by2 = max(0.0, min(1.0, float(y2)))
                if (bx2 - bx1) < 0.015 or (by2 - by1) < 0.015:
                    continue
                found.append(
                    {
                        "label": "pothole",
                        "kind": "pothole",
                        "score": round(sc, 3),
                        "box": [round(bx1, 4), round(by1, 4), round(bx2, 4), round(by2, 4)],
                        "pxBox": [int(bx1 * w), int(by1 * h), int(bx2 * w), int(by2 * h)],
                    }
                )
        except Exception:
            pass

    rdd_sess = _get_rdd2022_session()
    if rdd_sess is not None:
        try:
            inp = rdd_sess.get_inputs()[0]
            ih, iw = int(inp.shape[2]), int(inp.shape[3])
            mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
            std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
            arr = (
                np.asarray(image_rgb.resize((iw, ih), Image.Resampling.BILINEAR), dtype=np.float32)
                / 255.0
                - mean
            ) / std
            x = np.transpose(arr, (2, 0, 1))[None].astype(np.float32)
            dets, logits = rdd_sess.run(None, {inp.name: x})
            probs = 1.0 / (1.0 + np.exp(-logits[0]))
            for qi in range(probs.shape[0]):
                class_scores = probs[qi, : len(_RDD2022_CLASSES)]
                ci = int(np.argmax(class_scores))
                sc = float(class_scores[ci])
                if sc < 0.30:
                    continue
                cx, cy, bw, bh = [float(v) for v in dets[0, qi]]
                bx1 = max(0.0, min(1.0, cx - bw * 0.5))
                by1 = max(0.0, min(1.0, cy - bh * 0.5))
                bx2 = max(0.0, min(1.0, cx + bw * 0.5))
                by2 = max(0.0, min(1.0, cy + bh * 0.5))
                if (bx2 - bx1) < 0.015 or (by2 - by1) < 0.015:
                    continue
                lbl = _RDD2022_CLASSES[ci]
                kind = "pothole" if lbl == "pothole" else "crack"
                found.append(
                    {
                        "label": lbl,
                        "kind": kind,
                        "score": round(sc, 3),
                        "box": [round(bx1, 4), round(by1, 4), round(bx2, 4), round(by2, 4)],
                        "pxBox": [int(bx1 * w), int(by1 * h), int(bx2 * w), int(by2 * h)],
                    }
                )
        except Exception:
            pass

    return _nms_boxes(found, iou_thresh=0.45)


def _write_road_defect_overlay(
    image_rgb: Image.Image,
    detections: list[dict[str, Any]],
    out_path: Path,
) -> None:
    base = image_rgb.convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    w, h = base.size
    stroke = max(3, int(round(min(w, h) / 220.0)))

    for det in detections:
        x1, y1, x2, y2 = det["pxBox"]
        is_pothole = det["kind"] == "pothole"
        fill_rgba = (235, 52, 36, 72) if is_pothole else (255, 175, 25, 62)
        border_rgba = (255, 78, 58, 245) if is_pothole else (255, 198, 48, 245)
        tag_bg = (195, 32, 22, 230) if is_pothole else (184, 120, 12, 230)
        draw.rectangle([x1, y1, x2, y2], fill=fill_rgba, outline=border_rgba, width=stroke)

        label_text = f"{det['label'].replace('_', ' ').title()} {int(round(det['score'] * 100))}%"
        tw = max(72, len(label_text) * 7 + 12)
        th = 18
        ty = max(0, y1 - th - 2)
        draw.rectangle([x1, ty, min(w, x1 + tw), ty + th], fill=tag_bg)
        draw.text((x1 + 5, ty + 3), label_text, fill=(255, 255, 255, 255))

    Image.alpha_composite(base, overlay).convert("RGB").save(out_path, format="JPEG", quality=92)


def _get_rembg_session() -> Any:
    global _REMBG_SESSION, _REMBG_CHECKED
    if not _REMBG_CHECKED:
        _REMBG_CHECKED = True
        try:
            from rembg import new_session

            _REMBG_SESSION = new_session("u2netp")
        except Exception:
            _REMBG_SESSION = None
    return _REMBG_SESSION


def _keep_primary_center_component(fg: np.ndarray) -> np.ndarray:
    h, w = fg.shape
    scale_h = min(h, 96)
    scale_w = max(1, int(round(w * (scale_h / float(h)))))
    if scale_w > 96:
        scale_w = 96
        scale_h = max(1, int(round(h * (scale_w / float(w)))))

    small_img = Image.fromarray((fg.astype(np.uint8) * 255), mode="L").resize(
        (scale_w, scale_h), Image.Resampling.NEAREST
    )
    small = np.asarray(small_img, dtype=np.uint8) >= 128
    visited = np.zeros_like(small, dtype=bool)
    components: list[tuple[float, list[tuple[int, int]], tuple[int, int, int, int]]] = []

    ys_all, xs_all = np.nonzero(small)
    for sy, sx in zip(ys_all.tolist(), xs_all.tolist()):
        if visited[sy, sx]:
            continue
        stack = [(sy, sx)]
        visited[sy, sx] = True
        pixels: list[tuple[int, int]] = []
        min_y = max_y = sy
        min_x = max_x = sx
        sum_y = 0
        sum_x = 0
        while stack:
            cy, cx = stack.pop()
            pixels.append((cy, cx))
            sum_y += cy
            sum_x += cx
            if cy < min_y:
                min_y = cy
            if cy > max_y:
                max_y = cy
            if cx < min_x:
                min_x = cx
            if cx > max_x:
                max_x = cx
            if cy > 0 and small[cy - 1, cx] and not visited[cy - 1, cx]:
                visited[cy - 1, cx] = True
                stack.append((cy - 1, cx))
            if cy + 1 < scale_h and small[cy + 1, cx] and not visited[cy + 1, cx]:
                visited[cy + 1, cx] = True
                stack.append((cy + 1, cx))
            if cx > 0 and small[cy, cx - 1] and not visited[cy, cx - 1]:
                visited[cy, cx - 1] = True
                stack.append((cy, cx - 1))
            if cx + 1 < scale_w and small[cy, cx + 1] and not visited[cy, cx + 1]:
                visited[cy, cx + 1] = True
                stack.append((cy, cx + 1))

        area = len(pixels)
        if area < 4:
            continue
        ny = (sum_y / float(area)) / float(scale_h)
        nx = (sum_x / float(area)) / float(scale_w)
        dist2 = (nx - 0.5) ** 2 + (ny - 0.5) ** 2
        center_weight = float(np.exp(-3.2 * dist2))
        score = float(area) * (0.22 + 0.78 * center_weight)
        components.append((score, pixels, (min_x, min_y, max_x, max_y)))

    if len(components) <= 1:
        return fg

    components.sort(key=lambda item: item[0], reverse=True)
    _, best_pixels, (bx0, by0, bx1, by1) = components[0]
    pad_x = max(2, int(round(scale_w * 0.04)))
    pad_y = max(2, int(round(scale_h * 0.04)))

    keep_small = np.zeros_like(small, dtype=bool)
    for py, px in best_pixels:
        keep_small[py, px] = True

    for _, pixels, (cx0, cy0, cx1, cy1) in components[1:]:
        overlaps = (
            cx1 >= bx0 - pad_x
            and cx0 <= bx1 + pad_x
            and cy1 >= by0 - pad_y
            and cy0 <= by1 + pad_y
        )
        if overlaps and len(pixels) >= max(4, int(len(best_pixels) * 0.03)):
            for py, px in pixels:
                keep_small[py, px] = True

    keep_small = _binary_dilate3(keep_small)
    keep_full = (
        np.asarray(
            Image.fromarray((keep_small.astype(np.uint8) * 255), mode="L").resize(
                (w, h), Image.Resampling.NEAREST
            ),
            dtype=np.uint8,
        )
        >= 128
    )
    filtered = fg & keep_full
    return filtered if filtered.any() else fg


def _segment_salient_u2netp(
    image_path: Path,
    alpha_threshold: int = 165,
) -> tuple[float, tuple[float, float, float, float] | None, bytes | None]:
    session = _get_rembg_session()
    if session is None:
        return 0.0, None, None
    try:
        from rembg import remove

        with Image.open(image_path) as im:
            rgb = im.convert("RGB")
            work = rgb.copy()
            work.thumbnail((320, 320), Image.Resampling.BILINEAR)
        cutout = remove(work, session=session)
        alpha = np.asarray(cutout.split()[-1], dtype=np.uint8)
        fg = alpha >= alpha_threshold
        fg = _binary_dilate3(_binary_erode3(fg))
        if not fg.any():
            return 0.0, None, None

        human_mask = _detect_human_hand_mask(work)
        if human_mask is not None and human_mask.shape == fg.shape:
            fg_no_hand = fg & ~human_mask
            fg_no_hand = _binary_dilate3(_binary_erode3(fg_no_hand))
            if float(fg_no_hand.mean()) >= 0.012:
                fg = fg_no_hand

        fg = _keep_primary_center_component(fg)
        ratio = float(fg.mean())
        if ratio < 0.012 or ratio > 0.92:
            return ratio, None, None

        ys, xs = np.nonzero(fg)
        h, w = fg.shape
        x0 = max(0.0, float(xs.min()) / w - 0.03)
        y0 = max(0.0, float(ys.min()) / h - 0.03)
        x1 = min(1.0, float(xs.max()) / w + 0.03)
        y1 = min(1.0, float(ys.max()) / h + 0.03)
        if (x1 - x0) < 0.06 or (y1 - y0) < 0.06:
            return ratio, None, None

        buf = io.BytesIO()
        Image.fromarray((fg.astype(np.uint8) * 255), mode="L").save(buf, format="PNG")
        return ratio, (x0, y0, x1, y1), buf.getvalue()
    except Exception:
        return 0.0, None, None


@dataclass(frozen=True)
class CandidateFrame:
    index: int
    path: Path
    sharpness: float
    fg_ratio: float = 0.0
    fg_bbox: tuple[float, float, float, float] | None = None  # normalized (x0, y0, x1, y1)


def _decode_candidates(video_path: Path, tmp_dir: Path) -> list[Path]:
    tmp_dir.mkdir(parents=True, exist_ok=True)
    out_pattern = str(tmp_dir / "cand_%04d.jpg")

    def _run_ffmpeg(vf: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(video_path),
                "-vf",
                vf,
                "-q:v",
                "2",
                out_pattern,
            ],
            capture_output=True,
            text=True,
            check=False,
        )

    proc = _run_ffmpeg(f"fps={DECODE_FPS},scale='min(1280,iw)':-2")
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg decode failed: {proc.stderr.strip() or proc.returncode}")

    frames = sorted(tmp_dir.glob("cand_*.jpg"))
    if not frames:
        proc = _run_ffmpeg("scale='min(1280,iw)':-2")
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg fallback decode failed: {proc.stderr.strip() or proc.returncode}")
        frames = sorted(tmp_dir.glob("cand_*.jpg"))

    if not frames:
        raise RuntimeError("No frames could be decoded from video")
    return frames


def _laplacian_sharpness(gray: np.ndarray) -> float:
    h, w = gray.shape
    y0, y1 = int(h * 0.15), int(h * 0.85)
    x0, x1 = int(w * 0.15), int(w * 0.85)
    roi = gray[y0:y1, x0:x1] if (y1 - y0 >= 3 and x1 - x0 >= 3) else gray
    if roi.shape[0] < 3 or roi.shape[1] < 3:
        return 0.0
    lap = (
        roi[:-2, 1:-1]
        + roi[2:, 1:-1]
        + roi[1:-1, :-2]
        + roi[1:-1, 2:]
        - 4.0 * roi[1:-1, 1:-1]
    )
    return float(np.var(lap))


def _perceptual_descriptor(img: Image.Image) -> np.ndarray:
    rgb_vec = (
        np.asarray(img.resize((16, 16), Image.Resampling.BILINEAR), dtype=np.float32).reshape(-1)
        / 255.0
    )
    rgb_centered = rgb_vec - float(rgb_vec.mean())
    rgb_norm = float(np.linalg.norm(rgb_centered))
    if rgb_norm > 1e-6:
        rgb_centered = rgb_centered / rgb_norm

    hsv = np.asarray(
        img.resize((64, 64), Image.Resampling.BILINEAR).convert("HSV"),
        dtype=np.uint8,
    )
    hists = [
        np.histogram(hsv[:, :, ch], bins=8, range=(0, 256))[0].astype(np.float32)
        for ch in range(3)
    ]
    hsv_vec = np.concatenate(hists)
    hsv_norm = float(np.linalg.norm(hsv_vec))
    if hsv_norm > 1e-6:
        hsv_vec = hsv_vec / hsv_norm

    combined = np.concatenate([rgb_centered, 0.35 * hsv_vec])
    total_norm = float(np.linalg.norm(combined))
    return combined / total_norm if total_norm > 1e-6 else combined


def _select_sharp_candidates(candidates: list[CandidateFrame]) -> tuple[list[CandidateFrame], float]:
    window_winners = [
        max(candidates[i : i + WINDOW_SIZE], key=lambda c: c.sharpness)
        for i in range(0, len(candidates), WINDOW_SIZE)
    ]
    sharp_vals = [c.sharpness for c in window_winners]
    median_sharpness = float(np.median(sharp_vals))
    p75_sharpness = float(np.percentile(sharp_vals, 75))
    threshold = max(MIN_ABSOLUTE_SHARPNESS, SHARPNESS_P75_RATIO * p75_sharpness)
    sharp = [c for c in window_winners if c.sharpness >= threshold]

    min_keep = min(MIN_SHARP_FRAMES, len(candidates))
    if len(sharp) < min_keep:
        top_by_sharpness = sorted(window_winners, key=lambda c: c.sharpness, reverse=True)[:min_keep]
        if len(top_by_sharpness) < min_keep:
            top_by_sharpness = sorted(candidates, key=lambda c: c.sharpness, reverse=True)[:min_keep]
        sharp = sorted(top_by_sharpness, key=lambda c: c.index)
    return sharp, median_sharpness


def _select_diverse_keyframes(sharp_frames: list[CandidateFrame]) -> list[CandidateFrame]:
    ranked = sorted(sharp_frames, key=lambda c: c.sharpness, reverse=True)
    kept: list[CandidateFrame] = []
    kept_descriptors: list[np.ndarray] = []

    for cand in ranked:
        if len(kept) >= MAX_KEYFRAMES:
            break
        with Image.open(cand.path) as im:
            rgb = im.convert("RGB")
            if cand.fg_bbox is not None:
                w, h = rgb.size
                x0, y0, x1, y1 = cand.fg_bbox
                crop_box = (
                    max(0, int(x0 * w)),
                    max(0, int(y0 * h)),
                    min(w, max(1, int(x1 * w))),
                    min(h, max(1, int(y1 * h))),
                )
                if crop_box[2] - crop_box[0] >= 16 and crop_box[3] - crop_box[1] >= 16:
                    rgb = rgb.crop(crop_box)
            desc = _perceptual_descriptor(rgb)
        if any(float(np.dot(desc, prev)) > DIVERSITY_COSINE_LIMIT for prev in kept_descriptors):
            continue
        kept.append(cand)
        kept_descriptors.append(desc)

    kept.sort(key=lambda c: c.index)
    return kept


def _compute_rotate_foreground_stats(
    raw_paths: list[Path],
) -> tuple[np.ndarray | None, list[tuple[float, tuple[float, float, float, float] | None, np.ndarray | None]]]:
    """
    Estimate static room background via temporal median across frames in Rotate Object mode.
    Returns (bg_median_160, per_frame_stats) where each stat is (fg_ratio, norm_bbox, fg_mask_160).
    """
    n = len(raw_paths)
    if n < 4:
        return None, [(0.0, None, None)] * n

    size = 160
    stack = np.empty((n, size, size, 3), dtype=np.float32)
    for i, path in enumerate(raw_paths):
        with Image.open(path) as im:
            stack[i] = np.asarray(
                im.convert("RGB").resize((size, size), Image.Resampling.BILINEAR),
                dtype=np.float32,
            )

    bg_median = np.median(stack, axis=0)
    # Focus foreground search on central capture region so peripheral TV/background flicker is ignored
    cy0, cy1 = int(size * 0.14), int(size * 0.88)
    cx0, cx1 = int(size * 0.14), int(size * 0.86)
    center_area = float((cy1 - cy0) * (cx1 - cx0))

    stats: list[tuple[float, tuple[float, float, float, float] | None, np.ndarray | None]] = []
    for i in range(n):
        diff = np.mean(np.abs(stack[i] - bg_median), axis=2)
        fg_raw = diff > 24.0
        fg_clean = _binary_dilate3(_binary_erode3(fg_raw))
        fg_center = np.zeros_like(fg_clean)
        fg_center[cy0:cy1, cx0:cx1] = fg_clean[cy0:cy1, cx0:cx1]

        count = int(fg_center.sum())
        ratio = count / max(1.0, center_area)
        if ratio < 0.02:
            stats.append((ratio, None, fg_center))
            continue

        ys, xs = np.nonzero(fg_center)
        # Reject frames where foreground difference is scattered across almost the entire center
        # (happens on empty pre-positioning frames when the object was present for >50% of the video)
        x0 = max(0.0, float(np.percentile(xs, 8)) / size - 0.03)
        y0 = max(0.0, float(np.percentile(ys, 8)) / size - 0.03)
        x1 = min(1.0, float(np.percentile(xs, 92)) / size + 0.03)
        y1 = min(1.0, float(np.percentile(ys, 92)) / size + 0.03)
        if (x1 - x0) < 0.08 or (y1 - y0) < 0.08:
            stats.append((ratio, None, fg_center))
            continue
        stats.append((ratio, (x0, y0, x1, y1), fg_center))

    return bg_median, stats


def _bbox_from_mask_bytes(mask_bytes: bytes | None) -> tuple[float, float, float, float] | None:
    if not mask_bytes:
        return None
    try:
        with Image.open(io.BytesIO(mask_bytes)) as m:
            arr = np.asarray(m.convert("L"), dtype=np.uint8)
        ys, xs = np.nonzero(arr >= 128)
        if len(xs) < 16:
            return None
        h, w = arr.shape
        x0 = max(0.0, float(xs.min()) / w - 0.05)
        y0 = max(0.0, float(ys.min()) / h - 0.05)
        x1 = min(1.0, float(xs.max()) / w + 0.05)
        y1 = min(1.0, float(ys.max()) / h + 0.05)
        return (x0, y0, x1, y1)
    except Exception:
        return None


def _square_crop_around_bbox(
    img: Image.Image,
    bbox: tuple[float, float, float, float],
    pad_scale: float = 1.15,
    fg_mask_160: np.ndarray | None = None,
) -> Image.Image:
    w, h = img.size
    x0, y0, x1, y1 = bbox
    cx = (x0 + x1) * 0.5 * w
    cy = (y0 + y1) * 0.5 * h
    bw = (x1 - x0) * w
    bh = (y1 - y0) * h
    side = max(32.0, max(bw, bh) * pad_scale)
    side = min(side, float(min(w, h)))

    left = int(round(max(0.0, min(w - side, cx - side * 0.5))))
    top = int(round(max(0.0, min(h - side, cy - side * 0.5))))
    right = min(w, left + int(round(side)))
    bottom = min(h, top + int(round(side)))

    source = img
    if fg_mask_160 is not None:
        # Softly neutralize static room background outside dilated moving foreground
        dilated = _binary_dilate3(_binary_dilate3(fg_mask_160))
        mask_img = Image.fromarray((dilated.astype(np.uint8) * 255), mode="L").resize(
            (w, h), Image.Resampling.BILINEAR
        )
        mask_img = mask_img.filter(ImageFilter.GaussianBlur(radius=6.0))
        neutral = Image.new("RGB", (w, h), (128, 128, 128))
        source = Image.composite(img, neutral, mask_img)

    return source.crop((left, top, right, bottom)).resize(
        (CROP_SIZE_PX, CROP_SIZE_PX), Image.Resampling.LANCZOS
    )


def _center_square_crop(img: Image.Image, fraction: float) -> Image.Image:
    w, h = img.size
    side = max(1, int(round(min(w, h) * fraction)))
    left = (w - side) // 2
    top = (h - side) // 2
    return img.crop((left, top, left + side, top + side)).resize(
        (CROP_SIZE_PX, CROP_SIZE_PX), Image.Resampling.LANCZOS
    )


def _generate_multiscale_crops(
    frame_paths: list[Path],
    out_dir: Path,
    frame_bboxes: list[tuple[float, float, float, float] | None] | None = None,
    frame_fg_masks: list[np.ndarray | None] | None = None,
) -> list[str]:
    if not frame_paths:
        return []
    crops_dir = out_dir / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)

    n = len(frame_paths)
    if n <= MAX_CROP_VIEWS:
        indices = list(range(n))
    else:
        indices = [int(round(v)) for v in np.linspace(0, n - 1, MAX_CROP_VIEWS)]

    saved: list[str] = []
    for crop_idx, frame_idx in enumerate(indices):
        bbox = frame_bboxes[frame_idx] if frame_bboxes else None
        fg_mask = frame_fg_masks[frame_idx] if frame_fg_masks else None
        with Image.open(frame_paths[frame_idx]) as im:
            rgb = im.convert("RGB")
            tight_name = f"crop_tight_{crop_idx:02d}.jpg"
            mid_name = f"crop_mid_{crop_idx:02d}.jpg"
            if bbox is not None:
                # Keep natural tight/mid crops around the isolated foreground bbox (no flat-gray
                # cutout fill, which hurts MobileNetV3 similarity against natural live camera frames).
                _square_crop_around_bbox(rgb, bbox, pad_scale=1.08, fg_mask_160=None).save(
                    crops_dir / tight_name, format="JPEG", quality=90
                )
                _square_crop_around_bbox(rgb, bbox, pad_scale=1.45, fg_mask_160=None).save(
                    crops_dir / mid_name, format="JPEG", quality=90
                )
            else:
                _center_square_crop(rgb, 0.58).save(crops_dir / tight_name, format="JPEG", quality=90)
                _center_square_crop(rgb, 0.82).save(crops_dir / mid_name, format="JPEG", quality=90)
            saved.append(f"crops/{tight_name}")
            saved.append(f"crops/{mid_name}")
    return saved


def _build_roi_mask(width: int, height: int, mask_bytes: bytes | None) -> np.ndarray:
    if mask_bytes:
        try:
            with Image.open(io.BytesIO(mask_bytes)) as raw_mask:
                if raw_mask.mode == "P" and "transparency" in raw_mask.info:
                    raw_mask = raw_mask.convert("RGBA")
                resized = raw_mask.resize((width, height), Image.Resampling.NEAREST)
                if resized.mode in ("RGBA", "LA"):
                    alpha = np.asarray(resized.getchannel("A"), dtype=np.uint8)
                    if int(alpha.min()) < 255:
                        mask = alpha > 127
                    else:
                        mask = np.asarray(resized.convert("L"), dtype=np.uint8) > 127
                else:
                    mask = np.asarray(resized.convert("L"), dtype=np.uint8) > 127
                if mask.any():
                    return mask
        except Exception:
            pass

    mask = np.zeros((height, width), dtype=bool)
    y0, y1 = int(height * 0.15), int(height * 0.85)
    x0, x1 = int(width * 0.15), int(width * 0.85)
    mask[y0:y1, x0:x1] = True
    return mask


def _rgb_to_hsv(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    f = rgb.astype(np.float32) / 255.0
    r, g, b = f[:, :, 0], f[:, :, 1], f[:, :, 2]
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    delta = cmax - cmin

    v = cmax
    s = np.where(cmax > 1e-6, delta / np.maximum(cmax, 1e-6), 0.0)

    h = np.zeros_like(cmax)
    nz = delta > 1e-6
    safe_delta = np.where(nz, delta, 1.0)
    r_max = nz & (cmax == r)
    g_max = nz & (cmax == g) & ~r_max
    b_max = nz & ~(r_max | g_max)

    h[r_max] = (60.0 * (((g[r_max] - b[r_max]) / safe_delta[r_max]) % 6.0))
    h[g_max] = 60.0 * (((b[g_max] - r[g_max]) / safe_delta[g_max]) + 2.0)
    h[b_max] = 60.0 * (((r[b_max] - g[b_max]) / safe_delta[b_max]) + 4.0)
    return h, s, v


def _binary_dilate3(mask: np.ndarray) -> np.ndarray:
    p = np.pad(mask, 1, mode="constant", constant_values=False)
    return (
        p[:-2, :-2] | p[:-2, 1:-1] | p[:-2, 2:]
        | p[1:-1, :-2] | p[1:-1, 1:-1] | p[1:-1, 2:]
        | p[2:, :-2] | p[2:, 1:-1] | p[2:, 2:]
    )


def _binary_erode3(mask: np.ndarray) -> np.ndarray:
    p = np.pad(mask, 1, mode="constant", constant_values=False)
    return (
        p[:-2, :-2] & p[:-2, 1:-1] & p[:-2, 2:]
        & p[1:-1, :-2] & p[1:-1, 1:-1] & p[1:-1, 2:]
        & p[2:, :-2] & p[2:, 1:-1] & p[2:, 2:]
    )


def _write_analysis_overlay(
    rgb: np.ndarray,
    primary_mask: np.ndarray,
    secondary_mask: np.ndarray,
    out_path: Path,
) -> None:
    out = rgb.astype(np.float32).copy()
    amber = np.array([255.0, 175.0, 25.0], dtype=np.float32)
    red = np.array([235.0, 52.0, 36.0], dtype=np.float32)
    border_color = np.array([255.0, 232.0, 96.0], dtype=np.float32)

    sec_only = secondary_mask & ~primary_mask
    if sec_only.any():
        out[sec_only] = out[sec_only] * 0.55 + amber * 0.45
    if primary_mask.any():
        out[primary_mask] = out[primary_mask] * 0.50 + red * 0.50

    combined = primary_mask | secondary_mask
    if combined.any():
        border = _binary_dilate3(combined) & ~_binary_erode3(combined)
        out[border] = out[border] * 0.15 + border_color * 0.85

    Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB").save(
        out_path, format="JPEG", quality=90
    )


def _grade_from_thresholds(value: float, fair: float, poor: float, severe: float) -> str:
    if value < fair:
        return "None"
    if value < poor:
        return "Fair"
    if value < severe:
        return "Poor"
    return "Severe"


def _analyze_surface(
    sharpest_frame_path: Path,
    out_dir: Path,
    inspection_profile: str,
    sharpness_median: float,
    mask_bytes: bytes | None,
) -> tuple[dict[str, Any], str | None]:
    with Image.open(sharpest_frame_path) as im:
        rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)

    h, w, _ = rgb.shape
    mask = _build_roi_mask(w, h, mask_bytes)
    mask_pixels = max(1, int(mask.sum()))
    mask_coverage_pct = round(float(mask.mean() * 100.0), 2)
    sharp_med_rounded = round(sharpness_median, 2)

    if inspection_profile == "corrosion":
        hue, sat, val = _rgb_to_hsv(rgb)
        r_ch, g_ch, b_ch = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]

        iron_oxide = (
            ((hue <= 32.0) | (hue >= 345.0))
            & (sat >= 0.22)
            & (val >= 0.14)
            & (val <= 0.88)
            & (r_ch > g_ch)
            & (g_ch > b_ch)
        )
        copper_verdigris = (
            (hue >= 125.0)
            & (hue <= 185.0)
            & (sat >= 0.20)
            & (val >= 0.18)
            & (val <= 0.85)
        )
        rust_mask = mask & iron_oxide
        verdigris_mask = mask & copper_verdigris
        detected = rust_mask | verdigris_mask

        affected_pct = round(float(detected.sum() / mask_pixels * 100.0), 2)
        rust_pct = round(float(rust_mask.sum() / mask_pixels * 100.0), 2)
        verdigris_pct = round(float(verdigris_mask.sum() / mask_pixels * 100.0), 2)
        grade = _grade_from_thresholds(affected_pct, fair=1.0, poor=5.0, severe=15.0)

        overlay_file = "analysis_overlay.jpg"
        _write_analysis_overlay(rgb, rust_mask, verdigris_mask, out_dir / overlay_file)
        return (
            {
                "profile": "corrosion",
                "affectedPercent": affected_pct,
                "rustPercent": rust_pct,
                "verdigrisPercent": verdigris_pct,
                "grade": grade,
                "sharpnessMedian": sharp_med_rounded,
                "maskCoveragePercent": mask_coverage_pct,
            },
            overlay_file,
        )

    if inspection_profile == "road_damage":
        with Image.open(sharpest_frame_path) as im_rgb:
            rgb_pil = im_rgb.convert("RGB")

        detections = _detect_road_defects_onnx(rgb_pil)
        pothole_mask = np.zeros((h, w), dtype=bool)
        crack_mask = np.zeros((h, w), dtype=bool)
        pothole_dets = [d for d in detections if d["kind"] == "pothole"]
        crack_dets = [d for d in detections if d["kind"] == "crack"]
        for det in pothole_dets:
            x1, y1, x2, y2 = det["pxBox"]
            pothole_mask[y1:y2, x1:x2] = True
        for det in crack_dets:
            x1, y1, x2, y2 = det["pxBox"]
            crack_mask[y1:y2, x1:x2] = True

        detected = pothole_mask | crack_mask
        total_pixels = max(1, h * w)
        affected_pct = round(float(detected.sum() / total_pixels * 100.0), 2)
        pothole_pct = round(float(pothole_mask.sum() / total_pixels * 100.0), 2)
        crack_density = round(float(crack_mask.sum() / total_pixels * 100.0), 2)
        max_conf = round(max((d["score"] for d in detections), default=0.0), 3)

        if len(pothole_dets) >= 3 or affected_pct >= 10.0:
            grade = "Severe"
        elif len(pothole_dets) >= 1 or affected_pct >= 3.5:
            grade = "Poor"
        elif len(crack_dets) >= 1 or affected_pct >= 0.5:
            grade = "Fair"
        else:
            grade = "None"

        overlay_file = "analysis_overlay.jpg"
        _write_road_defect_overlay(rgb_pil, detections, out_dir / overlay_file)
        return (
            {
                "profile": "road_damage",
                "detector": "rfdetr_pothole_nano+rdd2022_onnx",
                "potholeCount": len(pothole_dets),
                "crackCount": len(crack_dets),
                "maxConfidence": max_conf,
                "affectedPercent": affected_pct,
                "crackDensity": crack_density,
                "potholePercent": pothole_pct,
                "detections": detections[:24],
                "grade": grade,
                "sharpnessMedian": sharp_med_rounded,
                "maskCoveragePercent": mask_coverage_pct,
            },
            overlay_file,
        )

    return (
        {
            "profile": "general",
            "sharpnessMedian": sharp_med_rounded,
            "maskCoveragePercent": mask_coverage_pct,
            "grade": "Baseline",
        },
        None,
    )


def extract_keyframes_and_analyze(
    video_path: Path,
    out_dir: Path,
    capture_mode: str,
    inspection_profile: str,
    mask_bytes: bytes | None = None,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_dir / "_tmp_decode"

    try:
        raw_paths = _decode_candidates(video_path, tmp_dir)
        manual_bbox = _bbox_from_mask_bytes(mask_bytes)

        fg_stats: list[tuple[float, tuple[float, float, float, float] | None, np.ndarray | None]]
        if capture_mode == "rotate" and manual_bbox is None:
            _, fg_stats = _compute_rotate_foreground_stats(raw_paths)
        else:
            fg_stats = [(0.0, manual_bbox, None)] * len(raw_paths)

        candidates: list[CandidateFrame] = []
        fg_masks_by_index: dict[int, np.ndarray | None] = {}
        for idx, path in enumerate(raw_paths):
            fg_ratio, fg_bbox, fg_mask = fg_stats[idx]
            fg_masks_by_index[idx] = fg_mask
            with Image.open(path) as im:
                gray = np.asarray(im.convert("L"), dtype=np.float32)
            # Measure sharpness inside foreground bbox when available (not empty background blinds!)
            if fg_bbox is not None:
                gh, gw = gray.shape
                x0, y0, x1, y1 = fg_bbox
                roi_gray = gray[int(y0 * gh) : int(y1 * gh), int(x0 * gw) : int(x1 * gw)]
                sharp = _laplacian_sharpness(roi_gray) if roi_gray.size >= 16 else _laplacian_sharpness(gray)
            else:
                sharp = _laplacian_sharpness(gray)
            candidates.append(
                CandidateFrame(
                    index=idx,
                    path=path,
                    sharpness=sharp,
                    fg_ratio=fg_ratio,
                    fg_bbox=fg_bbox,
                )
            )

        # In Rotate Object mode, reject empty-background frames once a moving foreground object is present
        active_candidates = candidates
        if capture_mode == "rotate" and manual_bbox is None:
            fg_present = [c for c in candidates if c.fg_ratio >= 0.035 and c.fg_bbox is not None]
            if len(fg_present) >= 2:
                active_candidates = fg_present

        sharp_frames, median_sharpness = _select_sharp_candidates(active_candidates)
        kept = _select_diverse_keyframes(sharp_frames)

        saved_frame_names: list[str] = []
        saved_frame_paths: list[Path] = []
        kept_bboxes: list[tuple[float, float, float, float] | None] = []
        kept_fg_masks: list[np.ndarray | None] = []
        kept_u2net_masks: list[bytes | None] = []
        kept_fg_ratios: list[float] = []
        sharpest_kept_path: Path | None = None
        sharpest_kept_fg_mask: np.ndarray | None = None
        sharpest_kept_u2net_mask: bytes | None = None
        best_rank = -1.0

        use_u2net = manual_bbox is None and inspection_profile == "general"
        kept_ranks: list[float] = []

        if use_u2net and len(kept) > MAX_CROP_VIEWS:
            u2net_indices = {int(round(v)) for v in np.linspace(0, len(kept) - 1, MAX_CROP_VIEWS)}
        else:
            u2net_indices = set(range(len(kept)))

        for out_idx, cand in enumerate(kept):
            filename = f"frame_{out_idx:02d}.jpg"
            dest = out_dir / filename
            shutil.copy2(cand.path, dest)
            saved_frame_names.append(filename)
            saved_frame_paths.append(dest)

            bbox = cand.fg_bbox
            fg_ratio = cand.fg_ratio
            eff_sharpness = cand.sharpness
            u2_mask: bytes | None = None
            if use_u2net and out_idx in u2net_indices:
                u2_ratio, u2_bbox, u2_mask = _segment_salient_u2netp(dest)
                if u2_bbox is not None:
                    bbox = u2_bbox
                    fg_ratio = u2_ratio
                    with Image.open(dest) as im:
                        g_arr = np.asarray(im.convert("L"), dtype=np.float32)
                    gh, gw = g_arr.shape
                    x0, y0, x1, y1 = u2_bbox
                    roi_g = g_arr[int(y0 * gh) : int(y1 * gh), int(x0 * gw) : int(x1 * gw)]
                    if roi_g.size >= 16:
                        eff_sharpness = _laplacian_sharpness(roi_g)

            kept_bboxes.append(bbox)
            fg_m = fg_masks_by_index.get(cand.index)
            kept_fg_masks.append(fg_m)
            kept_u2net_masks.append(u2_mask)
            kept_fg_ratios.append(fg_ratio)

            fg_bonus = 1.0 + (8.0 * fg_ratio if u2_mask is not None else 3.0 * fg_ratio)
            rank = eff_sharpness * fg_bonus
            kept_ranks.append(rank)
            if rank > best_rank:
                best_rank = rank
                sharpest_kept_path = dest
                sharpest_kept_fg_mask = fg_m
                sharpest_kept_u2net_mask = u2_mask

        crop_frame_paths = saved_frame_paths
        crop_bboxes = kept_bboxes
        vlm_pool_indices = list(range(len(saved_frame_paths)))
        if use_u2net:
            fg_indices = [i for i, m in enumerate(kept_u2net_masks) if m is not None and kept_fg_ratios[i] >= 0.025]
            if fg_indices:
                crop_frame_paths = [saved_frame_paths[i] for i in fg_indices]
                crop_bboxes = [kept_bboxes[i] for i in fg_indices]
                vlm_pool_indices = fg_indices

        vlm_ranked = sorted(vlm_pool_indices, key=lambda i: kept_ranks[i], reverse=True)
        vlm_frames: list[str] = []
        vlm_descs: list[np.ndarray] = []
        for idx in vlm_ranked:
            if len(vlm_frames) >= MAX_VLM_VIEWS:
                break
            with Image.open(saved_frame_paths[idx]) as im:
                desc = _perceptual_descriptor(im.convert("RGB"))
            if vlm_descs and any(float(np.dot(desc, prev)) > 0.90 for prev in vlm_descs):
                continue
            vlm_frames.append(saved_frame_names[idx])
            vlm_descs.append(desc)
        if not vlm_frames and saved_frame_names:
            vlm_frames = [saved_frame_names[vlm_ranked[0]]] if vlm_ranked else [saved_frame_names[0]]

        crops = _generate_multiscale_crops(
            crop_frame_paths,
            out_dir,
            frame_bboxes=crop_bboxes,
            frame_fg_masks=None,
        )
        assert sharpest_kept_path is not None

        if inspection_profile == "road_damage" and saved_frame_paths:
            best_road_score = -1.0
            for fp in saved_frame_paths[:8]:
                try:
                    with Image.open(fp) as im_r:
                        dets_r = _detect_road_defects_onnx(im_r.convert("RGB"))
                    road_score = sum(
                        (2.0 if d["kind"] == "pothole" else 0.7) * d["score"] for d in dets_r
                    )
                    if road_score > best_road_score:
                        best_road_score = road_score
                        sharpest_kept_path = fp
                except Exception:
                    continue

        auto_mask_bytes: bytes | None = mask_bytes
        if auto_mask_bytes is None and sharpest_kept_u2net_mask is not None:
            auto_mask_bytes = sharpest_kept_u2net_mask
        elif auto_mask_bytes is None and sharpest_kept_fg_mask is not None and sharpest_kept_fg_mask.any():
            buf = io.BytesIO()
            dilated = _binary_dilate3(sharpest_kept_fg_mask)
            Image.fromarray((dilated.astype(np.uint8) * 255), mode="L").save(buf, format="PNG")
            auto_mask_bytes = buf.getvalue()

        analysis, overlay_file = _analyze_surface(
            sharpest_kept_path,
            out_dir,
            inspection_profile=inspection_profile,
            sharpness_median=median_sharpness,
            mask_bytes=auto_mask_bytes,
        )

        return {
            "frames": saved_frame_names,
            "sharpestFrame": sharpest_kept_path.name,
            "vlmFrames": vlm_frames,
            "crops": crops,
            "analysis": analysis,
            "overlayFile": overlay_file,
            "autoMaskBytes": auto_mask_bytes,
            "foregroundIsolated": any(b is not None for b in kept_bboxes),
            "totalCandidates": len(candidates),
            "sharpCount": len(sharp_frames),
        }
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
