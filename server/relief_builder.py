from __future__ import annotations

import io
import json
import os
import shlex
import struct
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageFilter

GLB_MAGIC = 0x46546C67
GLB_VERSION = 2
CHUNK_JSON = 0x4E4F534A
CHUNK_BIN = 0x004E4942

MAX_EXTENT = 1.8
PREVIEW_TEXTURE_MAX_PX = 512
UPGRADE_TEXTURE_MAX_PX = 768
DEPTH_ONNX_PATH = Path(__file__).resolve().parent / "models" / "depth_anything_v2_vits.onnx"
TRIPOSR_PYTHON = Path(__file__).resolve().parent / ".venv-ml" / "bin" / "python"
TRIPOSR_WORKER = Path(__file__).resolve().parent / "triposr_worker.py"

_ONNX_SESSION: Any = None
_ONNX_TRIED = False


def _smooth_2d(field: np.ndarray, passes: int) -> np.ndarray:
    out = field.astype(np.float32, copy=True)
    for _ in range(passes):
        p = np.pad(out, ((0, 0), (1, 1)), mode="edge")
        out = 0.25 * p[:, :-2] + 0.50 * p[:, 1:-1] + 0.25 * p[:, 2:]
        p = np.pad(out, ((1, 1), (0, 0)), mode="edge")
        out = 0.25 * p[:-2, :] + 0.50 * p[1:-1, :] + 0.25 * p[2:, :]
    return out


def _robust_normalize(arr: np.ndarray, low_pct: float = 3.0, high_pct: float = 97.0) -> np.ndarray:
    lo = float(np.percentile(arr, low_pct))
    hi = float(np.percentile(arr, high_pct))
    if hi - lo < 1e-6:
        return np.full_like(arr, 0.5, dtype=np.float32)
    return np.clip((arr - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


def _sobel_magnitude(lum: np.ndarray) -> np.ndarray:
    p = np.pad(lum, 1, mode="edge")
    gx = (
        -p[:-2, :-2] + p[:-2, 2:]
        - 2.0 * p[1:-1, :-2] + 2.0 * p[1:-1, 2:]
        - p[2:, :-2] + p[2:, 2:]
    )
    gy = (
        -p[:-2, :-2] - 2.0 * p[:-2, 1:-1] - p[:-2, 2:]
        + p[2:, :-2] + 2.0 * p[2:, 1:-1] + p[2:, 2:]
    )
    return np.hypot(gx, gy).astype(np.float32)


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


def select_sharpest_frames(
    capture_dir: Path,
    frame_names: list[str] | None = None,
    top_k: int = 1,
) -> list[Path]:
    if frame_names:
        candidates = [capture_dir / name for name in frame_names if (capture_dir / name).is_file()]
    else:
        candidates = sorted(capture_dir.glob("frame_*.jpg"))
    if not candidates:
        return []
    if len(candidates) <= top_k:
        return candidates

    scored: list[tuple[float, Path]] = []
    for path in candidates:
        try:
            with Image.open(path) as im:
                gray = np.asarray(im.convert("L"), dtype=np.float32)
            scored.append((_laplacian_sharpness(gray), path))
        except Exception:
            continue
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [path for _, path in scored[:top_k]]


def _decode_mask_grid(mask_bytes: bytes | None, grid_size: int) -> np.ndarray | None:
    if not mask_bytes:
        return None
    try:
        with Image.open(io.BytesIO(mask_bytes)) as raw_mask:
            if raw_mask.mode == "P" and "transparency" in raw_mask.info:
                raw_mask = raw_mask.convert("RGBA")
            resized = raw_mask.resize((grid_size, grid_size), Image.Resampling.BILINEAR)
            if resized.mode in ("RGBA", "LA"):
                alpha = np.asarray(resized.getchannel("A"), dtype=np.float32) / 255.0
                if float(alpha.min()) < 0.99:
                    mask = alpha
                else:
                    mask = np.asarray(resized.convert("L"), dtype=np.float32) / 255.0
            else:
                mask = np.asarray(resized.convert("L"), dtype=np.float32) / 255.0
            if float(mask.max()) > 0.1:
                return np.clip(mask, 0.0, 1.0).astype(np.float32)
    except Exception:
        return None
    return None


def _try_onnx_depth(rgb_image: Image.Image, grid_size: int) -> np.ndarray | None:
    global _ONNX_SESSION, _ONNX_TRIED
    if not DEPTH_ONNX_PATH.is_file():
        return None
    if not _ONNX_TRIED:
        _ONNX_TRIED = True
        try:
            import onnxruntime as ort  # type: ignore[import-not-found]

            _ONNX_SESSION = ort.InferenceSession(
                str(DEPTH_ONNX_PATH),
                providers=["CPUExecutionProvider"],
            )
        except Exception:
            _ONNX_SESSION = None
    if _ONNX_SESSION is None:
        return None

    try:
        inp = _ONNX_SESSION.get_inputs()[0]
        shape = inp.shape
        target_h = int(shape[2]) if len(shape) >= 4 and isinstance(shape[2], int) else 518
        target_w = int(shape[3]) if len(shape) >= 4 and isinstance(shape[3], int) else 518

        resized = rgb_image.resize((target_w, target_h), Image.Resampling.BICUBIC)
        arr = np.asarray(resized, dtype=np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        tensor = np.transpose((arr - mean) / std, (2, 0, 1))[None, ...].astype(np.float32)

        raw_out = _ONNX_SESSION.run(None, {inp.name: tensor})[0]
        depth_2d = np.squeeze(raw_out).astype(np.float32)
        if depth_2d.ndim != 2:
            return None
        depth_norm = _robust_normalize(depth_2d, 2.0, 98.0)
        depth_img = Image.fromarray((depth_norm * 255.0).astype(np.uint8), mode="L").resize(
            (grid_size, grid_size), Image.Resampling.BICUBIC
        )
        return np.asarray(depth_img, dtype=np.float32) / 255.0
    except Exception:
        return None


def _border_bevel(grid_size: int, margin: float = 0.085) -> np.ndarray:
    u = np.linspace(0.0, 1.0, grid_size, dtype=np.float32)
    v = np.linspace(0.0, 1.0, grid_size, dtype=np.float32)
    uu, vv = np.meshgrid(u, v)
    edge_dist = np.minimum(np.minimum(uu, 1.0 - uu), np.minimum(vv, 1.0 - vv))
    t = np.clip(edge_dist / max(margin, 1e-4), 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)


def _foreground_elevation(rgb_grid: np.ndarray, mask_grid: np.ndarray | None) -> np.ndarray:
    g = rgb_grid.shape[0]
    if mask_grid is not None:
        m = (mask_grid > 0.35).astype(np.float32)
        dome = (
            0.30 * _smooth_2d(m, max(2, g // 28))
            + 0.40 * _smooth_2d(m, max(4, g // 14))
            + 0.30 * _smooth_2d(m, max(8, g // 7))
        )
        return np.clip(dome * (0.25 + 0.75 * _smooth_2d(m, 2)), 0.0, 1.0).astype(np.float32)

    coords = np.linspace(-1.0, 1.0, g, dtype=np.float32)
    xx, yy = np.meshgrid(coords, coords)
    radial = np.clip(1.0 - (xx * xx + yy * yy) / 1.35, 0.0, 1.0) ** 0.75

    border_pixels = np.concatenate(
        [rgb_grid[0, :], rgb_grid[-1, :], rgb_grid[:, 0], rgb_grid[:, -1]],
        axis=0,
    )
    bg_color = np.median(border_pixels, axis=0)
    color_dist = np.linalg.norm(rgb_grid - bg_color, axis=2)
    salience = _smooth_2d(_robust_normalize(color_dist, 10.0, 95.0), max(4, g // 12))
    return np.clip(0.58 * radial + 0.42 * salience * (0.35 + 0.65 * radial), 0.0, 1.0).astype(
        np.float32
    )


def _corrosion_score(rgb_grid: np.ndarray) -> np.ndarray:
    r, g, b = rgb_grid[:, :, 0], rgb_grid[:, :, 1], rgb_grid[:, :, 2]
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    delta = cmax - cmin
    sat = np.where(cmax > 1e-6, delta / np.maximum(cmax, 1e-6), 0.0)
    warm_rust = np.clip((r - g) * 2.4, 0.0, 1.0) * np.clip((g - b) * 2.2 + 0.2, 0.0, 1.0)
    verdigris = np.clip((g - r) * 2.0, 0.0, 1.0) * np.clip((b - r) * 1.8 + 0.25, 0.0, 1.0)
    raw = np.maximum(warm_rust, verdigris) * np.clip((sat - 0.14) * 2.5, 0.0, 1.0)
    return _smooth_2d(np.clip(raw, 0.0, 1.0).astype(np.float32), 2)


def _compute_photometric_heightmap(
    rgb_image: Image.Image,
    grid_size: int,
    mask_grid: np.ndarray | None,
    inspection_profile: str,
) -> np.ndarray:
    rgb_small = (
        np.asarray(
            rgb_image.resize((grid_size, grid_size), Image.Resampling.LANCZOS),
            dtype=np.float32,
        )
        / 255.0
    )
    lum = 0.299 * rgb_small[:, :, 0] + 0.587 * rgb_small[:, :, 1] + 0.114 * rgb_small[:, :, 2]
    lum_norm = _robust_normalize(lum, 4.0, 96.0)
    lum_smooth = _smooth_2d(lum_norm, max(2, grid_size // 24))
    detail = lum_norm - _smooth_2d(lum_norm, max(3, grid_size // 16))
    sobel_norm = _robust_normalize(_sobel_magnitude(lum_norm), 20.0, 98.0)
    fg = _foreground_elevation(rgb_small, mask_grid)

    if inspection_profile == "road_damage":
        med_lum = float(np.median(lum_norm))
        depressions = np.clip((med_lum - lum_norm) / max(0.18, med_lum), 0.0, 1.0)
        cracks = np.clip(sobel_norm * (1.25 - lum_norm), 0.0, 1.0)
        height = (
            0.68
            + 0.14 * fg
            + 0.10 * lum_smooth
            - 0.44 * _smooth_2d(depressions, 2)
            - 0.30 * _smooth_2d(cracks, 1)
            + 0.08 * detail
        )
    elif inspection_profile == "corrosion":
        corr = _corrosion_score(rgb_small)
        pitting = corr * np.clip(0.45 - detail * 3.0, 0.0, 1.0)
        blister = corr * sobel_norm
        height = (
            0.46 * fg
            + 0.30 * lum_smooth
            + 0.14 * np.clip(0.5 + detail * 2.2, 0.0, 1.0)
            - 0.22 * _smooth_2d(pitting, 1)
            + 0.16 * _smooth_2d(blister, 1)
        )
    else:
        edge_relief = _smooth_2d(sobel_norm, 1)
        height = (
            0.50 * fg
            + 0.32 * lum_smooth
            + 0.12 * np.clip(0.5 + detail * 2.2, 0.0, 1.0)
            + 0.06 * edge_relief
        )

    smooth_passes = 2 if grid_size <= 64 else 3
    height = _smooth_2d(height, smooth_passes)
    return _robust_normalize(height, 1.0, 99.0)


def _apply_slab_bevel(height_01: np.ndarray, grid_size: int) -> np.ndarray:
    bevel = _border_bevel(grid_size, margin=0.085)
    interior = 0.12 + 0.88 * np.clip(height_01, 0.0, 1.0)
    return (interior * bevel).astype(np.float32)


def _crop_rgb_and_mask_tight(
    rgb_image: Image.Image,
    mask_bytes: bytes | None,
    pad_ratio: float = 0.05,
) -> tuple[Image.Image, Image.Image | None]:
    """
    When a clean foreground mask exists (2%..88% of frame), crop both RGB and mask
    tightly to the mask's bounding box (+ padding) so the entire mesh grid concentrates
    on the object instead of wasting triangles on empty room background.
    """
    if not mask_bytes:
        return rgb_image, None
    try:
        with Image.open(io.BytesIO(mask_bytes)) as raw_m:
            mask_l = raw_m.convert("L").resize(rgb_image.size, Image.Resampling.BILINEAR)
        arr = np.asarray(mask_l, dtype=np.uint8)
        fg = arr >= 115
        frac = float(fg.mean())
        if frac < 0.015 or frac > 0.88:
            return rgb_image, None
        ys, xs = np.nonzero(fg)
        w, h = rgb_image.size
        bw = max(1, int(xs.max() - xs.min()))
        bh = max(1, int(ys.max() - ys.min()))
        pad_x = max(4, int(round(bw * pad_ratio)))
        pad_y = max(4, int(round(bh * pad_ratio)))
        x0 = max(0, int(xs.min()) - pad_x)
        y0 = max(0, int(ys.min()) - pad_y)
        x1 = min(w, int(xs.max()) + 1 + pad_x)
        y1 = min(h, int(ys.max()) + 1 + pad_y)
        return rgb_image.crop((x0, y0, x1, y1)), mask_l.crop((x0, y0, x1, y1))
    except Exception:
        return rgb_image, None


def _encode_texture(
    rgb_image: Image.Image,
    max_side: int,
    alpha_mask_img: Image.Image | None = None,
) -> tuple[bytes, str]:
    w, h = rgb_image.size
    if max(w, h) > max_side:
        scale = max_side / float(max(w, h))
        tw = max(1, int(round(w * scale)))
        th = max(1, int(round(h * scale)))
        tex_img = rgb_image.resize((tw, th), Image.Resampling.LANCZOS)
    else:
        tw, th = w, h
        tex_img = rgb_image

    buf = io.BytesIO()
    if alpha_mask_img is not None:
        alpha = alpha_mask_img.resize((tw, th), Image.Resampling.BICUBIC)
        alpha = alpha.filter(ImageFilter.GaussianBlur(radius=1.1))
        rgba = tex_img.convert("RGBA")
        rgba.putalpha(alpha)
        rgba.save(buf, format="PNG", optimize=True)
        return buf.getvalue(), "image/png"

    tex_img.save(buf, format="JPEG", quality=85, optimize=True)
    return buf.getvalue(), "image/jpeg"


def _pad4(data: bytes, pad_byte: bytes) -> bytes:
    rem = len(data) % 4
    return data if rem == 0 else data + pad_byte * (4 - rem)


def _write_relief_glb_from_heightmap(
    rgb_image: Image.Image,
    height_01: np.ndarray,
    out_glb_path: Path,
    depth_scale: float,
    depth_method: str,
    texture_max_px: int = PREVIEW_TEXTURE_MAX_PX,
    cutout_mask: np.ndarray | None = None,
    alpha_mask_img: Image.Image | None = None,
) -> dict[str, Any]:
    grid_size = height_01.shape[0]
    w_px, h_px = rgb_image.size
    aspect = float(w_px) / float(max(1, h_px))
    if aspect >= 1.0:
        mesh_w = MAX_EXTENT
        mesh_h = MAX_EXTENT / aspect
    else:
        mesh_h = MAX_EXTENT
        mesh_w = MAX_EXTENT * aspect

    xs = np.linspace(-mesh_w * 0.5, mesh_w * 0.5, grid_size, dtype=np.float32)
    ys = np.linspace(mesh_h * 0.5, -mesh_h * 0.5, grid_size, dtype=np.float32)
    xx, yy = np.meshgrid(xs, ys)
    zz = ((height_01 - 0.5) * float(depth_scale)).astype(np.float32)

    positions = np.stack([xx, yy, zz], axis=-1).reshape(-1, 3).astype("<f4")

    us = np.linspace(0.0, 1.0, grid_size, dtype=np.float32)
    vs = np.linspace(0.0, 1.0, grid_size, dtype=np.float32)
    uu, vv = np.meshgrid(us, vs)
    texcoords = np.stack([uu, vv], axis=-1).reshape(-1, 2).astype("<f4")

    r_idx = np.arange(grid_size - 1, dtype=np.int64)
    c_idx = np.arange(grid_size - 1, dtype=np.int64)
    rr, cc = np.meshgrid(r_idx, c_idx, indexing="ij")
    i00 = (rr * grid_size + cc).reshape(-1)
    i01 = i00 + 1
    i10 = i00 + grid_size
    i11 = i10 + 1

    tri1 = np.stack([i00, i10, i01], axis=-1)
    tri2 = np.stack([i01, i10, i11], axis=-1)
    triangles = np.concatenate([tri1, tri2], axis=0)

    # Keep every triangle touching the slightly dilated foreground mask so the RGBA
    # alpha-masked texture renders razor-smooth sub-pixel edges with zero sawtooth steps.
    if cutout_mask is not None and cutout_mask.shape == (grid_size, grid_size):
        mask_bool = cutout_mask >= 0.25
        pad_m = np.pad(mask_bool, 1, mode="constant", constant_values=False)
        dilated = (
            pad_m[:-2, :-2] | pad_m[:-2, 1:-1] | pad_m[:-2, 2:]
            | pad_m[1:-1, :-2] | pad_m[1:-1, 1:-1] | pad_m[1:-1, 2:]
            | pad_m[2:, :-2] | pad_m[2:, 1:-1] | pad_m[2:, 2:]
        )
        mask_flat = dilated.reshape(-1)
        fg_frac = float(mask_flat.mean())
        if 0.02 <= fg_frac <= 0.96:
            tri_hits = (
                mask_flat[triangles[:, 0]].astype(np.int8)
                + mask_flat[triangles[:, 1]].astype(np.int8)
                + mask_flat[triangles[:, 2]].astype(np.int8)
            )
            kept_tris = triangles[tri_hits >= 1]
            if kept_tris.shape[0] >= 16:
                used_verts, inverse = np.unique(kept_tris.reshape(-1), return_inverse=True)
                positions = positions[used_verts]
                texcoords = texcoords[used_verts]
                triangles = inverse.reshape(-1, 3)
                pmin = positions.min(axis=0)
                pmax = positions.max(axis=0)
                center = (pmin + pmax) * 0.5
                positions = (positions - center).astype("<f4")
                span = float(max(pmax[0] - pmin[0], pmax[1] - pmin[1], 1e-4))
                if span > 1e-4:
                    scale = MAX_EXTENT / span
                    positions[:, 0] *= scale
                    positions[:, 1] *= scale
                    positions[:, 2] *= min(scale, 1.8)

    vertex_count = int(positions.shape[0])
    triangle_count = int(triangles.shape[0])

    v0 = positions[triangles[:, 0]]
    v1 = positions[triangles[:, 1]]
    v2 = positions[triangles[:, 2]]
    face_normals = np.cross(v1 - v0, v2 - v0)

    normals = np.zeros((vertex_count, 3), dtype=np.float32)
    np.add.at(normals, triangles[:, 0], face_normals)
    np.add.at(normals, triangles[:, 1], face_normals)
    np.add.at(normals, triangles[:, 2], face_normals)
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.where(norms > 1e-8, normals / np.maximum(norms, 1e-8), np.array([0.0, 0.0, 1.0], dtype=np.float32))
    normals = normals.astype("<f4")

    if vertex_count <= 65535:
        indices_arr = triangles.reshape(-1).astype("<u2")
        index_component_type = 5123
    else:
        indices_arr = triangles.reshape(-1).astype("<u4")
        index_component_type = 5125

    pos_bytes = positions.tobytes()
    norm_bytes = normals.tobytes()
    uv_bytes = texcoords.tobytes()
    idx_bytes = indices_arr.tobytes()
    tex_bytes, tex_mime = _encode_texture(
        rgb_image, max_side=texture_max_px, alpha_mask_img=alpha_mask_img
    )

    chunks = [pos_bytes, norm_bytes, uv_bytes, idx_bytes, tex_bytes]
    offsets: list[int] = []
    lengths: list[int] = []
    bin_parts: list[bytes] = []
    cursor = 0
    for raw in chunks:
        offsets.append(cursor)
        lengths.append(len(raw))
        padded = _pad4(raw, b"\x00")
        bin_parts.append(padded)
        cursor += len(padded)
    bin_blob = b"".join(bin_parts)

    pos_min = [float(v) for v in positions.min(axis=0)]
    pos_max = [float(v) for v in positions.max(axis=0)]
    norm_min = [float(v) for v in normals.min(axis=0)]
    norm_max = [float(v) for v in normals.max(axis=0)]

    gltf = {
        "asset": {"version": "2.0", "generator": "xr-relief-builder"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"name": "CapturedReliefMesh", "mesh": 0}],
        "meshes": [
            {
                "name": "CapturedReliefMesh",
                "primitives": [
                    {
                        "attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2},
                        "indices": 3,
                        "material": 0,
                        "mode": 4,
                    }
                ],
            }
        ],
        "buffers": [{"byteLength": len(bin_blob)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": offsets[0], "byteLength": lengths[0], "target": 34962},
            {"buffer": 0, "byteOffset": offsets[1], "byteLength": lengths[1], "target": 34962},
            {"buffer": 0, "byteOffset": offsets[2], "byteLength": lengths[2], "target": 34962},
            {"buffer": 0, "byteOffset": offsets[3], "byteLength": lengths[3], "target": 34963},
            {"buffer": 0, "byteOffset": offsets[4], "byteLength": lengths[4]},
        ],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": vertex_count,
                "type": "VEC3",
                "min": pos_min,
                "max": pos_max,
            },
            {
                "bufferView": 1,
                "componentType": 5126,
                "count": vertex_count,
                "type": "VEC3",
                "min": norm_min,
                "max": norm_max,
            },
            {
                "bufferView": 2,
                "componentType": 5126,
                "count": vertex_count,
                "type": "VEC2",
                "min": [0.0, 0.0],
                "max": [1.0, 1.0],
            },
            {
                "bufferView": 3,
                "componentType": index_component_type,
                "count": int(indices_arr.size),
                "type": "SCALAR",
                "min": [0],
                "max": [vertex_count - 1],
            },
        ],
        "samplers": [
            {
                "magFilter": 9729,
                "minFilter": 9987,
                "wrapS": 33071,
                "wrapT": 33071,
            }
        ],
        "images": [
            {
                "bufferView": 4,
                "mimeType": tex_mime,
                "name": "CapturedReliefTexture",
            }
        ],
        "textures": [{"sampler": 0, "source": 0}],
        "materials": [
            {
                "name": "CapturedReliefMaterial",
                "doubleSided": True,
                **(
                    {"alphaMode": "MASK", "alphaCutoff": 0.45}
                    if alpha_mask_img is not None
                    else {}
                ),
                "pbrMetallicRoughness": {
                    "baseColorTexture": {"index": 0},
                    "roughnessFactor": 0.72,
                    "metallicFactor": 0.05,
                },
            }
        ],
    }

    json_bytes = _pad4(json.dumps(gltf, separators=(",", ":")).encode("utf-8"), b" ")
    total_length = 12 + 8 + len(json_bytes) + 8 + len(bin_blob)
    glb_bytes = (
        struct.pack("<III", GLB_MAGIC, GLB_VERSION, total_length)
        + struct.pack("<II", len(json_bytes), CHUNK_JSON)
        + json_bytes
        + struct.pack("<II", len(bin_blob), CHUNK_BIN)
        + bin_blob
    )

    out_glb_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_glb_path.with_suffix(".glb.tmp")
    tmp_path.write_bytes(glb_bytes)
    os.replace(tmp_path, out_glb_path)

    return {
        "glbFile": out_glb_path.name,
        "vertexCount": vertex_count,
        "triangleCount": triangle_count,
        "depthMethod": depth_method,
        "reliefRange": [round(pos_min[2], 4), round(pos_max[2], 4)],
        "bytes": total_length,
    }


def build_relief_glb(
    image_path: Path,
    out_glb_path: Path,
    mask_bytes: bytes | None = None,
    grid_size: int = 64,
    depth_scale: float = 0.24,
    inspection_profile: str = "general",
) -> dict[str, Any]:
    grid_size = max(8, int(grid_size))
    with Image.open(image_path) as im:
        raw_rgb = im.convert("RGB")

    use_cutout = inspection_profile == "general" and mask_bytes is not None
    if use_cutout:
        rgb_image, cropped_mask_img = _crop_rgb_and_mask_tight(raw_rgb, mask_bytes)
        if cropped_mask_img is not None:
            mask_grid = (
                np.asarray(
                    cropped_mask_img.resize((grid_size, grid_size), Image.Resampling.BILINEAR),
                    dtype=np.float32,
                )
                / 255.0
            )
        else:
            mask_grid = _decode_mask_grid(mask_bytes, grid_size)
    else:
        rgb_image = raw_rgb
        cropped_mask_img = None
        mask_grid = _decode_mask_grid(mask_bytes, grid_size)

    onnx_depth = _try_onnx_depth(rgb_image, grid_size)
    if onnx_depth is not None:
        height_01 = _apply_slab_bevel(onnx_depth, grid_size)
        depth_method = "depth_anything_v2_onnx"
    else:
        raw_height = _compute_photometric_heightmap(
            rgb_image,
            grid_size=grid_size,
            mask_grid=mask_grid,
            inspection_profile=inspection_profile,
        )
        height_01 = _apply_slab_bevel(raw_height, grid_size)
        depth_method = "photometric_relief"

    return _write_relief_glb_from_heightmap(
        rgb_image=rgb_image,
        height_01=height_01,
        out_glb_path=out_glb_path,
        depth_scale=depth_scale,
        depth_method=depth_method,
        texture_max_px=PREVIEW_TEXTURE_MAX_PX,
        cutout_mask=mask_grid if cropped_mask_img is not None else None,
        alpha_mask_img=cropped_mask_img,
    )


def _run_external_recon_3d(
    cmd_template: str,
    image_path: Path,
    out_glb_path: Path,
    capture_dir: Path,
) -> dict[str, Any]:
    raw_tokens = shlex.split(cmd_template)
    if not raw_tokens:
        raise ValueError("RECON_3D_CMD is empty")

    subs = {
        "image": str(image_path),
        "out_glb": str(out_glb_path),
        "capture_dir": str(capture_dir),
    }
    argv = [token.format(**subs) for token in raw_tokens]
    proc = subprocess.run(argv, capture_output=True, text=True, check=False, timeout=600)
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(f"RECON_3D_CMD failed (exit {proc.returncode}): {err}")
    if not out_glb_path.is_file() or out_glb_path.stat().st_size < 12:
        raise RuntimeError(f"RECON_3D_CMD did not produce a valid GLB at {out_glb_path}")
    with out_glb_path.open("rb") as fh:
        if fh.read(4) != b"glTF":
            raise RuntimeError(f"RECON_3D_CMD output at {out_glb_path} is not a GLB file")

    return {
        "glbFile": out_glb_path.name,
        "depthMethod": "external_recon_3d",
        "bytes": out_glb_path.stat().st_size,
    }


def _run_triposr_360(
    image_path: Path,
    out_glb_path: Path,
    mask_path: Path | None,
    mc_resolution: int = 192,
) -> dict[str, Any] | None:
    if not TRIPOSR_PYTHON.is_file() or not TRIPOSR_WORKER.is_file():
        return None
    argv = [
        str(TRIPOSR_PYTHON),
        str(TRIPOSR_WORKER),
        "--image",
        str(image_path),
        "--out-glb",
        str(out_glb_path),
        "--mc-resolution",
        str(mc_resolution),
    ]
    if mask_path is not None and mask_path.is_file():
        argv.extend(["--mask", str(mask_path)])
    proc = subprocess.run(argv, capture_output=True, text=True, check=False, timeout=300)
    if proc.returncode != 0 or not out_glb_path.is_file():
        return None
    for line in reversed((proc.stdout or "").splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                parsed = json.loads(line)
                if isinstance(parsed, dict) and parsed.get("glbFile"):
                    return parsed
            except Exception:
                pass
    return {
        "glbFile": out_glb_path.name,
        "depthMethod": "triposr_360_mesh",
        "bytes": out_glb_path.stat().st_size,
    }


def run_async_3d_upgrade(capture_dir: Path, entry: dict[str, Any]) -> dict[str, Any]:
    frame_names = entry.get("frames") if isinstance(entry.get("frames"), list) else None
    top_frames = select_sharpest_frames(capture_dir, frame_names=frame_names, top_k=3)
    if not top_frames:
        raise FileNotFoundError(f"No keyframe images available in {capture_dir}")

    sharpest_name = entry.get("sharpestFrame")
    if isinstance(sharpest_name, str) and (capture_dir / sharpest_name).is_file():
        primary_path = capture_dir / sharpest_name
        aux_frames = [p for p in top_frames if p != primary_path][:2]
    else:
        primary_path = top_frames[0]
        aux_frames = top_frames[1:]
    out_glb_path = capture_dir / "model_3d.glb"

    cmd_template = os.environ.get("RECON_3D_CMD", "").strip()
    if cmd_template:
        return _run_external_recon_3d(cmd_template, primary_path, out_glb_path, capture_dir)

    inspection_profile = str(entry.get("inspectionProfile") or "general").strip().lower()
    mask_path = capture_dir / "roi_mask.png"

    if inspection_profile == "general" and os.environ.get("DISABLE_TRIPOSR", "").strip() != "1":
        triposr_res = _run_triposr_360(
            primary_path,
            out_glb_path,
            mask_path if mask_path.is_file() else None,
            mc_resolution=192,
        )
        if triposr_res is not None:
            return triposr_res

    mask_bytes = mask_path.read_bytes() if mask_path.is_file() else None

    grid_size = 112
    with Image.open(primary_path) as im:
        raw_primary_rgb = im.convert("RGB")

    use_cutout = inspection_profile == "general" and mask_bytes is not None
    if use_cutout:
        primary_rgb, cropped_mask_img = _crop_rgb_and_mask_tight(raw_primary_rgb, mask_bytes)
        if cropped_mask_img is not None:
            mask_grid = (
                np.asarray(
                    cropped_mask_img.resize((grid_size, grid_size), Image.Resampling.BILINEAR),
                    dtype=np.float32,
                )
                / 255.0
            )
        else:
            mask_grid = _decode_mask_grid(mask_bytes, grid_size)
    else:
        primary_rgb = raw_primary_rgb
        cropped_mask_img = None
        mask_grid = _decode_mask_grid(mask_bytes, grid_size)

    onnx_depth = _try_onnx_depth(primary_rgb, grid_size)
    if onnx_depth is not None:
        base_height = onnx_depth
        depth_method = "depth_anything_v2_onnx_hd"
    else:
        base_height = _compute_photometric_heightmap(
            primary_rgb,
            grid_size=grid_size,
            mask_grid=mask_grid,
            inspection_profile=inspection_profile,
        )
        depth_method = (
            "multiframe_photometric_relief"
            if (aux_frames and cropped_mask_img is None)
            else "photometric_relief_hd"
        )

    fused_count = 1
    if aux_frames and cropped_mask_img is None:
        aux_maps: list[np.ndarray] = []
        for aux_path in aux_frames:
            try:
                with Image.open(aux_path) as aux_im:
                    aux_rgb = aux_im.convert("RGB")
                aux_h = _try_onnx_depth(aux_rgb, grid_size)
                if aux_h is None:
                    aux_h = _compute_photometric_heightmap(
                        aux_rgb,
                        grid_size=grid_size,
                        mask_grid=mask_grid,
                        inspection_profile=inspection_profile,
                    )
                aux_maps.append(aux_h)
            except Exception:
                continue

        if aux_maps:
            aux_mean = np.mean(np.stack(aux_maps, axis=0), axis=0).astype(np.float32)
            primary_detail = base_height - _smooth_2d(base_height, 4)
            aux_structure = _smooth_2d(aux_mean, 4)
            fused = 0.72 * base_height + 0.28 * aux_structure + 0.14 * primary_detail
            base_height = _robust_normalize(fused, 1.0, 99.0)
            fused_count = 1 + len(aux_maps)
            if onnx_depth is not None:
                depth_method = "multiframe_depth_anything_v2_onnx"

    height_01 = _apply_slab_bevel(base_height, grid_size)
    result = _write_relief_glb_from_heightmap(
        rgb_image=primary_rgb,
        height_01=height_01,
        out_glb_path=out_glb_path,
        depth_scale=0.30,
        depth_method=depth_method,
        texture_max_px=UPGRADE_TEXTURE_MAX_PX,
        cutout_mask=mask_grid if cropped_mask_img is not None else None,
        alpha_mask_img=cropped_mask_img,
    )
    result["fusedFrames"] = fused_count
    return result
