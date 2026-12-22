from __future__ import annotations

import argparse
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import trimesh
from PIL import Image

VENDOR_DIR = Path(__file__).resolve().parent / "vendor" / "TripoSR"
if str(VENDOR_DIR) not in sys.path:
    sys.path.insert(0, str(VENDOR_DIR))

from tsr.system import TSR  # noqa: E402
from tsr.utils import resize_foreground  # noqa: E402


def _prepare_triposr_input(image_path: Path, mask_path: Path | None, fg_ratio: float = 0.85) -> Image.Image:
    with Image.open(image_path) as im:
        rgb = im.convert("RGB")
    if mask_path is not None and mask_path.is_file():
        with Image.open(mask_path) as m:
            alpha = m.convert("L").resize(rgb.size, Image.Resampling.BILINEAR)
        rgba = rgb.convert("RGBA")
        rgba.putalpha(alpha)
        rgba = resize_foreground(rgba, fg_ratio)
        arr = np.asarray(rgba, dtype=np.float32) / 255.0
        a = arr[:, :, 3:4]
        comp = arr[:, :, :3] * a + (1.0 - a) * 0.5
        return Image.fromarray(np.clip(comp * 255.0, 0, 255).astype(np.uint8), mode="RGB")

    # Center-pad onto neutral gray when no mask is provided
    w, h = rgb.size
    side = max(w, h)
    canvas = Image.new("RGB", (side, side), (128, 128, 128))
    canvas.paste(rgb, ((side - w) // 2, (side - h) // 2))
    return canvas


def _orient_and_normalize_mesh(mesh: trimesh.Trimesh, max_extent: float = 1.8) -> trimesh.Trimesh:
    # TripoSR coordinate frame: Z-up, front along +X; rotate into Three.js Y-up, front along +Z
    rot_z_to_y = trimesh.transformations.rotation_matrix(-np.pi / 2.0, [1.0, 0.0, 0.0])
    rot_front = trimesh.transformations.rotation_matrix(-np.pi / 2.0, [0.0, 1.0, 0.0])
    mesh.apply_transform(rot_front @ rot_z_to_y)

    bounds = mesh.bounds
    center = (bounds[0] + bounds[1]) * 0.5
    mesh.apply_translation(-center)
    span = float(np.max(bounds[1] - bounds[0]))
    if span > 1e-5:
        mesh.apply_scale(max_extent / span)

    # Ensure vertex normals are consistent for smooth PBR shading in Three.js
    mesh.fix_normals()
    return mesh


def main() -> None:
    parser = argparse.ArgumentParser(description="Build full-360 GLB mesh using MIT-licensed TripoSR")
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--out-glb", required=True, type=Path)
    parser.add_argument("--mask", type=Path, default=None)
    parser.add_argument("--mc-resolution", type=int, default=192)
    parser.add_argument("--chunk-size", type=int, default=8192)
    parser.add_argument("--foreground-ratio", type=float, default=0.85)
    args = parser.parse_args()

    t0 = time.perf_counter()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(max(1, min(12, torch.get_num_threads())))

    prep_img = _prepare_triposr_input(args.image, args.mask, fg_ratio=args.foreground_ratio)

    model = TSR.from_pretrained(
        "stabilityai/TripoSR",
        config_name="config.yaml",
        weight_name="model.ckpt",
    )
    model.renderer.set_chunk_size(args.chunk_size)
    model.to(device)

    with torch.no_grad():
        scene_codes = model([prep_img], device=device)
        meshes = model.extract_mesh(
            scene_codes,
            has_vertex_color=True,
            resolution=args.mc_resolution,
        )

    mesh = _orient_and_normalize_mesh(meshes[0], max_extent=1.8)
    args.out_glb.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = args.out_glb.with_suffix(".glb.tmp")
    mesh.export(str(tmp_path), file_type="glb")
    tmp_path.replace(args.out_glb)

    summary = {
        "glbFile": args.out_glb.name,
        "depthMethod": "triposr_360_mesh",
        "vertexCount": int(len(mesh.vertices)),
        "triangleCount": int(len(mesh.faces)),
        "bytes": int(args.out_glb.stat().st_size),
        "elapsedSec": round(time.perf_counter() - t0, 2),
    }
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
