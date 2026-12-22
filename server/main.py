# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "fastapi>=0.115.0",
#   "uvicorn[standard]>=0.32.0",
#   "websockets>=13.0",
#   "pillow>=10.0.0",
#   "numpy>=1.26.0",
#   "python-multipart>=0.0.9",
#   "rembg>=2.0.60",
#   "onnxruntime>=1.19.0",
# ]
# ///
"""
Minimal 3-node sync hub for XR Object Scanner:
  Phone (?role=scanner)  <-->  Laptop Server (FastAPI + WS)  <-->  Aura / Viewer (?role=viewer)

Run:
  uv run server/main.py
"""
from __future__ import annotations

import asyncio
import base64
import json
import logging
import mimetypes
import os
import re
import shutil
import time
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

try:
    from barcode_lookup import lookup_barcode_deterministic
    from relief_builder import build_relief_glb, run_async_3d_upgrade, select_sharpest_frames
    from video_pipeline import extract_keyframes_and_analyze
except ImportError:
    from server.barcode_lookup import lookup_barcode_deterministic
    from server.relief_builder import build_relief_glb, run_async_3d_upgrade, select_sharpest_frames
    from server.video_pipeline import extract_keyframes_and_analyze

mimetypes.add_type("model/gltf-binary", ".glb")
logger = logging.getLogger("xr-sync-hub")

VALID_CAPTURE_MODES = {"orbit", "rotate", "surface"}
VALID_INSPECTION_PROFILES = {"general", "corrosion", "road_damage"}

ROOT_DIR = Path(__file__).resolve().parent.parent
CATALOG_DIR = Path(__file__).resolve().parent / "catalog"
CATALOG_DIR.mkdir(parents=True, exist_ok=True)
INDEX_FILE = CATALOG_DIR / "index.json"
BARCODE_CACHE_FILE = CATALOG_DIR / "barcode_cache.json"

app = FastAPI(title="XR Sync Hub")


class Hub:
    def __init__(self) -> None:
        self.scanners: set[WebSocket] = set()
        self.viewers: set[WebSocket] = set()
        self.last_capture_state: dict[str, Any] | None = None
        self.last_overlay_state: dict[str, Any] | None = None

    def _bucket(self, role: str) -> set[WebSocket]:
        return self.scanners if role == "scanner" else self.viewers

    async def connect(self, ws: WebSocket, role: str) -> None:
        await ws.accept()
        self._bucket(role).add(ws)
        await self.broadcast_peers()
        if role == "viewer":
            if self.last_capture_state is not None:
                await self._safe_send(ws, self.last_capture_state)
            if self.last_overlay_state is not None:
                await self._safe_send(ws, self.last_overlay_state)

    def disconnect(self, ws: WebSocket, role: str) -> None:
        self._bucket(role).discard(ws)

    async def _safe_send(self, ws: WebSocket, payload: dict[str, Any]) -> bool:
        try:
            await ws.send_text(json.dumps(payload))
            return True
        except Exception:
            return False

    async def broadcast(self, targets: set[WebSocket], payload: dict[str, Any]) -> None:
        dead: list[WebSocket] = []
        raw = json.dumps(payload)
        for ws in list(targets):
            try:
                await ws.send_text(raw)
            except Exception:
                dead.append(ws)
        for ws in dead:
            targets.discard(ws)

    async def broadcast_peers(self) -> None:
        msg = {
            "type": "peers",
            "scanners": len(self.scanners),
            "viewers": len(self.viewers),
        }
        await self.broadcast(self.scanners | self.viewers, msg)


hub = Hub()
_index_lock = asyncio.Lock()
_active_build_tasks: dict[str, asyncio.Task[None]] = {}


@app.websocket("/ws")
async def websocket_endpoint(
    ws: WebSocket,
    role: str = Query(default="viewer"),
) -> None:
    role = "scanner" if role == "scanner" else "viewer"
    await hub.connect(ws, role)
    try:
        while True:
            raw = await ws.receive_text()
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                continue

            msg_type = msg.get("type")
            if role == "scanner":
                if msg_type == "capture_state":
                    hub.last_capture_state = msg
                elif msg_type == "overlay_state":
                    hub.last_overlay_state = msg
                await hub.broadcast(hub.viewers, msg)
            else:
                if msg_type == "command":
                    await hub.broadcast(hub.scanners, msg)
    except WebSocketDisconnect:
        pass
    finally:
        hub.disconnect(ws, role)
        await hub.broadcast_peers()


class CapturePayload(BaseModel):
    name: str
    rawLabel: str = "object"
    modelId: str | None = None
    captureMode: str = "rotate"
    inspectionProfile: str = "general"
    capturePercent: int = 0
    lat: float | None = None
    lng: float | None = None
    barcode: str | None = None
    barcodeFormat: str | None = None
    productInfo: dict[str, Any] | None = None
    frames: list[str] = []


def _normalize_model_id(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = value.strip()
    return cleaned or None


def _normalize_capture_mode(value: str | None) -> str:
    v = (value or "rotate").strip().lower()
    return v if v in VALID_CAPTURE_MODES else "rotate"


def _normalize_inspection_profile(value: str | None) -> str:
    v = (value or "general").strip().lower()
    return v if v in VALID_INSPECTION_PROFILES else "general"


def _make_capture_id(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "object"
    ts = int(time.time())
    candidate = f"{slug}-{ts}"
    suffix = 1
    while (CATALOG_DIR / candidate).exists():
        candidate = f"{slug}-{ts}-{suffix}"
        suffix += 1
    return candidate


def _load_index() -> list[dict[str, Any]]:
    if not INDEX_FILE.exists():
        return []
    try:
        return json.loads(INDEX_FILE.read_text(encoding="utf-8"))
    except Exception:
        return []


def _save_index(items: list[dict[str, Any]]) -> None:
    tmp_path = INDEX_FILE.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(items, indent=2), encoding="utf-8")
    os.replace(tmp_path, INDEX_FILE)


def _enrich_entry(item: dict[str, Any]) -> dict[str, Any]:
    entry = dict(item)
    cid = entry.get("id", "")
    capture_dir = CATALOG_DIR / cid

    entry["frameUrls"] = [f"/server/catalog/{cid}/{f}" for f in entry.get("frames", [])]
    entry["cropUrls"] = [
        f"/server/catalog/{cid}/{c if c.startswith('crops/') else 'crops/' + c}"
        for c in entry.get("crops", [])
    ]

    overlay_file = entry.get("overlayFile")
    entry["overlayUrl"] = (
        f"/server/catalog/{cid}/{overlay_file}"
        if overlay_file and (capture_dir / overlay_file).exists()
        else None
    )

    video_file = entry.get("videoFile")
    entry["videoUrl"] = (
        f"/server/catalog/{cid}/{video_file}"
        if video_file and (capture_dir / video_file).exists()
        else None
    )

    preview_glb = entry.get("previewGlbFile")
    entry["previewGlbUrl"] = (
        f"/server/catalog/{cid}/{preview_glb}"
        if preview_glb and (capture_dir / preview_glb).exists()
        else None
    )

    model_glb = entry.get("modelGlbFile")
    entry["modelGlbUrl"] = (
        f"/server/catalog/{cid}/{model_glb}"
        if model_glb and (capture_dir / model_glb).exists()
        else None
    )

    status = entry.get("model3dStatus")
    if not status:
        if entry["modelGlbUrl"]:
            status = "ready"
        elif entry["previewGlbUrl"]:
            status = "preview_ready"
        else:
            status = "none"
    entry["model3dStatus"] = status
    entry["confirmed"] = bool(entry.get("confirmed", False))

    entry["captureMode"] = entry.get("captureMode", "rotate")
    entry["inspectionProfile"] = entry.get("inspectionProfile", "general")
    entry["analysis"] = entry.get("analysis")
    return entry


@app.get("/api/catalog")
def get_catalog() -> JSONResponse:
    enriched = [_enrich_entry(item) for item in _load_index()]
    return JSONResponse({"items": enriched, "scanners": len(hub.scanners), "viewers": len(hub.viewers)})


@app.get("/api/barcode/lookup")
async def barcode_lookup(
    code: str = Query(..., min_length=1, max_length=512),
    format: str = Query(default="unknown", max_length=40),
) -> JSONResponse:
    items = _load_index()
    result = await asyncio.to_thread(
        lookup_barcode_deterministic,
        code,
        format,
        items,
        BARCODE_CACHE_FILE,
    )
    return JSONResponse(result)


@app.post("/api/captures")
async def save_capture(payload: CapturePayload) -> JSONResponse:
    name = payload.name.strip()
    if not name:
        raise HTTPException(status_code=400, detail="Object name is required")

    capture_id = _make_capture_id(name)
    capture_dir = CATALOG_DIR / capture_id
    capture_dir.mkdir(parents=True, exist_ok=True)

    saved_files: list[str] = []
    for idx, data_url in enumerate(payload.frames[:12]):
        if "," not in data_url:
            continue
        _, b64 = data_url.split(",", 1)
        try:
            raw_bytes = base64.b64decode(b64)
        except Exception:
            continue
        filename = f"frame_{idx:02d}.jpg"
        (capture_dir / filename).write_bytes(raw_bytes)
        saved_files.append(filename)

    norm_mode = _normalize_capture_mode(payload.captureMode)
    norm_profile = _normalize_inspection_profile(payload.inspectionProfile)

    preview_glb_file: str | None = None
    model_3d_status = "none"
    sharpest_frame_name: str | None = saved_files[0] if saved_files else None
    if saved_files:
        try:
            best_frames = await asyncio.to_thread(select_sharpest_frames, capture_dir, saved_files, 1)
            best_frame = best_frames[0] if best_frames else (capture_dir / saved_files[0])
            sharpest_frame_name = best_frame.name
            await asyncio.to_thread(
                build_relief_glb,
                best_frame,
                capture_dir / "preview_relief.glb",
                None,
                64,
                0.24,
                norm_profile,
            )
            preview_glb_file = "preview_relief.glb"
            model_3d_status = "preview_ready"
        except Exception as exc:
            logger.warning("Preview relief generation failed for %s: %s", capture_id, exc)

    entry = {
        "id": capture_id,
        "name": name,
        "rawLabel": payload.rawLabel,
        "modelId": _normalize_model_id(payload.modelId),
        "captureMode": norm_mode,
        "inspectionProfile": norm_profile,
        "capturePercent": payload.capturePercent,
        "lat": payload.lat,
        "lng": payload.lng,
        "barcode": (payload.barcode or "").strip() or None,
        "barcodeFormat": (payload.barcodeFormat or "").strip() or None,
        "productInfo": payload.productInfo,
        "frameCount": len(saved_files),
        "frames": saved_files,
        "sharpestFrame": sharpest_frame_name,
        "crops": [],
        "overlayFile": None,
        "videoFile": None,
        "analysis": None,
        "previewGlbFile": preview_glb_file,
        "modelGlbFile": None,
        "model3dStatus": model_3d_status,
        "confirmed": False,
        "createdAt": int(time.time()),
    }
    async with _index_lock:
        items = _load_index()
        items.append(entry)
        _save_index(items)

    enriched = _enrich_entry(entry)
    await hub.broadcast(hub.viewers, {"type": "capture_saved", "entry": enriched})
    return JSONResponse({"ok": True, "entry": enriched})


@app.post("/api/captures/video")
async def save_video_capture(
    video: UploadFile = File(...),
    name: str = Form(...),
    rawLabel: str = Form("scanned-object"),
    modelId: str | None = Form(None),
    captureMode: str = Form("rotate"),
    inspectionProfile: str = Form("general"),
    capturePercent: int = Form(100),
    lat: float | None = Form(None),
    lng: float | None = Form(None),
    barcode: str | None = Form(None),
    barcodeFormat: str | None = Form(None),
    productInfo: str | None = Form(None),
    mask: UploadFile | None = File(None),
) -> JSONResponse:
    clean_name = name.strip()
    if not clean_name:
        raise HTTPException(status_code=400, detail="Object name is required")

    video_bytes = await video.read()
    if not video_bytes:
        raise HTTPException(status_code=400, detail="Video file is empty")

    mask_bytes: bytes | None = None
    if mask is not None:
        raw_mask = await mask.read()
        if raw_mask:
            mask_bytes = raw_mask

    norm_mode = _normalize_capture_mode(captureMode)
    norm_profile = _normalize_inspection_profile(inspectionProfile)

    filename_hint = (video.filename or "").lower()
    content_type_hint = (video.content_type or "").lower()
    video_file = "capture.mp4" if ("mp4" in filename_hint or "mp4" in content_type_hint) else "capture.webm"

    capture_id = _make_capture_id(clean_name)
    capture_dir = CATALOG_DIR / capture_id
    capture_dir.mkdir(parents=True, exist_ok=True)
    video_path = capture_dir / video_file
    video_path.write_bytes(video_bytes)
    if mask_bytes is not None:
        (capture_dir / "roi_mask.png").write_bytes(mask_bytes)

    try:
        result = await asyncio.to_thread(
            extract_keyframes_and_analyze,
            video_path,
            capture_dir,
            norm_mode,
            norm_profile,
            mask_bytes,
        )
    except Exception as exc:
        shutil.rmtree(capture_dir, ignore_errors=True)
        raise HTTPException(status_code=422, detail=f"Video processing failed: {exc}") from exc

    frames: list[str] = result["frames"]
    effective_mask: bytes | None = result.get("autoMaskBytes") or mask_bytes
    if effective_mask is not None and mask_bytes is None:
        (capture_dir / "roi_mask.png").write_bytes(effective_mask)

    preview_glb_file: str | None = None
    model_3d_status = "none"
    sharpest_frame_name: str | None = None
    if frames:
        sharpest_name = result.get("sharpestFrame") or frames[0]
        sharpest_path = capture_dir / sharpest_name
        if not sharpest_path.is_file():
            sharpest_path = capture_dir / frames[0]
        sharpest_frame_name = sharpest_path.name
        try:
            await asyncio.to_thread(
                build_relief_glb,
                sharpest_path,
                capture_dir / "preview_relief.glb",
                effective_mask,
                64,
                0.24,
                norm_profile,
            )
            preview_glb_file = "preview_relief.glb"
            model_3d_status = "preview_ready"
        except Exception as exc:
            logger.warning("Preview relief generation failed for %s: %s", capture_id, exc)

    parsed_product_info: dict[str, Any] | None = None
    if productInfo:
        try:
            loaded = json.loads(productInfo)
            if isinstance(loaded, dict):
                parsed_product_info = loaded
        except Exception:
            parsed_product_info = None

    entry = {
        "id": capture_id,
        "name": clean_name,
        "rawLabel": rawLabel,
        "modelId": _normalize_model_id(modelId),
        "captureMode": norm_mode,
        "inspectionProfile": norm_profile,
        "capturePercent": capturePercent,
        "lat": lat,
        "lng": lng,
        "barcode": (barcode or "").strip() or None,
        "barcodeFormat": (barcodeFormat or "").strip() or None,
        "productInfo": parsed_product_info,
        "frameCount": len(frames),
        "frames": frames,
        "sharpestFrame": sharpest_frame_name,
        "vlmFrames": result.get("vlmFrames", []),
        "crops": result["crops"],
        "overlayFile": result["overlayFile"],
        "videoFile": video_file,
        "analysis": result["analysis"],
        "totalCandidates": result["totalCandidates"],
        "sharpCount": result["sharpCount"],
        "previewGlbFile": preview_glb_file,
        "modelGlbFile": None,
        "model3dStatus": model_3d_status,
        "confirmed": False,
        "createdAt": int(time.time()),
    }
    async with _index_lock:
        items = _load_index()
        items.append(entry)
        _save_index(items)

    enriched = _enrich_entry(entry)
    await hub.broadcast(hub.viewers, {"type": "capture_saved", "entry": enriched})
    return JSONResponse({"ok": True, "entry": enriched})


@app.post("/api/captures/{capture_id}/confirm")
async def confirm_capture(capture_id: str) -> JSONResponse:
    async with _index_lock:
        items = _load_index()
        target = next((item for item in items if item.get("id") == capture_id), None)
        if target is None:
            raise HTTPException(status_code=404, detail=f"Capture not found: {capture_id}")
        target["confirmed"] = True
        _save_index(items)
        enriched = _enrich_entry(target)

    await hub.broadcast(hub.viewers, {"type": "capture_updated", "entry": enriched})
    return JSONResponse({"ok": True, "entry": enriched})


async def _run_3d_build_job(capture_id: str, entry_snapshot: dict[str, Any]) -> None:
    capture_dir = CATALOG_DIR / capture_id
    try:
        upgrade = await asyncio.to_thread(run_async_3d_upgrade, capture_dir, entry_snapshot)
        glb_file = str(upgrade.get("glbFile") or "model_3d.glb")
        async with _index_lock:
            items = _load_index()
            target = next((item for item in items if item.get("id") == capture_id), None)
            if target is None:
                return
            target["modelGlbFile"] = glb_file
            target["model3dStatus"] = "ready"
            target.pop("model3dError", None)
            _save_index(items)
            enriched = _enrich_entry(target)

        await hub.broadcast(
            hub.scanners | hub.viewers,
            {
                "type": "model_status",
                "captureId": capture_id,
                "status": "ready",
                "entry": enriched,
            },
        )
    except Exception as exc:
        logger.exception("3D upgrade failed for %s", capture_id)
        enriched_err: dict[str, Any] | None = None
        async with _index_lock:
            items = _load_index()
            target = next((item for item in items if item.get("id") == capture_id), None)
            if target is not None:
                target["model3dStatus"] = "failed"
                target["model3dError"] = str(exc)
                _save_index(items)
                enriched_err = _enrich_entry(target)

        payload: dict[str, Any] = {
            "type": "model_status",
            "captureId": capture_id,
            "status": "failed",
            "error": str(exc),
        }
        if enriched_err is not None:
            payload["entry"] = enriched_err
        await hub.broadcast(hub.scanners | hub.viewers, payload)
    finally:
        _active_build_tasks.pop(capture_id, None)


@app.post("/api/captures/{capture_id}/build-3d")
async def build_capture_3d(capture_id: str) -> JSONResponse:
    capture_dir = CATALOG_DIR / capture_id
    async with _index_lock:
        items = _load_index()
        target = next((item for item in items if item.get("id") == capture_id), None)
        if target is None:
            raise HTTPException(status_code=404, detail=f"Capture not found: {capture_id}")
        if not capture_dir.is_dir():
            raise HTTPException(status_code=404, detail=f"Capture directory missing: {capture_id}")

        existing_task = _active_build_tasks.get(capture_id)
        if existing_task is not None and not existing_task.done():
            enriched = _enrich_entry(target)
            return JSONResponse({"ok": True, "status": "building", "entry": enriched})

        target["model3dStatus"] = "building"
        target.pop("model3dError", None)
        _save_index(items)
        entry_snapshot = dict(target)
        enriched = _enrich_entry(target)

    await hub.broadcast(
        hub.scanners | hub.viewers,
        {
            "type": "model_status",
            "captureId": capture_id,
            "status": "building",
            "entry": enriched,
        },
    )
    task = asyncio.create_task(_run_3d_build_job(capture_id, entry_snapshot))
    _active_build_tasks[capture_id] = task
    return JSONResponse({"ok": True, "status": "building", "entry": enriched})


app.mount("/", StaticFiles(directory=str(ROOT_DIR), html=True), name="static")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8080, log_level="info")
