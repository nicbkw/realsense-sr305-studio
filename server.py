#!/usr/bin/env python3
"""
Local FastAPI MJPEG web server for the Intel RealSense SR305 (USB 3.0).
Run via: ./start_server.sh  ->  http://localhost:8770
"""

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse, Response, StreamingResponse
from pydantic import BaseModel

from camera import COLORMAPS, RealSenseSR305
from scanner import ScanAccumulator

BASE_DIR = Path(__file__).resolve().parent
cam = RealSenseSR305()
scanner = ScanAccumulator(voxel_mm=2.5)


@asynccontextmanager
async def lifespan(app: FastAPI):
    cam.start()
    try:
        yield
    finally:
        cam.stop()


app = FastAPI(title="Intel RealSense SR305 Live Viewer", lifespan=lifespan)


class SettingsReq(BaseModel):
    colormap: Optional[str] = None
    min_mm: Optional[float] = None
    max_mm: Optional[float] = None
    mirror: Optional[bool] = None


class CaptureScanReq(BaseModel):
    color: str = "rgb"
    stride: int = 2
    hint_deg: float = 0.0
    use_icp: bool = True


class ClearScanReq(BaseModel):
    voxel_mm: Optional[float] = None


@app.get("/", response_class=HTMLResponse)
def index():
    return FileResponse(BASE_DIR / "index.html")


@app.get("/api/status")
def api_status():
    return cam.get_status()


@app.post("/api/settings")
def api_settings(req: SettingsReq):
    if req.colormap in COLORMAPS:
        cam.colormap = req.colormap
    if req.min_mm is not None:
        cam.min_mm = max(50.0, min(3000.0, float(req.min_mm)))
    if req.max_mm is not None:
        cam.max_mm = max(cam.min_mm + 50.0, min(5000.0, float(req.max_mm)))
    if req.mirror is not None:
        cam.mirror = bool(req.mirror)
    return cam.get_status()


@app.get("/api/depth_at")
def api_depth_at(x: int = Query(320), y: int = Query(240)):
    mm = cam.get_depth_at(x, y)
    return {"x": x, "y": y, "mm": mm, "cm": round(mm / 10.0, 1) if mm > 0 else 0.0}


def _mjpeg_gen(getter):
    seq = 0
    while True:
        frame, seq = getter(last_seq=seq, timeout=2.0)
        if not frame:
            continue
        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n"
            b"Content-Length: " + str(len(frame)).encode("ascii") + b"\r\n\r\n"
            + frame + b"\r\n"
        )


@app.get("/stream/rgb.mjpg")
def stream_rgb():
    return StreamingResponse(
        _mjpeg_gen(cam.get_rgb_frame),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store"},
    )


@app.get("/stream/depth.mjpg")
def stream_depth():
    return StreamingResponse(
        _mjpeg_gen(cam.get_depth_frame),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store"},
    )


@app.get("/snapshot/rgb.jpg")
def snapshot_rgb():
    frame, _ = cam.get_rgb_frame(last_seq=0, timeout=2.0)
    if not frame:
        raise HTTPException(503, "No RGB frame available yet")
    return Response(content=frame, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@app.get("/snapshot/depth.jpg")
def snapshot_depth():
    frame, _ = cam.get_depth_frame(last_seq=0, timeout=2.0)
    if not frame:
        raise HTTPException(503, "No Depth frame available yet")
    return Response(content=frame, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@app.get("/api/pointcloud.bin")
def api_pointcloud(stride: int = Query(2, ge=1, le=6), color: str = Query("depth")):
    data = cam.get_pointcloud_binary(stride=stride, color_mode=color)
    return Response(content=data, media_type="application/octet-stream", headers={"Cache-Control": "no-store"})


@app.get("/snapshot/pointcloud.ply")
def snapshot_ply(stride: int = Query(1, ge=1, le=4), color: str = Query("depth")):
    data = cam.export_ply(stride=stride, color_mode=color)
    return Response(
        content=data,
        media_type="application/octet-stream",
        headers={
            "Cache-Control": "no-store",
            "Content-Disposition": 'attachment; filename="sr305_pointcloud.ply"',
        },
    )


# ---------- Multi-View 3D Scan Builder Endpoints ----------

@app.get("/api/scan/status")
def api_scan_status():
    return scanner.get_status()


@app.post("/api/scan/capture")
def api_scan_capture(req: CaptureScanReq):
    xyz, colors = cam._compute_pointcloud_arrays(stride=req.stride, color_mode=req.color)
    ok, msg, st = scanner.add_view(xyz, colors, hint_deg=req.hint_deg, use_icp=req.use_icp)
    return {"ok": ok, "message": msg, "scan": st}


@app.post("/api/scan/undo")
def api_scan_undo():
    ok, msg, st = scanner.undo()
    return {"ok": ok, "message": msg, "scan": st}


@app.post("/api/scan/clear")
def api_scan_clear(req: ClearScanReq):
    st = scanner.clear(voxel_mm=req.voxel_mm)
    return {"ok": True, "scan": st}


@app.get("/api/scan/points.bin")
def api_scan_points():
    return Response(
        content=scanner.get_binary(),
        media_type="application/octet-stream",
        headers={"Cache-Control": "no-store"},
    )


@app.get("/snapshot/scan.ply")
def snapshot_scan_ply():
    data = scanner.export_ply()
    return Response(
        content=data,
        media_type="application/octet-stream",
        headers={
            "Cache-Control": "no-store",
            "Content-Disposition": 'attachment; filename="sr305_3d_scan.ply"',
        },
    )
