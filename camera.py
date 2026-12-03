"""
Userspace libusb UVC 1.1 driver for the Intel RealSense Depth Camera SR305
(VID 0x8086, PID 0x0b48). Streams 640x480 RGB (YUY2, EP 0x83) and 640x480
16-bit Depth (INVZ Z16, EP 0x82) concurrently without requiring kernel uvcvideo.
"""

import io
import struct
import threading
import time
import numpy as np
from PIL import Image
import usb.core
import usb.util

VENDOR_ID = 0x8086
PRODUCT_ID = 0x0B48

WIDTH = 640
HEIGHT = 480
FRAME_BYTES = WIDTH * HEIGHT * 2  # 614400 bytes for both YUY2 and Z16
DEPTH_SCALE_MM = 0.125            # SR300/SR305 depth unit: 0.125 mm per LSB


def _build_lut(stops):
    """Build a 256x3 uint8 RGB lookup table by linearly interpolating color stops."""
    xs = np.linspace(0.0, 1.0, 256)
    pos = np.array([s[0] for s in stops], dtype=np.float32)
    lut = np.zeros((256, 3), dtype=np.uint8)
    for ch in range(3):
        vals = np.array([s[1][ch] for s in stops], dtype=np.float32)
        lut[:, ch] = np.clip(np.interp(xs, pos, vals), 0, 255).astype(np.uint8)
    return lut


COLORMAPS = {
    # Near = bright/warm, Far = deep blue/violet (classic depth visualization)
    "turbo": _build_lut([
        (0.00, (122, 4, 3)),
        (0.15, (217, 56, 7)),
        (0.32, (251, 149, 43)),
        (0.50, (164, 252, 60)),
        (0.68, (24, 214, 203)),
        (0.85, (62, 130, 248)),
        (1.00, (48, 18, 59)),
    ]),
    "inferno": _build_lut([
        (0.00, (252, 255, 164)),
        (0.25, (251, 154, 6)),
        (0.50, (207, 68, 70)),
        (0.75, (120, 28, 109)),
        (1.00, (16, 10, 36)),
    ]),
    "jet": _build_lut([
        (0.00, (180, 0, 0)),
        (0.20, (255, 60, 0)),
        (0.45, (255, 240, 0)),
        (0.68, (0, 220, 160)),
        (0.85, (0, 100, 255)),
        (1.00, (0, 0, 130)),
    ]),
    "gray": _build_lut([
        (0.00, (250, 250, 250)),
        (1.00, (35, 35, 35)),
    ]),
}


def yuy2_to_rgb(raw: bytes, width: int = WIDTH, height: int = HEIGHT) -> np.ndarray:
    """Fast vectorized YUY2 -> RGB888 conversion."""
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(height, width // 2, 4)
    y0 = arr[:, :, 0].astype(np.float32)
    u = arr[:, :, 1].astype(np.float32) - 128.0
    y1 = arr[:, :, 2].astype(np.float32)
    v = arr[:, :, 3].astype(np.float32) - 128.0

    r_off = 1.402 * v
    g_off = -0.344136 * u - 0.714136 * v
    b_off = 1.772 * u

    rgb = np.empty((height, width, 3), dtype=np.uint8)
    rgb[:, 0::2, 0] = np.clip(y0 + r_off, 0, 255)
    rgb[:, 0::2, 1] = np.clip(y0 + g_off, 0, 255)
    rgb[:, 0::2, 2] = np.clip(y0 + b_off, 0, 255)
    rgb[:, 1::2, 0] = np.clip(y1 + r_off, 0, 255)
    rgb[:, 1::2, 1] = np.clip(y1 + g_off, 0, 255)
    rgb[:, 1::2, 2] = np.clip(y1 + b_off, 0, 255)
    return rgb


def depth_to_rgb(
    depth_u16: np.ndarray,
    colormap: str = "turbo",
    min_mm: float = 200.0,
    max_mm: float = 1500.0,
) -> np.ndarray:
    """Colorize 16-bit SR305 depth frame (0.125 mm/LSB) with dark invalid pixels."""
    lut = COLORMAPS.get(colormap, COLORMAPS["turbo"])
    mm = depth_u16.astype(np.float32) * DEPTH_SCALE_MM
    span = max(10.0, float(max_mm) - float(min_mm))
    norm = np.clip((mm - float(min_mm)) / span, 0.0, 1.0)
    idx = (norm * 255.0).astype(np.uint8)
    rgb = lut[idx]
    # Render zero/invalid depth pixels as clean dark charcoal
    rgb[depth_u16 == 0] = (17, 22, 31)
    return rgb


def encode_jpeg(rgb_arr: np.ndarray, quality: int = 80) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb_arr, mode="RGB").save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


class RealSenseSR305:
    def __init__(self):
        self.dev = None
        self.connected = False
        self.product = "Intel RealSense SR305"
        self.last_error = ""

        # Live settings
        self.colormap = "turbo"
        self.min_mm = 200.0
        self.max_mm = 1500.0
        self.mirror = False
        self.jpeg_quality = 80

        # Latest frames & telemetry
        self._lock = threading.RLock()
        self._rgb_jpeg = b""
        self._rgb_arr = None
        self._depth_jpeg = b""
        self._depth_u16 = None
        self._rgb_seq = 0
        self._depth_seq = 0
        self._rgb_cond = threading.Condition(self._lock)
        self._depth_cond = threading.Condition(self._lock)

        # Approximate SR305 640x480 pinhole intrinsics & RGB-to-depth baseline
        self.fx = 475.0
        self.fy = 475.0
        self.cx = WIDTH / 2.0
        self.cy = HEIGHT / 2.0
        self.rgb_baseline_mm = 25.7  # Horizontal offset between SR305 depth and RGB lenses

        self.rgb_fps = 0.0
        self.depth_fps = 0.0
        self.valid_pct = 0.0
        self.center_mm = 0.0
        self.min_scene_mm = 0.0
        self.max_scene_mm = 0.0

        self._stop = threading.Event()
        self._threads = []

    def start(self):
        self._stop.clear()
        t = threading.Thread(target=self._manager_loop, daemon=True)
        t.start()
        self._threads.append(t)

    def stop(self):
        self._stop.set()
        self._close_device()

    def _uvc_start(self, dev, intf: int, fmt_idx: int, frame_idx: int, interval: int = 333333):
        probe = bytearray(34)
        struct.pack_into("<HBBI", probe, 0, 0x0001, fmt_idx, frame_idx, interval)
        dev.ctrl_transfer(0x21, 0x01, 0x0100, intf, probe, timeout=2000)
        res = bytes(dev.ctrl_transfer(0xA1, 0x81, 0x0100, intf, 34, timeout=2000))
        _, _, _, _, _, _, _, _, _, max_frame, max_payload = struct.unpack_from("<HBBIHHHHHII", res, 0)
        dev.ctrl_transfer(0x21, 0x01, 0x0200, intf, res, timeout=2000)
        return max_frame, max_payload

    def _open_device(self):
        dev = usb.core.find(idVendor=VENDOR_ID, idProduct=PRODUCT_ID)
        if dev is None:
            self.connected = False
            self.last_error = "SR305 not found on USB (0x8086:0x0b48)"
            return None

        try:
            self.product = dev.product or self.product
        except Exception:
            pass

        for intf in (0, 1, 2, 3):
            try:
                if dev.is_kernel_driver_active(intf):
                    dev.detach_kernel_driver(intf)
            except Exception:
                pass
            try:
                usb.util.claim_interface(dev, intf)
            except Exception:
                pass

        # Interface 1: RGB YUY2 640x480 @ 30fps (fmt=1, frame=5, EP 0x83)
        mf_rgb, mp_rgb = self._uvc_start(dev, 1, 1, 5, 333333)
        # Interface 3: Depth INVZ Z16 640x480 @ 30fps (fmt=2, frame=1, EP 0x82)
        mf_dep, mp_dep = self._uvc_start(dev, 3, 2, 1, 333333)

        self.dev = dev
        self.connected = True
        self.last_error = ""
        return (mf_rgb, mp_rgb, mf_dep, mp_dep)

    def _close_device(self):
        self.connected = False
        dev = self.dev
        self.dev = None
        if dev is not None:
            for intf in (0, 1, 2, 3):
                try:
                    usb.util.release_interface(dev, intf)
                except Exception:
                    pass
            try:
                usb.util.dispose_resources(dev)
            except Exception:
                pass

    def _manager_loop(self):
        while not self._stop.is_set():
            try:
                info = self._open_device()
            except Exception as exc:
                self.connected = False
                self.last_error = str(exc)
                self._close_device()
                time.sleep(1.5)
                continue

            if info is None:
                time.sleep(1.5)
                continue

            mf_rgb, mp_rgb, mf_dep, mp_dep = info
            session_err = threading.Event()

            t_rgb = threading.Thread(
                target=self._rgb_loop,
                args=(self.dev, mf_rgb, mp_rgb, session_err),
                daemon=True,
            )
            t_dep = threading.Thread(
                target=self._depth_loop,
                args=(self.dev, mf_dep, mp_dep, session_err),
                daemon=True,
            )
            t_rgb.start()
            t_dep.start()

            while not self._stop.is_set() and not session_err.is_set():
                time.sleep(0.3)

            session_err.set()
            t_rgb.join(timeout=2.0)
            t_dep.join(timeout=2.0)
            self._close_device()
            if not self._stop.is_set():
                time.sleep(1.0)

    def _rgb_loop(self, dev, max_frame: int, max_payload: int, session_err: threading.Event):
        read_sz = max(max_payload, FRAME_BYTES + 256)
        count = 0
        t0 = time.time()
        timeouts = 0
        while not self._stop.is_set() and not session_err.is_set():
            try:
                pkt = bytes(dev.read(0x83, read_sz, timeout=1500))
                timeouts = 0
            except usb.core.USBTimeoutError:
                timeouts += 1
                if timeouts >= 5:
                    self.last_error = "RGB USB read timeout"
                    session_err.set()
                    break
                continue
            except Exception as exc:
                self.last_error = f"RGB USB error: {exc}"
                session_err.set()
                break

            if len(pkt) < 12:
                continue
            hlen = pkt[0]
            if hlen < 2 or len(pkt) - hlen < FRAME_BYTES:
                continue

            raw = pkt[hlen : hlen + FRAME_BYTES]
            rgb = yuy2_to_rgb(raw, WIDTH, HEIGHT)
            if self.mirror:
                rgb = np.ascontiguousarray(rgb[:, ::-1, :])
            jpg = encode_jpeg(rgb, quality=self.jpeg_quality)

            count += 1
            now = time.time()
            if now - t0 >= 1.0:
                self.rgb_fps = round(count / (now - t0), 1)
                count = 0
                t0 = now

            with self._rgb_cond:
                self._rgb_arr = rgb
                self._rgb_jpeg = jpg
                self._rgb_seq += 1
                self._rgb_cond.notify_all()

    def _depth_loop(self, dev, max_frame: int, max_payload: int, session_err: threading.Event):
        read_sz = max(max_payload, FRAME_BYTES + 256)
        count = 0
        t0 = time.time()
        timeouts = 0
        while not self._stop.is_set() and not session_err.is_set():
            try:
                pkt = bytes(dev.read(0x82, read_sz, timeout=1500))
                timeouts = 0
            except usb.core.USBTimeoutError:
                timeouts += 1
                if timeouts >= 5:
                    self.last_error = "Depth USB read timeout"
                    session_err.set()
                    break
                continue
            except Exception as exc:
                self.last_error = f"Depth USB error: {exc}"
                session_err.set()
                break

            if len(pkt) < 12:
                continue
            hlen = pkt[0]
            if hlen < 2 or len(pkt) - hlen < FRAME_BYTES:
                continue

            raw = pkt[hlen : hlen + FRAME_BYTES]
            dep = np.frombuffer(raw, dtype=np.uint16).reshape(HEIGHT, WIDTH).copy()
            if self.mirror:
                dep = np.ascontiguousarray(dep[:, ::-1])

            # Stats
            nz = dep[dep > 0]
            valid_pct = round(100.0 * nz.size / dep.size, 1)
            center_patch = dep[HEIGHT // 2 - 3 : HEIGHT // 2 + 4, WIDTH // 2 - 3 : WIDTH // 2 + 4]
            c_nz = center_patch[center_patch > 0]
            center_mm = round(float(np.median(c_nz)) * DEPTH_SCALE_MM, 1) if c_nz.size else 0.0
            min_s = round(float(np.percentile(nz, 5)) * DEPTH_SCALE_MM, 0) if nz.size else 0.0
            max_s = round(float(np.percentile(nz, 95)) * DEPTH_SCALE_MM, 0) if nz.size else 0.0

            rgb = depth_to_rgb(dep, colormap=self.colormap, min_mm=self.min_mm, max_mm=self.max_mm)
            jpg = encode_jpeg(rgb, quality=self.jpeg_quality)

            count += 1
            now = time.time()
            if now - t0 >= 1.0:
                self.depth_fps = round(count / (now - t0), 1)
                count = 0
                t0 = now

            with self._depth_cond:
                self._depth_u16 = dep
                self._depth_jpeg = jpg
                self._depth_seq += 1
                self.valid_pct = valid_pct
                self.center_mm = center_mm
                self.min_scene_mm = min_s
                self.max_scene_mm = max_s
                self._depth_cond.notify_all()

    def get_rgb_frame(self, last_seq: int = 0, timeout: float = 2.0):
        with self._rgb_cond:
            if self._rgb_seq == last_seq:
                self._rgb_cond.wait(timeout=timeout)
            return self._rgb_jpeg, self._rgb_seq

    def get_depth_frame(self, last_seq: int = 0, timeout: float = 2.0):
        with self._depth_cond:
            if self._depth_seq == last_seq:
                self._depth_cond.wait(timeout=timeout)
            return self._depth_jpeg, self._depth_seq

    def get_depth_at(self, x: int, y: int) -> float:
        with self._lock:
            if self._depth_u16 is None:
                return 0.0
            x = max(0, min(WIDTH - 1, int(x)))
            y = max(0, min(HEIGHT - 1, int(y)))
            patch = self._depth_u16[max(0, y - 2) : min(HEIGHT, y + 3), max(0, x - 2) : min(WIDTH, x + 3)]
            nz = patch[patch > 0]
            if nz.size == 0:
                return 0.0
            return round(float(np.median(nz)) * DEPTH_SCALE_MM, 1)

    def _compute_pointcloud_arrays(self, stride: int = 2, color_mode: str = "depth"):
        stride = max(1, min(6, int(stride)))
        with self._lock:
            if self._depth_u16 is None:
                return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.uint8)
            dep = self._depth_u16[::stride, ::stride].copy()
            rgb_full = self._rgb_arr.copy() if (color_mode == "rgb" and self._rgb_arr is not None) else None
            cmap = self.colormap
            min_mm = float(self.min_mm)
            max_mm = float(self.max_mm)
            mirror = bool(self.mirror)

        h, w = dep.shape
        z_mm = dep.astype(np.float32) * DEPTH_SCALE_MM
        valid = (dep > 0) & (z_mm >= min_mm) & (z_mm <= max_mm)
        ys, xs = np.nonzero(valid)
        if xs.size == 0:
            return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.uint8)

        u = xs.astype(np.float32) * stride
        v = ys.astype(np.float32) * stride
        z_m = z_mm[ys, xs] * 0.001
        x_m = (u - self.cx) * z_m / self.fx
        y_m = -(v - self.cy) * z_m / self.fy  # Y-up for 3D viewer

        xyz = np.column_stack((x_m, y_m, z_m)).astype(np.float32)

        if color_mode == "rgb" and rgb_full is not None:
            # Approximate extrinsic projection from depth camera to RGB camera
            shift_m = (-self.rgb_baseline_mm if mirror else self.rgb_baseline_mm) * 0.001
            # RGB sensor has slightly wider FOV (~68 deg -> fx_rgb ~ 615 at 640x480)
            fx_rgb, fy_rgb = 615.0, 615.0
            u_rgb = np.round(((x_m + shift_m) * fx_rgb / np.maximum(z_m, 0.05)) + self.cx).astype(np.int32)
            v_rgb = np.round(((-y_m) * fy_rgb / np.maximum(z_m, 0.05)) + self.cy).astype(np.int32)
            in_bounds = (u_rgb >= 0) & (u_rgb < WIDTH) & (v_rgb >= 0) & (v_rgb < HEIGHT)
            colors = np.full((xs.size, 3), 90, dtype=np.uint8)
            colors[in_bounds] = rgb_full[v_rgb[in_bounds], u_rgb[in_bounds]]
        else:
            lut = COLORMAPS.get(cmap, COLORMAPS["turbo"])
            span = max(10.0, max_mm - min_mm)
            norm = np.clip((z_mm[ys, xs] - min_mm) / span, 0.0, 1.0)
            colors = lut[(norm * 255.0).astype(np.uint8)]

        return xyz, colors

    def get_pointcloud_binary(self, stride: int = 2, color_mode: str = "depth") -> bytes:
        """Pack point cloud as [uint32 count][float32 x,y,z * N][uint8 r,g,b * N]."""
        xyz, colors = self._compute_pointcloud_arrays(stride=stride, color_mode=color_mode)
        n = int(xyz.shape[0])
        return struct.pack("<I", n) + xyz.tobytes() + colors.tobytes()

    def export_ply(self, stride: int = 1, color_mode: str = "depth") -> bytes:
        """Export current 3D point cloud as binary little-endian PLY (MeshLab/Blender/CloudCompare)."""
        xyz, colors = self._compute_pointcloud_arrays(stride=stride, color_mode=color_mode)
        n = int(xyz.shape[0])
        header = (
            "ply\n"
            "format binary_little_endian 1.0\n"
            "comment Generated by Intel RealSense SR305 Live Viewer\n"
            f"element vertex {n}\n"
            "property float x\n"
            "property float y\n"
            "property float z\n"
            "property uchar red\n"
            "property uchar green\n"
            "property uchar blue\n"
            "end_header\n"
        ).encode("ascii")
        if n == 0:
            return header
        rec_dtype = np.dtype([
            ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
            ("r", "u1"), ("g", "u1"), ("b", "u1"),
        ])
        verts = np.empty(n, dtype=rec_dtype)
        verts["x"] = xyz[:, 0]
        verts["y"] = xyz[:, 1]
        verts["z"] = xyz[:, 2]
        verts["r"] = colors[:, 0]
        verts["g"] = colors[:, 1]
        verts["b"] = colors[:, 2]
        return header + verts.tobytes()

    def get_status(self):
        return {
            "connected": self.connected,
            "product": self.product,
            "resolution": f"{WIDTH}x{HEIGHT}",
            "rgb_fps": self.rgb_fps,
            "depth_fps": self.depth_fps,
            "valid_pct": self.valid_pct,
            "center_mm": self.center_mm,
            "min_scene_mm": self.min_scene_mm,
            "max_scene_mm": self.max_scene_mm,
            "colormap": self.colormap,
            "min_mm": self.min_mm,
            "max_mm": self.max_mm,
            "mirror": self.mirror,
            "last_error": self.last_error,
        }
