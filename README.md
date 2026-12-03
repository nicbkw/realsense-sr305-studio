# Intel RealSense SR305 Live Viewer & 3D Scan Studio

Local web server for the **Intel RealSense Depth Camera SR305** (`0x8086:0x0b48`) using **pure userspace `libusb` / `pyusb` UVC 1.1 bulk streaming** — no kernel `uvcvideo` driver and no `librealsense` C++ build required.

## Why?

- Intel removed SR300/SR305 support from `librealsense` `>= 2.55`.
- Linux VMs such as ChromeOS Crostini often lack the `uvcvideo` kernel module, yet pass raw USB 3.0 devices through cleanly at `/dev/bus/usb/...`.
- Both the SR305's RGB (`EP 0x83`) and Depth (`EP 0x82`) interfaces are standard **USB 3.0 bulk UVC 1.1 endpoints**, delivering atomic `614,544`-byte (`144`-byte header + `640×480×2` pixel payload) frames at 30 fps directly via `libusb-1.0`.

## Features

- **Live Side-by-Side MJPEG Streams (`640×480`):**
  - RGB colour (`YUY2`, `EP 0x83`) + 16-bit depth (`INVZ` `Z16`, `0.125 mm/LSB`, `EP 0x82`).
  - Interactive hover/click distance probe on the depth map (live mm / cm readout).
  - Live colormap switching (`Turbo`, `Inferno`, `Jet`, `Grayscale`), Near/Far depth clipping sliders (`100–3000 mm`), Mirror toggle, and JPEG snapshot downloads.
- **Interactive 3D WebGL Point Cloud Viewer:**
  - Zero-dependency pure WebGL viewer with orbit, pan, zoom, RGB or depth colouring, Freeze 3D, Auto-Spin, and full-resolution binary `.ply` export.
- **Multi-View 3D Scan Builder (ICP Fusion):**
  - Capture multiple viewpoints manually (`+ Capture View`) or continuously (`Auto-Scan`) as you move around an object (or rotate it on a turntable with `+15°` / `+30°` hints).
  - Aligns frames via two-stage **Trimmed ICP** (`scipy.spatial.cKDTree` + Kabsch SVD) and fuses them into a running-average voxel grid (`2.0–4.0 mm`), with **Undo Last**, **Clear**, and **Save Fused Scan `.ply`** for MeshLab, CloudCompare, or Blender.

## Quick Start

Requires Python 3.10+ and `libusb-1.0` (`sudo apt install libusb-1.0-0` on Debian/Ubuntu, `brew install libusb` on macOS).

```bash
git clone https://github.com/nicbkw/realsense-sr305-studio.git
cd realsense-sr305-studio
./start_server.sh
```

Then open **`http://localhost:8770`** in your browser.

## License

Released under the [MIT License](LICENSE).
