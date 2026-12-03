"""
Multi-view 3D point cloud accumulator with Trimmed ICP registration
(cKDTree + Kabsch SVD) and running-average voxel grid fusion for the SR305.
"""

import struct
import threading
import numpy as np
from scipy.spatial import cKDTree


def _kabsch_rigid(src: np.ndarray, dst: np.ndarray):
    """Compute optimal rigid transform (R, t) minimizing ||(src @ R.T + t) - dst||^2."""
    c_src = src.mean(axis=0)
    c_dst = dst.mean(axis=0)
    p = src - c_src
    q = dst - c_dst
    H = p.T @ q
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    t = c_dst - (R @ c_src)
    return R.astype(np.float64), t.astype(np.float64)


def _rot_y(deg: float) -> np.ndarray:
    a = np.deg2rad(deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _voxel_downsample(xyz: np.ndarray, colors: np.ndarray, voxel_m: float):
    """Fast NumPy voxel-grid averaging for a single frame."""
    if xyz.shape[0] == 0:
        return xyz, colors
    keys = np.floor(xyz / voxel_m).astype(np.int64)
    # Pack 3x21-bit signed voxel indices into one int64 key
    off = 1 << 20
    packed = ((keys[:, 0] + off) << 42) | ((keys[:, 1] + off) << 21) | (keys[:, 2] + off)
    uniq, inv, counts = np.unique(packed, return_inverse=True, return_counts=True)
    n = uniq.shape[0]

    out_xyz = np.zeros((n, 3), dtype=np.float64)
    out_col = np.zeros((n, 3), dtype=np.float64)
    for k in range(3):
        out_xyz[:, k] = np.bincount(inv, weights=xyz[:, k], minlength=n) / counts
        out_col[:, k] = np.bincount(inv, weights=colors[:, k].astype(np.float64), minlength=n) / counts
    return out_xyz.astype(np.float32), np.clip(out_col, 0, 255).astype(np.uint8)


def _icp_align(
    src_xyz: np.ndarray,
    dst_xyz: np.ndarray,
    init_R: np.ndarray,
    init_t: np.ndarray,
    max_samples: int = 2400,
):
    """
    Two-stage Trimmed ICP (coarse -> fine) using scipy cKDTree + Kabsch SVD.
    Returns (R, t, rmse_mm, inlier_ratio).
    """
    # Uniformly subsample source for fast registration
    n_src = src_xyz.shape[0]
    if n_src > max_samples:
        step = max(1, n_src // max_samples)
        pts = src_xyz[::step][:max_samples].astype(np.float64)
    else:
        pts = src_xyz.astype(np.float64)

    # Cap target tree size for speed if accumulated scan grows large
    n_dst = dst_xyz.shape[0]
    if n_dst > 40000:
        step_d = max(1, n_dst // 40000)
        tree_pts = dst_xyz[::step_d].astype(np.float64)
    else:
        tree_pts = dst_xyz.astype(np.float64)

    tree = cKDTree(tree_pts)

    R = init_R.copy()
    t = init_t.copy()

    # Stage 1: Coarse (45 mm gate), Stage 2: Fine (16 mm gate)
    stages = [
        (14, 0.045, 0.78),
        (14, 0.016, 0.85),
    ]
    rmse = 999.0
    inlier_ratio = 0.0

    for max_iters, max_dist, trim_keep in stages:
        prev_rmse = 1e9
        for _ in range(max_iters):
            transformed = (pts @ R.T) + t
            dists, idxs = tree.query(transformed, k=1, workers=-1)
            mask = dists < max_dist
            n_in = int(mask.sum())
            inlier_ratio = n_in / max(1, pts.shape[0])
            if n_in < 60:
                return R, t, rmse * 1000.0, inlier_ratio

            # Trim worst tail of inliers for robustness to non-overlapping newly seen regions
            in_dists = dists[mask]
            cutoff = np.quantile(in_dists, trim_keep)
            use = mask & (dists <= max(cutoff, 0.002))
            if int(use.sum()) < 40:
                use = mask

            dR, dt = _kabsch_rigid(transformed[use], tree_pts[idxs[use]])
            R = dR @ R
            t = dR @ t + dt

            rmse = float(np.sqrt(np.mean(dists[use] ** 2)))
            if abs(prev_rmse - rmse) < 1e-5:
                break
            prev_rmse = rmse

    return R, t, rmse * 1000.0, inlier_ratio


class ScanAccumulator:
    """Thread-safe multi-view 3D model builder with voxel averaging & undo."""

    def __init__(self, voxel_mm: float = 2.5):
        self._lock = threading.RLock()
        self.voxel_mm = float(voxel_mm)
        self._reset_locked()

    def _reset_locked(self):
        # Voxel storage: packed_int64 -> [sum_x, sum_y, sum_z, sum_r, sum_g, sum_b, count]
        self._voxels = {}
        self._cached_xyz = np.empty((0, 3), dtype=np.float32)
        self._cached_col = np.empty((0, 3), dtype=np.uint8)
        self._last_R = np.eye(3, dtype=np.float64)
        self._last_t = np.zeros(3, dtype=np.float64)
        self._history = []  # Undo snapshots (last 12 captures)
        self.views = 0
        self.last_rmse_mm = 0.0
        self.last_inliers = 0.0
        self.last_message = "Scan empty — click '+ Capture View' or start Auto-Scan"

    def clear(self, voxel_mm: float = None):
        with self._lock:
            if voxel_mm is not None:
                self.voxel_mm = max(1.0, min(10.0, float(voxel_mm)))
            self._reset_locked()
            return self.get_status()

    def _rebuild_cache_locked(self):
        if not self._voxels:
            self._cached_xyz = np.empty((0, 3), dtype=np.float32)
            self._cached_col = np.empty((0, 3), dtype=np.uint8)
            return
        arr = np.array(list(self._voxels.values()), dtype=np.float64)
        cnt = arr[:, 6:7]
        self._cached_xyz = (arr[:, 0:3] / cnt).astype(np.float32)
        self._cached_col = np.clip(arr[:, 3:6] / cnt, 0, 255).astype(np.uint8)

    def _merge_points_locked(self, xyz: np.ndarray, colors: np.ndarray):
        vm = self.voxel_mm * 0.001
        ds_xyz, ds_col = _voxel_downsample(xyz, colors, vm)
        keys = np.floor(ds_xyz / vm).astype(np.int64)
        off = 1 << 20
        packed = ((keys[:, 0] + off) << 42) | ((keys[:, 1] + off) << 21) | (keys[:, 2] + off)
        vox = self._voxels
        for i in range(ds_xyz.shape[0]):
            k = int(packed[i])
            x, y, z = float(ds_xyz[i, 0]), float(ds_xyz[i, 1]), float(ds_xyz[i, 2])
            r, g, b = float(ds_col[i, 0]), float(ds_col[i, 1]), float(ds_col[i, 2])
            entry = vox.get(k)
            if entry is None:
                vox[k] = [x, y, z, r, g, b, 1.0]
            else:
                entry[0] += x
                entry[1] += y
                entry[2] += z
                entry[3] += r
                entry[4] += g
                entry[5] += b
                entry[6] += 1.0
        self._rebuild_cache_locked()

    def add_view(self, xyz: np.ndarray, colors: np.ndarray, hint_deg: float = 0.0, use_icp: bool = True):
        if xyz.shape[0] < 150:
            return False, "Too few valid depth points in view — check Near/Far range", self.get_status()

        vm = self.voxel_mm * 0.001
        ds_xyz, ds_col = _voxel_downsample(xyz, colors, vm)

        with self._lock:
            # Save undo snapshot before mutating (cap at 10 snapshots)
            snap_vox = {k: list(v) for k, v in self._voxels.items()}
            snap = (snap_vox, self._last_R.copy(), self._last_t.copy(), self.views)

            if self.views == 0:
                self._history.append(snap)
                self._merge_points_locked(ds_xyz, ds_col)
                self._last_R = np.eye(3, dtype=np.float64)
                self._last_t = np.zeros(3, dtype=np.float64)
                self.views = 1
                self.last_rmse_mm = 0.0
                self.last_inliers = 1.0
                self.last_message = f"Base view captured ({self._cached_xyz.shape[0]:,} voxels)"
                return True, self.last_message, self.get_status()

            # Compute initial pose estimate (warm-start from last pose + optional turntable hint)
            init_R = self._last_R.copy()
            init_t = self._last_t.copy()
            if abs(hint_deg) > 0.1:
                centroid = self._cached_xyz.mean(axis=0).astype(np.float64)
                dR = _rot_y(hint_deg)
                init_R = dR @ init_R
                init_t = dR @ (init_t - centroid) + centroid

            target_xyz = self._cached_xyz.copy()

        # Run ICP outside lock so WebGL rendering never blocks
        if use_icp:
            R, t, rmse_mm, inliers = _icp_align(ds_xyz, target_xyz, init_R, init_t)
            if inliers < 0.22 or rmse_mm > 22.0:
                msg = f"Skipped frame (poor overlap: {inliers*100:.0f}% inliers, RMSE {rmse_mm:.1f} mm) — move slower"
                with self._lock:
                    self.last_rmse_mm = round(rmse_mm, 2)
                    self.last_inliers = round(inliers, 3)
                    self.last_message = msg
                return False, msg, self.get_status()
        else:
            R, t, rmse_mm, inliers = init_R, init_t, 0.0, 1.0

        aligned_xyz = ((ds_xyz.astype(np.float64) @ R.T) + t).astype(np.float32)

        with self._lock:
            self._history.append(snap)
            if len(self._history) > 10:
                self._history.pop(0)
            self._merge_points_locked(aligned_xyz, ds_col)
            self._last_R = R
            self._last_t = t
            self.views += 1
            self.last_rmse_mm = round(rmse_mm, 2)
            self.last_inliers = round(inliers, 3)
            self.last_message = (
                f"View #{self.views} fused ({self._cached_xyz.shape[0]:,} pts, "
                f"RMSE {rmse_mm:.1f} mm, {inliers*100:.0f}% overlap)"
            )
            return True, self.last_message, self.get_status()

    def undo(self):
        with self._lock:
            if not self._history:
                return False, "Nothing to undo", self.get_status()
            snap_vox, last_R, last_t, views = self._history.pop()
            self._voxels = snap_vox
            self._last_R = last_R
            self._last_t = last_t
            self.views = views
            self._rebuild_cache_locked()
            self.last_message = f"Undid last capture ({self.views} view(s), {self._cached_xyz.shape[0]:,} pts)"
            return True, self.last_message, self.get_status()

    def get_binary(self) -> bytes:
        with self._lock:
            n = int(self._cached_xyz.shape[0])
            return struct.pack("<I", n) + self._cached_xyz.tobytes() + self._cached_col.tobytes()

    def export_ply(self) -> bytes:
        with self._lock:
            xyz = self._cached_xyz.copy()
            colors = self._cached_col.copy()
        n = int(xyz.shape[0])
        header = (
            "ply\n"
            "format binary_little_endian 1.0\n"
            f"comment Multi-view 3D Scan ({self.views} views, voxel={self.voxel_mm} mm)\n"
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
        with self._lock:
            n = int(self._cached_xyz.shape[0])
            center = [round(float(v), 3) for v in self._cached_xyz.mean(axis=0)] if n > 0 else [0.0, 0.0, 0.55]
            return {
                "views": self.views,
                "points": n,
                "voxel_mm": self.voxel_mm,
                "can_undo": len(self._history) > 0,
                "last_rmse_mm": self.last_rmse_mm,
                "last_inliers": self.last_inliers,
                "center": center,
                "message": self.last_message,
            }
