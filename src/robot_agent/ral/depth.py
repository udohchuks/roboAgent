"""Metric depth estimation using Depth Anything 3 (DA3METRIC-LARGE).

Implements OpenRAL's canonical-focal conversion for ``depth-anything/DA3METRIC-LARGE``:
    metric_depth_m = mean(fx_scaled, fy_scaled) * raw_depth / 300.0
where ``fx_scaled, fy_scaled`` are scaled to the actual processed DA3 raster
dimensions so both 4:3 and non-4:3 cameras convert accurately to metres.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import cv2
import numpy as np

from robot_agent.ral.contracts import CameraModel

DEFAULT_DA3_MODEL = "depth-anything/DA3METRIC-LARGE"
CANONICAL_FOCAL_PX = 300.0
DEFAULT_PROCESS_RES = 504


def canonical_to_metric_depth(
    raw_depth: np.ndarray,
    cam: CameraModel,
    *,
    canonical_focal_px: float = CANONICAL_FOCAL_PX,
    process_res: int = DEFAULT_PROCESS_RES,
) -> np.ndarray:
    """Convert DA3METRIC-LARGE canonical-focal output to metric depth in metres."""
    arr = np.squeeze(np.asarray(raw_depth, dtype=np.float32))
    if arr.ndim == 3:
        arr = arr[0]
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D depth raster after squeeze, got shape {arr.shape}")

    h_raw, w_raw = arr.shape
    if (h_raw, w_raw) == (cam.height, cam.width):
        scale = float(process_res) / float(max(cam.width, cam.height))
        fx_scaled = float(cam.fx) * scale
        fy_scaled = float(cam.fy) * scale
    else:
        fx_scaled = float(cam.fx) * (float(w_raw) / float(cam.width))
        fy_scaled = float(cam.fy) * (float(h_raw) / float(cam.height))

    focal_scaled = 0.5 * (fx_scaled + fy_scaled)
    metric = arr * float(focal_scaled / canonical_focal_px)
    if metric.shape != (cam.height, cam.width):
        metric = cv2.resize(metric, (cam.width, cam.height), interpolation=cv2.INTER_LINEAR)
    return metric.astype(np.float32, copy=False)


def depth_to_world_xyz(depth_m: np.ndarray, cam: CameraModel) -> np.ndarray:
    """Back-project a metric depth raster (H, W) into world 3D coordinates (H, W, 3)."""
    d = np.asarray(depth_m, dtype=np.float64)
    if d.shape[:2] != (cam.height, cam.width):
        raise ValueError(
            f"depth_m shape {d.shape[:2]} does not match camera {(cam.height, cam.width)}"
        )
    us = np.arange(cam.width, dtype=np.float64)[None, :]
    vs = np.arange(cam.height, dtype=np.float64)[:, None]

    # MuJoCo/OpenGL camera convention: +X right, +Y up, -Z forward
    x_cam = ((us - cam.cx) / cam.fx) * d
    y_cam = ((cam.cy - vs) / cam.fy) * d
    z_cam = -d
    p_cam = np.stack((x_cam, y_cam, z_cam), axis=-1)
    return np.einsum("ij,hwj->hwi", cam.rot, p_cam) + cam.pos[None, None, :]


def anchor_depth_to_table_plane(
    depth_m: np.ndarray,
    cam: CameraModel,
    table_z: float,
    *,
    workspace_x: tuple[float, float] = (0.02, 0.45),
    workspace_abs_y: float = 0.30,
    min_inlier_frac: float = 0.20,
    min_pixels: int = 400,
    scale_bounds: tuple[float, float] = (0.45, 1.80),
) -> tuple[np.ndarray, float]:
    """Self-calibrate global monocular depth scale against the known tabletop plane.

    Uses only calibrated camera extrinsics and the robot's physical tabletop height
    (zero privileged object state). Downward camera rays intersecting ``z = table_z``
    inside the robot's reachable tabletop footprint form a sharp scale-ratio mode
    ``s = d_table / d_raw``, eliminating monocular domain scale drift while preserving
    millimetre-accurate relative 3D object heights.
    """
    d = np.asarray(depth_m, dtype=np.float64)
    if d.shape[:2] != (cam.height, cam.width) or float(cam.pos[2]) <= float(table_z) + 0.05:
        return depth_m.astype(np.float32, copy=False), 1.0

    us, vs = np.meshgrid(
        np.arange(cam.width, dtype=np.float64),
        np.arange(cam.height, dtype=np.float64),
        indexing="xy",
    )
    ray_cam = np.stack(((us - cam.cx) / cam.fx, (cam.cy - vs) / cam.fy, -np.ones_like(d)), axis=-1)
    ray_w = np.einsum("ij,hwj->hwi", cam.rot, ray_cam)

    downward = ray_w[..., 2] < -0.15
    safe_rz = np.where(downward, ray_w[..., 2], -1.0)
    d_table = (float(table_z) - float(cam.pos[2])) / safe_rz
    xy_table = cam.pos[:2][None, None, :] + d_table[..., None] * ray_w[..., :2]

    mask = (
        downward
        & np.isfinite(d)
        & (d > 0.04)
        & (xy_table[..., 0] >= workspace_x[0])
        & (xy_table[..., 0] <= workspace_x[1])
        & (np.abs(xy_table[..., 1]) <= workspace_abs_y)
    )
    if int(np.count_nonzero(mask)) < min_pixels:
        return depth_m.astype(np.float32, copy=False), 1.0

    ratios = d_table[mask] / d[mask]
    lo, hi = scale_bounds
    ratios = ratios[(ratios >= lo) & (ratios <= hi)]
    if ratios.size < min_pixels:
        return depth_m.astype(np.float32, copy=False), 1.0

    n_bins = max(20, round((hi - lo) / 0.005))
    hist, edges = np.histogram(ratios, bins=n_bins, range=(lo, hi))
    peak_i = int(np.argmax(hist))
    s_peak = 0.5 * (float(edges[peak_i]) + float(edges[peak_i + 1]))
    inliers = ratios[np.abs(ratios - s_peak) <= 0.025]
    if inliers.size == 0 or (inliers.size / ratios.size) < min_inlier_frac:
        return depth_m.astype(np.float32, copy=False), 1.0

    scale = float(np.median(inliers))
    return (d * scale).astype(np.float32, copy=False), scale


def ray_plane_intersect_z(
    u: float,
    v: float,
    cam: CameraModel,
    plane_z: float,
) -> tuple[np.ndarray, float] | None:
    """Intersect calibrated camera ray through pixel ``(u, v)`` with horizontal plane ``z = plane_z``.

    Returns ``(world_xyz, depth_along_cam_z)`` or ``None`` if the ray does not descend to ``plane_z``.
    """
    if float(cam.pos[2]) <= float(plane_z) + 0.015:
        return None
    ray_cam = np.array([(float(u) - cam.cx) / cam.fx, (cam.cy - float(v)) / cam.fy, -1.0], dtype=np.float64)
    ray_w = cam.rot @ ray_cam
    if float(ray_w[2]) >= -0.15:
        return None
    d_hit = (float(plane_z) - float(cam.pos[2])) / float(ray_w[2])
    if not np.isfinite(d_hit) or d_hit <= 0.02 or d_hit > 3.0:
        return None
    return cam.pos + d_hit * ray_w, float(d_hit)


def anchor_depth_at_point(
    depth_m: np.ndarray,
    cam: CameraModel,
    u: float,
    v: float,
    plane_z: float,
    *,
    patch_radius: int = 3,
    scale_bounds: tuple[float, float] = (0.45, 2.0),
) -> tuple[np.ndarray, float]:
    """Anchor close-up monocular depth scale at pixel ``(u, v)`` using known surface height ``plane_z``.

    Prevents close-up wrist cameras (where the target object fills most of the frame)
    from mis-anchoring the object top surface to ``table_z``.
    """
    hit = ray_plane_intersect_z(u, v, cam, plane_z)
    if hit is None:
        return depth_m.astype(np.float32, copy=False), 1.0
    _, d_hit = hit
    d = np.asarray(depth_m, dtype=np.float64)
    h, w = d.shape[:2]
    cu = int(np.clip(round(float(u)), 0, w - 1))
    cv = int(np.clip(round(float(v)), 0, h - 1))
    patch = d[max(0, cv - patch_radius) : min(h, cv + patch_radius + 1), max(0, cu - patch_radius) : min(w, cu + patch_radius + 1)]
    valid = patch[np.isfinite(patch) & (patch > 0.02)]
    if valid.size == 0:
        return depth_m.astype(np.float32, copy=False), 1.0
    d_raw = float(np.median(valid))
    scale = float(np.clip(d_hit / d_raw, scale_bounds[0], scale_bounds[1]))
    return (d * scale).astype(np.float32, copy=False), scale


class DA3MetricDepth:
    """Lazy-loaded Depth Anything 3 Metric Large estimator for scene and wrist cameras."""

    def __init__(
        self,
        *,
        model_id: str = DEFAULT_DA3_MODEL,
        device: str = "auto",
        process_res: int = DEFAULT_PROCESS_RES,
        canonical_focal_px: float = CANONICAL_FOCAL_PX,
        predictor_override: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> None:
        self.model_id = model_id
        self._device = device
        self.process_res = int(process_res)
        self.canonical_focal_px = float(canonical_focal_px)
        self._predictor_override = predictor_override
        self._model: Any = None
        self.last_table_scale: dict[str, float] = {}

    def _ensure_loaded(self) -> None:
        if self._model is not None or self._predictor_override is not None:
            return
        import torch
        from depth_anything_3.api import DepthAnything3

        dev = ("cuda" if torch.cuda.is_available() else "cpu") if self._device == "auto" else self._device
        self._device = dev
        self._model = DepthAnything3.from_pretrained(self.model_id).to(dev).eval()

    def predict_raw(self, rgb: np.ndarray) -> np.ndarray:
        """Predict raw canonical-focal depth map from a single RGB image."""
        if self._predictor_override is not None:
            return np.asarray(self._predictor_override(rgb), dtype=np.float32)
        import torch
        from PIL import Image

        self._ensure_loaded()
        pil = Image.fromarray(np.asarray(rgb, dtype=np.uint8))
        # Let DA3 manage its own internal autocast around the network forward pass
        with torch.inference_mode():
            pred = self._model.inference(
                [pil],
                process_res=self.process_res,
                process_res_method="upper_bound_resize",
            )
        raw = pred.depth
        if isinstance(raw, torch.Tensor):
            raw = raw.detach().float().cpu().numpy()
        arr = np.squeeze(np.asarray(raw, dtype=np.float32))
        return arr[0] if arr.ndim == 3 else arr

    def predict_metric(
        self, rgb: np.ndarray, cam: CameraModel, *, table_z: float | None = None
    ) -> np.ndarray:
        """Return metric depth map in metres aligned to ``cam`` resolution.

        When ``table_z`` is provided, anchors global monocular scale against the known
        tabletop plane using only camera extrinsics (zero privileged object state).
        """
        raw = self.predict_raw(rgb)
        metric = canonical_to_metric_depth(
            raw,
            cam,
            canonical_focal_px=self.canonical_focal_px,
            process_res=self.process_res,
        )
        if table_z is not None:
            metric, scale = anchor_depth_to_table_plane(metric, cam, table_z)
            self.last_table_scale[cam.name] = scale
        return metric

    def predict_world_xyz(
        self, rgb: np.ndarray, cam: CameraModel, *, table_z: float | None = None
    ) -> np.ndarray:
        """Return dense (H, W, 3) world-frame 3D point map for ``cam``."""
        depth_m = self.predict_metric(rgb, cam, table_z=table_z)
        return depth_to_world_xyz(depth_m, cam)
