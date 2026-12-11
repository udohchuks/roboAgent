"""RGB-only metric depth estimation + 3D object grounding (zero privileged poses or catalog heights).

Uses ``depth-anything/Depth-Anything-V2-Metric-Indoor-Base-hf`` (native HuggingFace ``transformers``)
self-calibrated against the known camera-to-tabletop ray distance to estimate true 3D object XYZ
and object height above the table from a single plain RGB frame.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import mujoco
import numpy as np

DEFAULT_DEPTH_MODEL = "depth-anything/Depth-Anything-V2-Metric-Indoor-Base-hf"


@dataclass(frozen=True)
class DepthObject3D:
    """Metric 3D object estimate recovered from RGB + bounding box + camera intrinsics."""

    xyz: np.ndarray              # world [x, y, z] in metres
    height_above_table_m: float  # estimated object surface height above table_z (m)
    table_scale: float           # self-calibration factor (true_table_dist / raw_depth_table)
    raw_obj_depth: float
    raw_table_depth: float


def _camera_ray_world(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    cam_name: str,
    u: float,
    v: float,
    width: int,
    height: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(cam_pos_world, unit_ray_world)`` for pixel ``(u, v)``."""
    cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
    if cid < 0:
        raise ValueError(f"Unknown MuJoCo camera '{cam_name}'")
    fovy = math.radians(float(model.cam_fovy[cid]))
    fy = (height / 2.0) / math.tan(fovy / 2.0)
    fx = fy
    cx, cy = width / 2.0, height / 2.0
    ray_cam = np.array([(u - cx) / fx, -(v - cy) / fy, -1.0], dtype=np.float64)
    ray_cam /= np.linalg.norm(ray_cam)
    cam_pos = np.array(data.cam_xpos[cid], dtype=np.float64)
    cam_rot = np.array(data.cam_xmat[cid], dtype=np.float64).reshape(3, 3)
    ray_w = cam_rot @ ray_cam
    return cam_pos, ray_w


def lift_box_to_3d_with_depth(
    depth_map: np.ndarray,
    box_xyxy: tuple[float, float, float, float] | list[float],
    model: mujoco.MjModel,
    data: mujoco.MjData,
    cam_name: str,
    table_z: float,
    *,
    min_height_m: float = 0.008,
    max_height_m: float = 0.14,
    workspace_bounds: tuple[float, float, float, float] | None = (0.06, 0.44, -0.30, 0.30),
) -> DepthObject3D | None:
    """Lift a 2D detection box to metric 3D world coordinates using a dense depth map.

    Self-calibrates the monocular depth scale against the known tabletop plane around the box
    border (no privileged object poses and no catalog height lookups).
    """
    h, w = depth_map.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in box_xyxy]
    ix1 = max(0, min(w - 1, math.floor(x1)))
    iy1 = max(0, min(h - 1, math.floor(y1)))
    ix2 = max(ix1 + 1, min(w, math.ceil(x2)))
    iy2 = max(iy1 + 1, min(h, math.ceil(y2)))

    # Inner core of the bounding box (middle 50% to avoid background corners)
    bw = ix2 - ix1
    bh = iy2 - iy1
    cx1 = ix1 + bw // 4
    cx2 = max(cx1 + 1, ix2 - bw // 4)
    cy1 = iy1 + bh // 4
    cy2 = max(cy1 + 1, iy2 - bh // 4)
    obj_patch = depth_map[cy1:cy2, cx1:cx2]
    if obj_patch.size == 0:
        return None
    # 35th percentile picks the elevated object top surface over stray background pixels
    raw_obj_d = float(np.percentile(obj_patch, 35))

    # Surrounding tabletop ring (10 to 24 px outside the bounding box)
    pad_in, pad_out = 8, 24
    ox1 = max(0, ix1 - pad_out)
    oy1 = max(0, iy1 - pad_out)
    ox2 = min(w, ix2 + pad_out)
    oy2 = min(h, iy2 + pad_out)
    ring_mask = np.zeros((h, w), dtype=bool)
    ring_mask[oy1:oy2, ox1:ox2] = True
    in_x1 = max(0, ix1 - pad_in)
    in_y1 = max(0, iy1 - pad_in)
    in_x2 = min(w, ix2 + pad_in)
    in_y2 = min(h, iy2 + pad_in)
    ring_mask[in_y1:in_y2, in_x1:in_x2] = False
    ring_vals = depth_map[ring_mask]
    if ring_vals.size < 16:
        return None
    # 65th percentile of surrounding ring picks the farther tabletop over neighbor items
    raw_table_d = float(np.percentile(ring_vals, 65))
    if raw_table_d <= 1e-4 or raw_obj_d <= 1e-4:
        return None

    u_c = 0.5 * (x1 + x2)
    v_c = 0.5 * (y1 + y2)
    cam_pos, ray_w = _camera_ray_world(model, data, cam_name, u_c, v_c, w, h)
    if abs(ray_w[2]) < 1e-6:
        return None

    # Distance along the center ray to the known tabletop plane z = table_z
    s_table = (table_z - cam_pos[2]) / ray_w[2]
    if s_table <= 0.0:
        return None

    # Self-calibrate depth scale so surrounding ring matches s_table
    scale = s_table / raw_table_d
    s_obj_raw = raw_obj_d * scale

    # Convert calibrated ray distance into object surface height above table
    pt_surface = cam_pos + s_obj_raw * ray_w
    est_top_h = float(np.clip(pt_surface[2] - table_z, min_height_m, max_height_m))

    # Grasp midpoint is roughly half the estimated object height above the table
    mid_z = table_z + 0.5 * est_top_h
    s_mid = (mid_z - cam_pos[2]) / ray_w[2]
    pt_mid = cam_pos + s_mid * ray_w

    if workspace_bounds is not None:
        xmin, xmax, ymin, ymax = workspace_bounds
        if not (xmin <= pt_mid[0] <= xmax and ymin <= pt_mid[1] <= ymax):
            return None

    return DepthObject3D(
        xyz=pt_mid,
        height_above_table_m=est_top_h,
        table_scale=float(scale),
        raw_obj_depth=raw_obj_d,
        raw_table_depth=raw_table_d,
    )


class MetricDepthEstimator:
    """Lazy-loaded Depth Anything V2 Metric Indoor depth estimator (plain RGB -> metric depth)."""

    def __init__(
        self,
        *,
        model_id: str = DEFAULT_DEPTH_MODEL,
        device: str = "auto",
        estimator_override: Any = None,
    ) -> None:
        self._model_id = model_id
        self._device = device
        self._override = estimator_override
        self._processor: Any = None
        self._model: Any = None

    def _ensure_loaded(self) -> None:
        if self._model is not None or self._override is not None:
            return
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        dev = (
            ("cuda" if torch.cuda.is_available() else "cpu")
            if self._device == "auto"
            else self._device
        )
        self._device = dev
        self._processor = AutoImageProcessor.from_pretrained(self._model_id)
        self._model = AutoModelForDepthEstimation.from_pretrained(self._model_id).to(dev).eval()

    def predict(self, image_rgb: np.ndarray) -> np.ndarray:
        """Return float32 metric depth map (H, W) in metres matching ``image_rgb``."""
        if self._override is not None:
            return np.asarray(self._override(image_rgb), dtype=np.float32)
        import torch
        from PIL import Image

        self._ensure_loaded()
        h, w = image_rgb.shape[:2]
        pil = Image.fromarray(np.asarray(image_rgb, dtype=np.uint8))
        inputs = self._processor(images=pil, return_tensors="pt").to(self._device)
        with torch.inference_mode():
            outputs = self._model(**inputs)
            pred = outputs.predicted_depth
            if pred.ndim == 2:
                pred = pred.unsqueeze(0).unsqueeze(0)
            elif pred.ndim == 3:
                pred = pred.unsqueeze(1)
            pred = torch.nn.functional.interpolate(
                pred.float(),
                size=(h, w),
                mode="bicubic",
                align_corners=False,
            ).squeeze()
        return pred.detach().cpu().numpy().astype(np.float32)
