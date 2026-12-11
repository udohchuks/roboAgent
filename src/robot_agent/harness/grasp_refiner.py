"""Vision-and-kinematics grasp refinement for the step-gated harness (zero privileged poses).

Provides four independently toggleable improvements so each can be tested and ablated cleanly:
1. Wrist visual servoing: project the wrist-camera detection center onto the target height plane
   via calibrated hand-eye FK to eliminate overhead parallax error before descending.
2. Object-angle jaw alignment: segment the object crop in the wrist camera to estimate its narrow
   grasp axis and width, rotating ``finger_yaw`` so the jaws close across the shortest side.
3. Physical SO-101 jaw geometry: apply the measured fixed-jaw offset (1.9 cm behind
   ``gripperframe``), pad Z offset, grasp height bounds, tailored jaw opening, and smooth close.
4. Adaptive retry strategy: on failed grasps, re-detect in case the object shifted, step grasp Z
   down slightly on retry 2, and rotate the grasp axis by 90 degrees on retry 3.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import cv2
import mujoco
import numpy as np


@dataclass(frozen=True)
class GraspRefineConfig:
    """Feature flags and physical parameters for grasp refinement."""

    enable_wrist_servo: bool = False
    enable_yaw_align: bool = False
    enable_jaw_geometry: bool = False
    enable_adaptive_retry: bool = False

    # Fix 1: Wrist visual servoing
    wrist_servo_max_iters: int = 3
    wrist_servo_tol_m: float = 0.006
    wrist_servo_step_cap_m: float = 0.045
    wrist_servo_gain: float = 0.85

    # Fix 2: Visual narrow-axis alignment
    min_elongation_ratio: float = 1.22
    default_width_m: float = 0.042
    min_width_m: float = 0.018
    max_width_m: float = 0.052
    width_shadow_scale: float = 0.85

    # Fix 3: Physical SO-101 jaw geometry (matches configs/teacher/default.yaml)
    jaw_min_m: float = 0.004
    jaw_max_m: float = 0.128
    fixed_jaw_offset_m: float = 0.019
    jaw_pad_z_offset_m: float = 0.002
    fixed_jaw_clearance_m: float = 0.011
    min_grasp_height_m: float = 0.0072
    max_grasp_height_m: float = 0.030
    gripper_open_margin_m: float = 0.026
    min_open_cmd: float = 48.0
    max_open_cmd: float = 88.0
    close_ramp_ticks: int = 12
    close_hold_ticks: int = 28
    close_ik_alpha: float = 0.96

    # Fix 4: Adaptive retry adjustments
    retry2_z_nudge_m: float = -0.004
    retry3_z_nudge_m: float = -0.006
    retry3_yaw_delta_rad: float = math.pi / 2.0


@dataclass(frozen=True)
class RetryPlan:
    """Per-attempt grasp adjustments."""

    z_nudge_m: float = 0.0
    yaw_delta_rad: float = 0.0
    redetect_scene: bool = False


def pixel_to_table_xyz(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    cam_name: str,
    u: float,
    v: float,
    target_z: float,
    width: int = 640,
    height: int = 480,
    workspace_bounds: tuple[float, float, float, float] | None = (0.06, 0.44, -0.30, 0.30),
) -> np.ndarray | None:
    """Intersect a calibrated camera pixel ray with the horizontal plane ``z = target_z``."""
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
    if abs(ray_w[2]) < 1e-6:
        return None
    s = (target_z - cam_pos[2]) / ray_w[2]
    if s <= 0.0:
        return None
    pt = cam_pos + s * ray_w
    if workspace_bounds is not None:
        xmin, xmax, ymin, ymax = workspace_bounds
        if not (xmin <= pt[0] <= xmax and ymin <= pt[1] <= ymax):
            return None
    return pt


def wrist_servo_update_xy(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    wrist_cam: str,
    wrist_det: dict[str, Any] | None,
    z_obj: float,
    cur_obj_xy: np.ndarray,
    cfg: GraspRefineConfig,
    *,
    width: int = 640,
    height: int = 480,
) -> tuple[np.ndarray, float]:
    """Compute a damped world XY update from the wrist camera detection center.

    Returns ``(new_obj_xy, step_err_m)`` where ``step_err_m`` is the distance between the
    projected wrist detection and ``cur_obj_xy`` (``0.0`` if no valid projection).
    """
    if wrist_det is None:
        return np.asarray(cur_obj_xy[:2], dtype=np.float64), 0.0
    u, v = wrist_det["center_px"]
    proj = pixel_to_table_xyz(model, data, wrist_cam, float(u), float(v), z_obj, width, height)
    if proj is None:
        return np.asarray(cur_obj_xy[:2], dtype=np.float64), 0.0
    cur = np.asarray(cur_obj_xy[:2], dtype=np.float64)
    delta = proj[:2] - cur
    err = float(np.linalg.norm(delta))
    if err < 1e-6:
        return cur, 0.0
    step_mag = min(err * cfg.wrist_servo_gain, cfg.wrist_servo_step_cap_m)
    updated = cur + (delta / err) * step_mag
    updated[0] = float(np.clip(updated[0], 0.07, 0.43))
    updated[1] = float(np.clip(updated[1], -0.29, 0.29))
    return updated, err


def _segment_crop_mask(crop_rgb: np.ndarray) -> np.ndarray | None:
    """Segment the foreground object inside a wrist-camera crop using Lab border distance."""
    h, w = crop_rgb.shape[:2]
    if h < 12 or w < 12:
        return None
    lab = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    border = np.concatenate(
        [
            lab[0, :, :],
            lab[-1, :, :],
            lab[:, 0, :],
            lab[:, -1, :],
        ],
        axis=0,
    )
    bg_med = np.median(border, axis=0)
    dist = np.linalg.norm(lab - bg_med[None, None, :], axis=2)
    dmax = float(dist.max())
    if dmax < 8.0:
        return None
    norm = np.clip((dist / dmax) * 255.0, 0, 255).astype(np.uint8)
    _, mask = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask)
    if num_labels <= 1:
        return None
    # Prefer the largest component near the crop center (ignore tiny noise and full-frame blobs).
    best_idx = -1
    best_score = -1.0
    cx, cy = w * 0.5, h * 0.5
    diag = math.hypot(w, h)
    for idx in range(1, num_labels):
        area = float(stats[idx, cv2.CC_STAT_AREA])
        if area < 0.04 * (w * h) or area > 0.92 * (w * h):
            continue
        dist_c = math.hypot(centroids[idx][0] - cx, centroids[idx][1] - cy) / max(1.0, diag)
        sc = area * max(0.1, 1.0 - dist_c)
        if sc > best_score:
            best_score = sc
            best_idx = idx
    if best_idx < 0:
        return None
    return (labels == best_idx).astype(np.uint8) * 255


def _wrap_angle_near(yaw: float, ref_yaw: float) -> float:
    """Choose ``yaw`` or ``yaw + pi`` (mod 2pi) closest to ``ref_yaw``."""
    best = yaw
    best_diff = float("inf")
    for cand in (yaw, yaw + math.pi):
        diff = abs(math.atan2(math.sin(cand - ref_yaw), math.cos(cand - ref_yaw)))
        if diff < best_diff:
            best_diff = diff
            best = cand
    return math.atan2(math.sin(best), math.cos(best))


def estimate_wrist_grasp_yaw_and_width(
    wrist_rgb: np.ndarray,
    wrist_det: dict[str, Any] | None,
    model: mujoco.MjModel,
    data: mujoco.MjData,
    wrist_cam: str,
    z_obj: float,
    fallback_yaw: float,
    cfg: GraspRefineConfig,
) -> tuple[float, float, bool]:
    """Estimate world-frame narrow-axis ``finger_yaw`` and width (m) from the wrist RGB crop.

    Returns ``(finger_yaw, est_width_m, aligned)`` where ``aligned`` is True if an elongated
    object axis was reliably found from the foreground contour.
    """
    if wrist_det is None:
        return fallback_yaw, cfg.default_width_m, False

    h_img, w_img = wrist_rgb.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in wrist_det["box_xyxy"]]
    pad = 8
    ix1 = max(0, math.floor(x1) - pad)
    iy1 = max(0, math.floor(y1) - pad)
    ix2 = min(w_img, math.ceil(x2) + pad)
    iy2 = min(h_img, math.ceil(y2) + pad)
    crop = wrist_rgb[iy1:iy2, ix1:ix2]

    mask = _segment_crop_mask(crop)
    if mask is None:
        return fallback_yaw, cfg.default_width_m, False

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return fallback_yaw, cfg.default_width_m, False
    cnt = max(contours, key=cv2.contourArea)
    if len(cnt) < 5:
        return fallback_yaw, cfg.default_width_m, False

    (rcx, rcy), (rw, rh), angle_deg = cv2.minAreaRect(cnt)
    if min(rw, rh) < 6.0:
        return fallback_yaw, cfg.default_width_m, False

    # Determine the minor axis direction in image pixels so the jaws span the narrow width.
    theta = math.radians(angle_deg)
    axis_w = np.array([math.cos(theta), math.sin(theta)], dtype=np.float64)
    axis_h = np.array([-math.sin(theta), math.cos(theta)], dtype=np.float64)
    if rw <= rh:
        minor_axis, minor_px, major_px = axis_w, rw, rh
    else:
        minor_axis, minor_px, major_px = axis_h, rh, rw

    cx_full = ix1 + rcx
    cy_full = iy1 + rcy
    p1_px = np.array([cx_full, cy_full]) - 0.5 * minor_px * minor_axis
    p2_px = np.array([cx_full, cy_full]) + 0.5 * minor_px * minor_axis

    w1 = pixel_to_table_xyz(
        model, data, wrist_cam, float(p1_px[0]), float(p1_px[1]), z_obj, w_img, h_img, None
    )
    w2 = pixel_to_table_xyz(
        model, data, wrist_cam, float(p2_px[0]), float(p2_px[1]), z_obj, w_img, h_img, None
    )
    if w1 is None or w2 is None:
        return fallback_yaw, cfg.default_width_m, False

    vec_w = w2[:2] - w1[:2]
    raw_width_m = float(np.linalg.norm(vec_w)) * cfg.width_shadow_scale
    est_width_m = float(np.clip(raw_width_m, cfg.min_width_m, cfg.max_width_m))
    aspect = float(major_px / max(1.0, minor_px))
    if aspect < cfg.min_elongation_ratio:
        return fallback_yaw, est_width_m, False

    yaw_world = math.atan2(float(vec_w[1]), float(vec_w[0]))
    yaw_best = _wrap_angle_near(yaw_world, fallback_yaw)
    return yaw_best, est_width_m, True


def apply_so101_jaw_offset(
    obj_xy: np.ndarray,
    finger_yaw: float,
    width_m: float,
    cfg: GraspRefineConfig,
) -> np.ndarray:
    """Shift ``gripperframe`` XY to compensate for the SO-101 asymmetric fixed jaw."""
    fixed_clearance = min(cfg.fixed_jaw_clearance_m, 0.5 * cfg.gripper_open_margin_m)
    offset = cfg.fixed_jaw_offset_m - (0.5 * width_m + fixed_clearance)
    return np.array(
        [
            float(obj_xy[0]) + offset * math.cos(finger_yaw),
            float(obj_xy[1]) + offset * math.sin(finger_yaw),
        ],
        dtype=np.float64,
    )


def compute_grasp_z(
    z_obj: float,
    table_z: float,
    cfg: GraspRefineConfig,
    *,
    z_nudge_m: float = 0.0,
) -> float:
    """Compute safe ``gripperframe`` grasp height using SO-101 pad offset and bounds."""
    desired = min(z_obj - cfg.jaw_pad_z_offset_m, table_z + cfg.max_grasp_height_m) + z_nudge_m
    return float(max(desired, table_z + cfg.min_grasp_height_m))


def tailored_open_cmd(width_m: float, cfg: GraspRefineConfig) -> float:
    """Compute LeRobot gripper open command (0-100) tailored to the estimated object width."""
    desired_m = width_m + cfg.gripper_open_margin_m
    frac = (desired_m - cfg.jaw_min_m) / max(1e-6, cfg.jaw_max_m - cfg.jaw_min_m)
    return float(np.clip(frac * 100.0, cfg.min_open_cmd, cfg.max_open_cmd))


def close_ramp_schedule(open_cmd: float, cfg: GraspRefineConfig) -> list[float]:
    """Generate a smooth gripper closing ramp followed by a steady clamping hold."""
    ramp = np.linspace(open_cmd, 0.0, max(1, cfg.close_ramp_ticks)).tolist()
    hold = [0.0] * max(1, cfg.close_hold_ticks)
    return [float(v) for v in ramp] + hold


def retry_plan_for_attempt(attempt: int, cfg: GraspRefineConfig) -> RetryPlan:
    """Return adaptive Z-depth, yaw, and re-detection changes for grasp attempt 1, 2, 3+."""
    if not cfg.enable_adaptive_retry or attempt <= 1:
        return RetryPlan()
    if attempt == 2:
        return RetryPlan(z_nudge_m=cfg.retry2_z_nudge_m, yaw_delta_rad=0.0, redetect_scene=True)
    return RetryPlan(
        z_nudge_m=cfg.retry3_z_nudge_m,
        yaw_delta_rad=cfg.retry3_yaw_delta_rad,
        redetect_scene=True,
    )
