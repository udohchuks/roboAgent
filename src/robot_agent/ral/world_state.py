"""Pure-geometry 3D WorldState built from DA3METRIC-LARGE point maps.

Zero ROS dependencies, zero simulator privilege, and zero hardcoded object
heights or box dimensions. All grasp targets, narrow grasp orientations, widths,
and transit obstacle clearance heights are computed directly from observed 3D points.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from robot_agent.ral.contracts import Point2D, Point3D


def lift_point_to_3d(
    xyz_map: np.ndarray,
    pt: Point2D,
    *,
    table_z: float,
    patch_radius: int = 3,
    max_obj_height_m: float = 0.14,
) -> Point3D | None:
    """Lift a 2D pixel ``pt`` to a robust 3D surface point and midpoint grasp target."""
    h, w = xyz_map.shape[:2]
    cu = int(np.clip(round(float(pt.u)), 0, w - 1))
    cv = int(np.clip(round(float(pt.v)), 0, h - 1))
    x1, x2 = max(0, cu - patch_radius), min(w, cu + patch_radius + 1)
    y1, y2 = max(0, cv - patch_radius), min(h, cv + patch_radius + 1)

    patch = xyz_map[y1:y2, x1:x2].reshape(-1, 3)
    valid = np.all(np.isfinite(patch), axis=1)
    if not np.any(valid):
        return None
    med = np.median(patch[valid], axis=0).astype(np.float64)

    # Clamp observed surface Z into the physically valid tabletop workspace
    surf_z = float(np.clip(med[2], float(table_z), float(table_z) + float(max_obj_height_m)))
    surf_xyz = np.array([med[0], med[1], surf_z], dtype=np.float64)
    grasp_z = float(table_z) + 0.5 * max(0.0, surf_z - float(table_z))
    grasp_xyz = np.array([med[0], med[1], grasp_z], dtype=np.float64)
    return Point3D(
        xyz=surf_xyz,
        grasp_xyz=grasp_xyz,
        table_z=float(table_z),
        camera=pt.camera,
        label=pt.label,
    )


def estimate_local_grasp_pose(
    xyz_map: np.ndarray,
    pt: Point2D,
    *,
    table_z: float,
    fallback_yaw: float,
    radius_px: int = 45,
    min_elev_m: float = 0.006,
    default_width_m: float = 0.040,
) -> tuple[float, float]:
    """Estimate (jaw_yaw_rad, narrow_width_m) from elevated 3D points near ``pt``.

    Filters to a tight 3D neighborhood around the lifted target surface so
    visible gripper jaws and neighboring objects do not skew the PCA axis.
    """
    center_3d = lift_point_to_3d(xyz_map, pt, table_z=table_z)
    if center_3d is None:
        return float(fallback_yaw), float(default_width_m)

    h, w = xyz_map.shape[:2]
    cu = int(np.clip(round(float(pt.u)), 0, w - 1))
    cv = int(np.clip(round(float(pt.v)), 0, h - 1))
    x1, x2 = max(0, cu - radius_px), min(w, cu + radius_px + 1)
    y1, y2 = max(0, cv - radius_px), min(h, cv + radius_px + 1)

    patch = xyz_map[y1:y2, x1:x2].reshape(-1, 3)
    finite = np.all(np.isfinite(patch), axis=1)
    surf_xy = center_3d.xyz[:2]
    surf_z = float(center_3d.xyz[2])
    xy_dist = np.linalg.norm(patch[:, :2] - surf_xy[None, :], axis=1)
    mask = (
        finite
        & (patch[:, 2] > float(table_z) + min_elev_m)
        & (np.abs(patch[:, 2] - surf_z) <= 0.035)
        & (xy_dist <= 0.060)
    )
    elev = patch[mask]
    if len(elev) < 20:
        return float(fallback_yaw), float(default_width_m)

    xy = elev[:, :2]
    centered = xy - xy.mean(axis=0, keepdims=True)
    cov = (centered.T @ centered) / max(1, len(centered) - 1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    minor = eigvecs[:, 0]
    proj_minor = centered @ minor
    # Use 4th-96th percentile span (92% of body) so rectangular objects are not underestimated by 20%
    est_width_m = float(
        np.clip(np.percentile(proj_minor, 96.0) - np.percentile(proj_minor, 4.0), 0.015, 0.085)
    )

    if eigvals[0] <= 1e-9 or math.sqrt(eigvals[1] / eigvals[0]) < 1.25:
        return float(fallback_yaw), est_width_m

    yaw = math.atan2(float(minor[1]), float(minor[0]))
    cand_a = math.atan2(math.sin(yaw), math.cos(yaw))
    cand_b = math.atan2(math.sin(yaw + math.pi), math.cos(yaw + math.pi))
    diff_a = abs(math.atan2(math.sin(cand_a - fallback_yaw), math.cos(cand_a - fallback_yaw)))
    diff_b = abs(math.atan2(math.sin(cand_b - fallback_yaw), math.cos(cand_b - fallback_yaw)))
    return float(cand_a if diff_a <= diff_b else cand_b), est_width_m


def estimate_local_grasp_yaw(
    xyz_map: np.ndarray,
    pt: Point2D,
    *,
    table_z: float,
    fallback_yaw: float,
    radius_px: int = 45,
    min_elev_m: float = 0.006,
) -> float:
    """Convenience wrapper returning only the narrow-axis grasp yaw in radians."""
    yaw, _ = estimate_local_grasp_pose(
        xyz_map,
        pt,
        table_z=table_z,
        fallback_yaw=fallback_yaw,
        radius_px=radius_px,
        min_elev_m=min_elev_m,
    )
    return yaw


def apply_asymmetric_jaw_offset(
    target_xy: np.ndarray,
    jaw_yaw: float,
    est_width_m: float,
    *,
    fixed_jaw_offset_m: float = 0.019,
    clearance_m: float = 0.011,
) -> np.ndarray:
    """Shift SO-101 ``gripperframe`` XY so the fixed jaw clears the object's side on descent.

    Matches SO-101 jaw kinematics: ``fixed_jaw_offset_m`` behind ``gripperframe``
    along ``-jaw_yaw``. Shifting by ``fixed_jaw_offset_m - (0.5 * est_width_m + clearance_m)``
    keeps the fixed jaw clear of the object's edge during top-down lowering.
    """
    # Clamp offset to physical jaw geometry so background depth outliers never push off-center
    offset = float(np.clip(float(fixed_jaw_offset_m) - (0.5 * float(est_width_m) + float(clearance_m)), -0.018, 0.005))
    out = np.asarray(target_xy[:2], dtype=np.float64).copy()
    out[0] += offset * math.cos(float(jaw_yaw))
    out[1] += offset * math.sin(float(jaw_yaw))
    return out


def path_clearance_z(
    xyz_scene: np.ndarray,
    start_xy: np.ndarray,
    goal_xy: np.ndarray,
    *,
    table_z: float,
    corridor_half_width_m: float = 0.08,
    goal_radius_m: float = 0.11,
    start_exclude_radius_m: float = 0.07,
    margin_m: float = 0.045,
    max_obstacle_height_m: float = 0.14,
    max_reachable_height_m: float = 0.16,
) -> float:
    """Compute safe transit Z directly from observed 3D heights along the carry corridor.

    Excludes points immediately around ``start_xy`` (where the lifted robot arm sits)
    and clamps the result inside the arm's reachable top-down envelope.
    """
    pts = xyz_scene.reshape(-1, 3)
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    min_z = float(table_z) + float(margin_m)
    max_z = float(table_z) + float(max_reachable_height_m)
    if len(pts) == 0:
        return min_z

    z_ok = (pts[:, 2] >= float(table_z) - 0.02) & (
        pts[:, 2] <= float(table_z) + float(max_obstacle_height_m)
    )
    pts = pts[z_ok]
    if len(pts) == 0:
        return min_z

    a = np.asarray(start_xy[:2], dtype=np.float64)
    b = np.asarray(goal_xy[:2], dtype=np.float64)
    ab = b - a
    ab_len_sq = float(np.dot(ab, ab))
    xy = pts[:, :2]
    if ab_len_sq > 1e-8:
        t = np.clip(np.sum((xy - a) * ab, axis=1) / ab_len_sq, 0.0, 1.0)
        proj = a + t[:, None] * ab[None, :]
        dist_seg = np.linalg.norm(xy - proj, axis=1)
    else:
        dist_seg = np.linalg.norm(xy - b, axis=1)
    dist_goal = np.linalg.norm(xy - b, axis=1)
    dist_start = np.linalg.norm(xy - a, axis=1)

    in_corridor = (dist_seg <= corridor_half_width_m) | (dist_goal <= goal_radius_m)
    if math.sqrt(ab_len_sq) > start_exclude_radius_m + 0.05:
        in_corridor = in_corridor & (dist_start >= start_exclude_radius_m)
    if not np.any(in_corridor):
        return min_z

    peak_z = float(np.percentile(pts[in_corridor, 2], 98.0))
    return float(np.clip(peak_z + float(margin_m), min_z, max_z))


@dataclass
class WorldState:
    """In-memory 3D spatial state shared between Reasoner (System 2) and Runtime (System 1)."""

    table_z: float
    xyz_scene: np.ndarray | None = None
    xyz_wrist: np.ndarray | None = None
    packed_items: list[str] = field(default_factory=list)
    active_target: Point3D | None = None
    last_drop_target: Point3D | None = None

    def update_scene(self, xyz_scene: np.ndarray) -> None:
        self.xyz_scene = xyz_scene

    def update_wrist(self, xyz_wrist: np.ndarray) -> None:
        self.xyz_wrist = xyz_wrist

    def mark_packed(self, label: str) -> None:
        if label and label not in self.packed_items:
            self.packed_items.append(label)
