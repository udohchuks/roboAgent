"""Zero-privilege residual IK steering that works WITH SmolVLA instead of replacing it.

Design principles:
- SmolVLA (System 1) drives the arm motion and Z descent height from cameras + instruction.
- Residual IK steering only corrects horizontal XY drift and wrist yaw toward a camera-perceived
  target (no privileged poses, no catalog object height lookups).
- Steering gain scales smoothly with horizontal error and stays capped (never a 95% IK takeover),
  so as SmolVLA improves, the residual nudge naturally fades toward zero.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import mink
import mujoco
import numpy as np

from robot_agent.harness.grasp_refiner import (
    GraspRefineConfig,
    apply_so101_jaw_offset,
)
from robot_agent.kinematics.ik import ToolIK
from robot_agent.sim.units import JOINT_NAMES, to_lerobot, to_sim

ARM_KEYS = tuple(f"{name}.pos" for name in JOINT_NAMES[:5])


@dataclass(frozen=True)
class ResidualSteerConfig:
    """Tuning parameters for gentle residual XY/yaw steering on top of SmolVLA."""

    enabled: bool = True
    # Distance-scaled residual blend weight (never replaces SmolVLA outright)
    far_alpha: float = 0.25          # when XY error > near_dist_m
    near_alpha: float = 0.50         # when XY error is inside fine-alignment zone
    deadband_m: float = 0.006        # fade to zero when already within 6 mm
    near_dist_m: float = 0.060       # switch from far compass tug to fine alignment
    max_residual_deg: float = 6.0    # cap per-tick residual nudge (LeRobot joint units)
    max_step_deg: float = 12.0       # per-tick joint motion safety clamp
    table_safety_z_margin_m: float = 0.0072  # universal tabletop clearance (arm hardware limit)


def fk_from_lerobot_action(
    model: mujoco.MjModel,
    data_scratch: mujoco.MjData,
    site_id: int,
    action: dict[str, float],
    gripper_range: tuple[float, float],
) -> np.ndarray:
    """Compute world XYZ of ``gripperframe`` for a LeRobot action dict without mutating sim."""
    q_rad = to_sim(action, gripper_range)
    for idx, name in enumerate(JOINT_NAMES):
        jid = model.joint(name).id
        data_scratch.qpos[model.jnt_qposadr[jid]] = float(q_rad[idx])
    mujoco.mj_kinematics(model, data_scratch)
    return np.array(data_scratch.site_xpos[site_id], dtype=np.float64)


def compute_steering_alpha(xy_err_m: float, cfg: ResidualSteerConfig) -> float:
    """Smoothly scale residual steering weight with XY error, fading to zero inside deadband."""
    if not cfg.enabled or xy_err_m <= cfg.deadband_m:
        return 0.0
    if xy_err_m >= cfg.near_dist_m:
        return cfg.far_alpha
    # Ramp smoothly from 0 at deadband to near_alpha at ~2.5 cm, then gently down to far_alpha
    peak_m = 0.025
    if xy_err_m <= peak_m:
        t = (xy_err_m - cfg.deadband_m) / max(1e-6, peak_m - cfg.deadband_m)
        return float(t * cfg.near_alpha)
    t = (xy_err_m - peak_m) / max(1e-6, cfg.near_dist_m - peak_m)
    return float(cfg.near_alpha * (1.0 - t) + cfg.far_alpha * t)


def residual_steer_action(
    vla_act: dict[str, float],
    cur_lr: dict[str, float],
    *,
    model: mujoco.MjModel,
    data_live: mujoco.MjData,
    data_scratch: mujoco.MjData,
    site_id: int,
    ik: ToolIK,
    gripper_range: tuple[float, float],
    table_z: float,
    target_xy: np.ndarray | None,
    finger_yaw: float | None = None,
    est_width_m: float = 0.042,
    apply_jaw_offset: bool = False,
    z_override: float | None = None,
    min_z_floor: float | None = None,
    grip_override: float | None = None,
    cached_ik_lr: dict[str, float] | None = None,
    steer_cfg: ResidualSteerConfig | None = None,
    refine_cfg: GraspRefineConfig | None = None,
) -> tuple[dict[str, float], float, dict[str, float] | None]:
    """Blend a small, capped residual IK nudge onto SmolVLA's action while preserving VLA Z.

    Returns ``(action, alpha_used, ik_lr_used)``. Pass ``cached_ik_lr`` on intermediate ticks
    to update IK at 10 Hz while blending smoothly at 30 Hz.
    """
    steer_cfg = ResidualSteerConfig() if steer_cfg is None else steer_cfg
    refine_cfg = GraspRefineConfig() if refine_cfg is None else refine_cfg
    act = dict(vla_act)
    alpha_used = 0.0
    ik_lr_used = cached_ik_lr

    if steer_cfg.enabled and target_xy is not None:
        ee_xyz = np.array(data_live.site_xpos[site_id], dtype=np.float64)

        fyaw = (
            math.atan2(float(target_xy[1]), float(target_xy[0]))
            if finger_yaw is None
            else float(finger_yaw)
        )
        goal_xy = (
            apply_so101_jaw_offset(
                np.asarray(target_xy[:2], dtype=np.float64), fyaw, est_width_m, refine_cfg
            )
            if apply_jaw_offset
            else np.asarray(target_xy[:2], dtype=np.float64)
        )

        xy_err = float(np.linalg.norm(ee_xyz[:2] - goal_xy))
        z_err = abs(float(ee_xyz[2]) - float(z_override)) if z_override is not None else 0.0
        floor_err = max(0.0, float(min_z_floor) - float(ee_xyz[2])) if min_z_floor is not None else 0.0
        alpha = compute_steering_alpha(max(xy_err, z_err, floor_err), steer_cfg)
        if alpha > 0.0:
            if ik_lr_used is None:
                vla_xyz = fk_from_lerobot_action(model, data_scratch, site_id, act, gripper_range)
                min_safe_z = table_z + steer_cfg.table_safety_z_margin_m
                if min_z_floor is not None:
                    min_safe_z = max(min_safe_z, float(min_z_floor))
                goal_z = float(max(min_safe_z, vla_xyz[2] if z_override is None else z_override))
                goal_xyz = np.array([goal_xy[0], goal_xy[1], goal_z], dtype=np.float64)
                q_vla = to_sim(act, gripper_range)[:5]
                try:
                    res = ik.solve(goal_xyz, finger_yaw=fyaw, q_start=q_vla, max_tilt_override=32.0)
                except mink.exceptions.MinkError:
                    res = None
                if res is not None and res.pos_err_m < 0.035:
                    ik_lr_used = to_lerobot(np.append(res.q, 0.0), gripper_range)
            if ik_lr_used is not None:
                pos_keys = ARM_KEYS[:4]
                pos_deltas = {k: alpha * (ik_lr_used[k] - act[k]) for k in pos_keys}
                max_pos = max((abs(v) for v in pos_deltas.values()), default=0.0)
                pos_scale = (
                    min(1.0, steer_cfg.max_residual_deg / max_pos) if max_pos > 1e-6 else 1.0
                )
                for k in pos_keys:
                    cand = act[k] + pos_deltas[k] * pos_scale
                    act[k] = float(
                        cur_lr[k]
                        + np.clip(cand - cur_lr[k], -steer_cfg.max_step_deg, steer_cfg.max_step_deg)
                    )
                rk = ARM_KEYS[4]
                roll_delta = float(
                    np.clip(
                        alpha * (ik_lr_used[rk] - act[rk]),
                        -steer_cfg.max_residual_deg,
                        steer_cfg.max_residual_deg,
                    )
                )
                cand_r = act[rk] + roll_delta
                act[rk] = float(
                    cur_lr[rk]
                    + np.clip(cand_r - cur_lr[rk], -steer_cfg.max_step_deg, steer_cfg.max_step_deg)
                )
                alpha_used = alpha

    if grip_override is not None:
        act["gripper.pos"] = float(grip_override)
    return act, alpha_used, ik_lr_used
