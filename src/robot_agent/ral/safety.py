"""OpenRAL-Lite SafetyKernel, residual visual IK steering, servo gate, and execution budget.

Architectural separation:
- ``residual_steer`` (our InteractVLA-inspired bridge): blends a small, distance-scaled,
  capped IK nudge onto SmolVLA's base joint action, fading to zero inside a 6 mm deadband.
- ``SafetyKernel`` (OpenRAL pattern: "Policy proposes, Safety disposes"): rejects non-finite
  actions, enforces smooth per-tick joint step limits, enforces tabletop & path-clearance
  Z floors via FK (even when steering is off or alpha == 0), and applies gripper overrides.
- ``ServoGraspGate``: hysteresis-guarded hardware grasp verifier from servo signals only.
- ``ExecutionBudget``: deterministic step budget and goal-gated end-effector settle detector.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import mink
import mujoco
import numpy as np

from robot_agent.kinematics.ik import ToolIK
from robot_agent.ral.contracts import BudgetMiss, GraspState, SafetyVerdict
from robot_agent.sim.units import JOINT_NAMES, to_lerobot, to_sim

ARM_KEYS: tuple[str, ...] = tuple(f"{name}.pos" for name in JOINT_NAMES[:5])


@dataclass(frozen=True)
class SteerConfig:
    """Tuning for gentle residual XY/Z/yaw IK steering on top of SmolVLA."""

    enabled: bool = True
    far_alpha: float = 0.72          # assist ceiling when policy drifts far off-target (>= near_dist_m)
    near_alpha: float = 0.60         # fine-alignment weight near the target (at peak_dist_m)
    deadband_m: float = 0.006        # fade to zero within 6 mm (SmolVLA keeps 100%)
    near_dist_m: float = 0.090       # error distance at which assist reaches far_alpha
    peak_dist_m: float = 0.025       # error distance at which assist reaches near_alpha
    max_residual_deg: float = 45.0   # spatial residual cap (SafetyKernel limits per-tick velocity)


@dataclass(frozen=True)
class SafetyConfig:
    """Hardware-level limits enforced by SafetyKernel on every control tick."""

    max_step_free_deg: float = 12.0       # normal joint step clamp per control tick
    max_step_carry_deg: float = 6.0       # low-jerk carry clamp (prevents mid-air drops)
    table_safety_margin_m: float = 0.007  # universal hardware tabletop clearance


def compute_steering_alpha(err_m: float, cfg: SteerConfig) -> float:
    """Smoothly scale residual steering weight with 3D error, fading to 0 inside deadband."""
    if not cfg.enabled or err_m <= cfg.deadband_m:
        return 0.0
    if err_m >= cfg.near_dist_m:
        return float(cfg.far_alpha)
    peak_m = float(
        np.clip(
            cfg.peak_dist_m,
            cfg.deadband_m + 1e-4,
            max(cfg.deadband_m + 2e-4, cfg.near_dist_m - 1e-4),
        )
    )
    if err_m <= peak_m:
        t = (err_m - cfg.deadband_m) / max(1e-6, peak_m - cfg.deadband_m)
        return float(t * cfg.near_alpha)
    t = (err_m - peak_m) / max(1e-6, cfg.near_dist_m - peak_m)
    return float(cfg.near_alpha * (1.0 - t) + cfg.far_alpha * t)


def fk_from_action(
    model: mujoco.MjModel,
    data_scratch: mujoco.MjData,
    site_id: int,
    action: dict[str, float],
    gripper_range: tuple[float, float],
) -> np.ndarray:
    """Compute world XYZ of ``gripperframe`` for a LeRobot action without mutating live sim."""
    q_rad = to_sim(action, gripper_range)
    for idx, name in enumerate(JOINT_NAMES):
        aid = model.actuator(name).id
        low, high = model.actuator_ctrlrange[aid]
        jid = model.joint(name).id
        data_scratch.qpos[model.jnt_qposadr[jid]] = float(np.clip(q_rad[idx], low, high))
    mujoco.mj_kinematics(model, data_scratch)
    return np.array(data_scratch.site_xpos[site_id], dtype=np.float64)


def close_ramp_schedule(
    open_cmd: float = 75.0,
    ramp_steps: int = 16,
    hold_steps: int = 14,
) -> tuple[float, ...]:
    """Smooth monotonic closing ramp plus closed dwell ticks to build clamping force."""
    ramp = list(np.linspace(float(open_cmd), 0.0, max(2, int(ramp_steps))))
    hold = [0.0] * max(0, int(hold_steps))
    return tuple(float(v) for v in (ramp + hold))


def residual_steer(
    vla_action: dict[str, float],
    current_action: dict[str, float],
    *,
    ee_xyz: np.ndarray,
    model: mujoco.MjModel,
    data_scratch: mujoco.MjData,
    site_id: int,
    ik: ToolIK,
    gripper_range: tuple[float, float],
    table_z: float,
    target_xyz: np.ndarray | None,
    yaw_rad: float | None = None,
    allow_flip: bool = True,
    min_z_floor: float | None = None,
    alpha_ceiling: float | None = None,
    max_residual_deg_override: float | None = None,
    cached_ik_lr: dict[str, float] | None = None,
    steer_cfg: SteerConfig | None = None,
    safety_cfg: SafetyConfig | None = None,
) -> tuple[dict[str, float], float, dict[str, float] | None]:
    """Blend a capped residual IK nudge onto SmolVLA's action toward ``target_xyz``."""
    scfg = SteerConfig() if steer_cfg is None else steer_cfg
    kcfg = SafetyConfig() if safety_cfg is None else safety_cfg
    proposed = dict(vla_action)
    if not scfg.enabled or target_xyz is None or (alpha_ceiling is not None and alpha_ceiling <= 0.0):
        return proposed, 0.0, cached_ik_lr

    goal = np.asarray(target_xyz, dtype=np.float64)
    min_safe_z = float(table_z) + kcfg.table_safety_margin_m
    if min_z_floor is not None:
        min_safe_z = max(min_safe_z, float(min_z_floor))

    xy_err = float(np.linalg.norm(ee_xyz[:2] - goal[:2]))
    z_err = abs(float(ee_xyz[2]) - float(goal[2])) if len(goal) >= 3 else 0.0
    floor_err = max(0.0, min_safe_z - float(ee_xyz[2]))
    alpha = compute_steering_alpha(max(xy_err, z_err, floor_err), scfg)
    if alpha_ceiling is not None:
        # Scale by VLM-chosen assist level while keeping deadband fade-to-zero intact
        alpha = min(float(alpha_ceiling), alpha * (float(alpha_ceiling) / max(1e-6, scfg.near_alpha)))
    if alpha <= 0.0:
        return proposed, 0.0, cached_ik_lr

    ik_lr = cached_ik_lr
    if ik_lr is None:
        vla_xyz = fk_from_action(model, data_scratch, site_id, proposed, gripper_range)
        goal_z = float(max(min_safe_z, goal[2] if len(goal) >= 3 else vla_xyz[2]))
        goal_xyz = np.array([goal[0], goal[1], goal_z], dtype=np.float64)
        fyaw = math.atan2(float(goal[1]), float(goal[0])) if yaw_rad is None else float(yaw_rad)
        q_seed = to_sim(current_action, gripper_range)[:5]
        try:
            res = ik.solve(
                goal_xyz,
                finger_yaw=fyaw,
                q_start=q_seed,
                allow_flip=allow_flip,
                max_tilt_override=32.0,
            )
        except mink.exceptions.MinkError:
            res = None
        if res is not None and res.ok and res.pos_err_m < 0.035:
            ik_lr = to_lerobot(np.append(res.q, 0.0), gripper_range)

    if ik_lr is None:
        return proposed, 0.0, None

    res_cap = float(scfg.max_residual_deg if max_residual_deg_override is None else max_residual_deg_override)
    pos_keys = ARM_KEYS[:4]
    pos_deltas = {k: alpha * (ik_lr[k] - proposed[k]) for k in pos_keys}
    max_pos = max((abs(v) for v in pos_deltas.values()), default=0.0)
    scale = min(1.0, res_cap / max_pos) if max_pos > 1e-6 else 1.0
    for k in pos_keys:
        proposed[k] = float(proposed[k] + pos_deltas[k] * scale)
    rk = ARM_KEYS[4]
    roll_delta = float(np.clip(alpha * (ik_lr[rk] - proposed[rk]), -res_cap, res_cap))
    proposed[rk] = float(proposed[rk] + roll_delta)
    return proposed, alpha, ik_lr


class SafetyKernel:
    """Deny-by-default action filter enforcing finiteness, step limits, and FK Z floors."""

    def __init__(self, cfg: SafetyConfig | None = None) -> None:
        self.cfg = SafetyConfig() if cfg is None else cfg

    def filter(
        self,
        proposed: dict[str, float],
        current: dict[str, float],
        *,
        alpha: float = 0.0,
        smooth_carry: bool = False,
        grip_cmd: float | None = None,
        model: mujoco.MjModel | None = None,
        data_scratch: mujoco.MjData | None = None,
        site_id: int | None = None,
        gripper_range: tuple[float, float] | None = None,
        table_z: float | None = None,
        min_z_floor: float | None = None,
    ) -> SafetyVerdict:
        """Validate, step-clamp, FK-check Z floors, and apply explicit gripper override."""
        step_cap = self.cfg.max_step_carry_deg if smooth_carry else self.cfg.max_step_free_deg
        out = dict(current)
        clamped = False
        reason = "ok"

        for k in ARM_KEYS:
            val = float(proposed.get(k, current[k]))
            if not math.isfinite(val):
                clamped = True
                reason = "non_finite"
                continue
            delta = val - float(current[k])
            if abs(delta) > step_cap:
                clamped = True
                reason = "carry_clamp" if smooth_carry else "step_clamp"
                out[k] = float(current[k] + np.clip(delta, -step_cap, step_cap))
            else:
                out[k] = val

        if grip_cmd is not None and math.isfinite(float(grip_cmd)):
            out["gripper.pos"] = float(np.clip(grip_cmd, 0.0, 100.0))
        else:
            raw_g = float(proposed.get("gripper.pos", current["gripper.pos"]))
            out["gripper.pos"] = float(np.clip(raw_g, 0.0, 100.0)) if math.isfinite(raw_g) else float(current["gripper.pos"])

        # Hard FK Z-floor check (enforced even when steering is off or alpha == 0)
        if (
            model is not None
            and data_scratch is not None
            and site_id is not None
            and gripper_range is not None
            and table_z is not None
        ):
            req_z = float(table_z) + self.cfg.table_safety_margin_m
            if min_z_floor is not None:
                req_z = max(req_z, float(min_z_floor))
            cur_z = float(fk_from_action(model, data_scratch, site_id, current, gripper_range)[2])
            prop_z = float(fk_from_action(model, data_scratch, site_id, out, gripper_range)[2])
            # Reject downward motions that violate req_z (never block upward escape if already below)
            if prop_z < req_z and prop_z < cur_z:
                safe_out = dict(current)
                safe_out["gripper.pos"] = out["gripper.pos"]
                for frac in (0.75, 0.5, 0.25, 0.0):
                    cand = dict(out)
                    for k in ARM_KEYS:
                        cand[k] = float(current[k] + frac * (out[k] - current[k]))
                    cand_z = float(fk_from_action(model, data_scratch, site_id, cand, gripper_range)[2])
                    if cand_z >= req_z or cand_z >= cur_z - 1e-4:
                        safe_out = cand
                        break
                out = safe_out
                clamped = True
                reason = "z_floor_clamp"

        return SafetyVerdict(action=out, alpha=float(alpha), clamped=clamped, reason=reason)


class ServoGraspGate:
    """Hardware-only grasp verifier using gripper servo command, actual position, and force."""

    def __init__(
        self,
        *,
        open_thresh: float = 25.0,
        hold_gap_thresh: float = 3.2,
        hold_force_thresh: float = 0.12,
        confirm_ticks: int = 3,
    ) -> None:
        self.open_thresh = float(open_thresh)
        self.hold_gap_thresh = float(hold_gap_thresh)
        self.hold_force_thresh = float(hold_force_thresh)
        self.confirm_ticks = int(confirm_ticks)
        self._hold_streak = 0
        self._empty_streak = 0
        self.state = GraspState.OPEN

    def reset(self) -> None:
        self._hold_streak = 0
        self._empty_streak = 0
        self.state = GraspState.OPEN

    def update(self, cmd: float, actual: float, force: float) -> GraspState:
        """Classify gripper state purely from servo readings with 1-tick dip hysteresis."""
        if float(cmd) >= self.open_thresh and (
            self.state != GraspState.HOLDING or float(actual) >= self.open_thresh
        ):
            self._hold_streak = 0
            self._empty_streak = 0
            self.state = GraspState.OPEN
            return self.state

        gap = float(actual) - float(cmd)
        holding_now = gap >= self.hold_gap_thresh and abs(float(force)) >= self.hold_force_thresh
        if holding_now:
            self._hold_streak += 1
            self._empty_streak = 0
            if self._hold_streak >= self.confirm_ticks:
                self.state = GraspState.HOLDING
            elif self.state not in (GraspState.HOLDING, GraspState.EMPTY):
                self.state = GraspState.CLOSING
        else:
            self._empty_streak += 1
            self._hold_streak = 0
            if self._empty_streak >= self.confirm_ticks:
                self.state = GraspState.EMPTY
            elif self.state not in (GraspState.HOLDING, GraspState.EMPTY):
                self.state = GraspState.CLOSING
        return self.state


class ExecutionBudget:
    """Bounded step counter and goal-aware end-effector settle detector."""

    def __init__(self, max_steps: int, *, settle_tol_m: float = 0.0015, settle_ticks: int = 6) -> None:
        if max_steps < 1:
            raise ValueError(f"max_steps must be >= 1, got {max_steps}")
        self.max_steps = int(max_steps)
        self.settle_tol_m = float(settle_tol_m)
        self.settle_ticks = int(settle_ticks)
        self.steps = 0
        self._prev_ee: np.ndarray | None = None
        self._still_streak = 0

    def tick(
        self,
        ee_xyz: np.ndarray,
        *,
        allow_settle_after: int = 18,
        target_xyz: np.ndarray | None = None,
        goal_z_tol_m: float = 0.018,
        goal_xy_tol_m: float = 0.035,
        arrive_3d_tol_m: float | None = None,
    ) -> BudgetMiss | None:
        """Advance budget by one tick; return a BudgetMiss on arrival, settle, or deadline expiry."""
        self.steps += 1
        cur = np.asarray(ee_xyz, dtype=np.float64)
        if (
            target_xyz is not None
            and len(target_xyz) >= 3
            and arrive_3d_tol_m is not None
            and self.steps >= 10
            and float(np.linalg.norm(cur - target_xyz[:3])) <= float(arrive_3d_tol_m)
        ):
            return BudgetMiss("arrived", self.steps, "end-effector arrived within target tolerance")
        near_goal = True
        if target_xyz is not None and len(target_xyz) >= 3:
            xy_ok = float(np.linalg.norm(cur[:2] - target_xyz[:2])) <= float(goal_xy_tol_m)
            z_ok = float(cur[2]) <= float(target_xyz[2]) + float(goal_z_tol_m)
            near_goal = xy_ok and z_ok
        if self._prev_ee is not None and self.steps >= allow_settle_after and near_goal:
            if float(np.linalg.norm(cur - self._prev_ee)) < self.settle_tol_m:
                self._still_streak += 1
                if self._still_streak >= self.settle_ticks:
                    return BudgetMiss("settled", self.steps, "end-effector settled near target")
            else:
                self._still_streak = 0
        else:
            self._still_streak = 0
        self._prev_ee = cur.copy()
        if self.steps >= self.max_steps:
            return BudgetMiss("deadline_exceeded", self.steps, f"reached {self.max_steps} steps")
        return None
