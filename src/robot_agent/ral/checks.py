"""Fixed parameterized verification check library for the InteractToken harness.

All checks are zero-privilege (cameras, robot proprioception, and gripper servo load only).
System 2 selects thresholds at runtime; offline updates can add new checks without changing
the core harness loop.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from robot_agent.ral.contracts import GraspState, Point2D, SafetyVerdict
from robot_agent.ral.safety import SafetyKernel, ServoGraspGate


@dataclass(frozen=True)
class CheckThresholds:
    """Tunable thresholds for the fixed check library."""

    chunk0_guard_ticks: int = 16      # ignore chunk-0 gripper noise right after vla.reset()
    settle_window: int = 12           # consecutive ticks required to declare EE settled
    settle_tol_m: float = 0.0025      # max EE displacement across settle window (m)
    min_skill_ticks: int = 30         # minimum ticks before settle check can stop a skill
    min_close_ticks: int = 28         # minimum clamping dwell ticks before stop_on_holding
    wrist_center_tol_norm: float = 0.16  # max normalized distance from wrist image center
    box_edge_margin_px: int = 18      # min distance from image/box borders for safe release


def check_servo_grasp(
    servo: ServoGraspGate,
    gripper_signals: dict[str, float],
    *,
    step_in_skill: int,
    thresholds: CheckThresholds | None = None,
    ignore_transit_spike: bool = False,
) -> GraspState:
    """Update ``ServoGraspGate`` with optional chunk-0 gripper spike protection."""
    cfg = CheckThresholds() if thresholds is None else thresholds
    if ignore_transit_spike and step_in_skill < cfg.chunk0_guard_ticks:
        return servo.state
    return servo.update(
        cmd=float(gripper_signals["cmd"]),
        actual=float(gripper_signals["actual"]),
        force=float(gripper_signals["force"]),
    )


def check_ee_settled(
    ee_history: deque[np.ndarray],
    *,
    step_in_skill: int,
    thresholds: CheckThresholds | None = None,
    min_ticks_override: int | None = None,
) -> bool:
    """Return True once the end effector has settled (pure proprioceptive FK check)."""
    cfg = CheckThresholds() if thresholds is None else thresholds
    min_ticks = cfg.min_skill_ticks if min_ticks_override is None else int(min_ticks_override)
    if step_in_skill < min_ticks or len(ee_history) < cfg.settle_window:
        return False
    pts = list(ee_history)[-cfg.settle_window :]
    disp = float(np.linalg.norm(pts[-1] - pts[0]))
    return disp <= cfg.settle_tol_m


def check_wrist_centered(
    wrist_pt: Point2D | None,
    wrist_size: tuple[int, int],
    *,
    thresholds: CheckThresholds | None = None,
) -> bool:
    """Return True if the VLM-pointed target is close to the wrist camera center."""
    if wrist_pt is None:
        return False
    cfg = CheckThresholds() if thresholds is None else thresholds
    w, h = float(max(1, wrist_size[0])), float(max(1, wrist_size[1]))
    du = (float(wrist_pt.u) / w) - 0.5
    dv = (float(wrist_pt.v) / h) - 0.5
    return float(np.hypot(du, dv)) <= cfg.wrist_center_tol_norm


def check_box_margin(
    place_pt: Point2D | None,
    scene_size: tuple[int, int],
    *,
    thresholds: CheckThresholds | None = None,
) -> bool:
    """Verify the drop point stays safely inside image bounds with configured margin."""
    if place_pt is None:
        return False
    cfg = CheckThresholds() if thresholds is None else thresholds
    w, h = int(scene_size[0]), int(scene_size[1])
    m = int(cfg.box_edge_margin_px)
    return (m <= place_pt.u <= w - m) and (m <= place_pt.v <= h - m)


def apply_safety_hold(
    kernel: SafetyKernel,
    proposed: dict[str, float],
    current: dict[str, float],
    *,
    smooth_carry: bool = False,
    grip_cmd: float | None = None,
    min_z_floor: float | None = None,
    model: object | None = None,
    data_scratch: object | None = None,
    site_id: int | None = None,
    gripper_range: tuple[float, float] | None = None,
    table_z: float | None = None,
) -> SafetyVerdict:
    """Apply hard stop-and-hold safety filtering ONLY (alpha=0.0, zero joint steering)."""
    return kernel.filter(
        proposed,
        current,
        alpha=0.0,
        smooth_carry=smooth_carry,
        grip_cmd=grip_cmd,
        model=model,  # type: ignore[arg-type]
        data_scratch=data_scratch,  # type: ignore[arg-type]
        site_id=site_id,
        gripper_range=gripper_range,
        table_z=table_z,
        min_z_floor=min_z_floor,
    )
