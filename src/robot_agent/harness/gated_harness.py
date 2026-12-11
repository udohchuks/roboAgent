"""Step-gated harness: every transition is checked by perception + FK + ServoGraspChecker.

Rules (zero privileged simulator poses):
1. Approach gate: block `descend` until gripper FK XY is within `approach_xy_tol_m` of
   the perceived object center (from calibrated Grounding DINO projection).
2. Wrist identity gate: before `close`, confirm via the wrist camera (fine-tuned
   Grounding DINO) that the target object — not a neighbor — is under the jaws.
3. Grasp gate: block `transfer`/`lower`/`release` unless `ServoGraspChecker` reports
   `HOLDING` after `close` + `lift`. Never drop empty-handed into the basket.
4. Transit guard: abort `transfer` immediately if `ServoGraspChecker` flips to `DROPPED`
   while carrying an object toward the basket.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from robot_agent.sim.servo_check import GraspState


@dataclass(frozen=True)
class GateConfig:
    approach_xy_tol_m: float = 0.035
    max_pick_retries: int = 2
    pull_to_alpha: float = 0.70
    pull_to_cap_deg: float = 25.0
    wrist_min_score: float = 0.25
    wrist_max_offset_frac: float = 0.42


@dataclass(frozen=True)
class GateDecision:
    allowed: bool
    reason: str


def check_approach_gate(
    ee_xy: np.ndarray, target_xy: np.ndarray | None, cfg: GateConfig
) -> GateDecision:
    if target_xy is None:
        return GateDecision(False, "BLOCKED: object not detected by perception")
    err = float(np.linalg.norm(np.asarray(ee_xy[:2]) - np.asarray(target_xy[:2])))
    if err <= cfg.approach_xy_tol_m:
        return GateDecision(True, f"PASS: EE within {err*100:.1f}cm of perceived target")
    return GateDecision(False, f"WAIT: EE {err*100:.1f}cm > {cfg.approach_xy_tol_m*100:.1f}cm")


def check_wrist_identity_gate(
    wrist_target_det: dict | None,
    *,
    target_label: str,
    frame_wh: tuple[int, int] = (640, 480),
    cfg: GateConfig = GateConfig(),
) -> GateDecision:
    """Confirm the target object is visible near the gripper center in the wrist camera."""
    if wrist_target_det is None:
        return GateDecision(False, f"BLOCKED_WRIST: {target_label} not seen in wrist cam")
    score = float(wrist_target_det.get("score", 0.0))
    if score < cfg.wrist_min_score:
        return GateDecision(False, f"BLOCKED_WRIST: {target_label} score {score:.2f} < {cfg.wrist_min_score:.2f}")
    cx, cy = wrist_target_det.get("center_px", [frame_wh[0] / 2.0, frame_wh[1] / 2.0])
    dx = abs(float(cx) - frame_wh[0] * 0.5) / max(1.0, float(frame_wh[0]))
    dy = abs(float(cy) - frame_wh[1] * 0.55) / max(1.0, float(frame_wh[1]))
    off = math.hypot(dx, dy)
    if off > cfg.wrist_max_offset_frac:
        return GateDecision(False, f"BLOCKED_WRIST: {target_label} off-center ({off:.2f} > {cfg.wrist_max_offset_frac:.2f})")
    return GateDecision(True, f"PASS: wrist confirmed {target_label} (score={score:.2f}, off={off:.2f})")


def check_grasp_gate(servo_state: GraspState) -> GateDecision:
    if servo_state == GraspState.HOLDING:
        return GateDecision(True, "PASS: servo HOLDING object — transfer allowed")
    return GateDecision(False, f"BLOCKED_NO_GRASP: servo={servo_state.value} — basket drop forbidden")


def check_transit_guard(servo_state: GraspState) -> GateDecision:
    if servo_state == GraspState.DROPPED:
        return GateDecision(False, "ABORT_DROPPED_IN_TRANSIT: object slipped during transfer")
    return GateDecision(True, f"OK: transit servo={servo_state.value}")
