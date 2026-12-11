"""Zero-privilege closed-loop evaluation: DeepSeek System 2 + SmolVLA + residual IK + Harness gripper.

Zero privileged inputs at runtime:
- Never reads ``ep.targets`` (DeepSeek reads only ``ep.instruction`` + camera images + servo state).
- Never reads ``catalog.resting_z_offset`` (SmolVLA drives Z descent; IK only nudges XY + yaw).
- Never reads ``PrivilegedState`` during control (only ``PackingScorer`` grades after steps).
- Harness controls only the gripper + ``ServoGraspChecker`` safety gates + gentle residual steering.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
from pathlib import Path
from typing import Any

import cv2
import mujoco
import numpy as np

from robot_agent.harness.gated_harness import (
    GateConfig,
    check_grasp_gate,
    check_transit_guard,
    check_wrist_identity_gate,
)
from robot_agent.harness.grasp_refiner import (
    GraspRefineConfig,
    close_ramp_schedule,
    estimate_wrist_grasp_yaw_and_width,
    pixel_to_table_xyz,
    tailored_open_cmd,
    wrist_servo_update_xy,
)
from robot_agent.harness.residual_steer import ResidualSteerConfig, residual_steer_action
from robot_agent.harness.vlm_retry import VLMRetryAdvisor
from robot_agent.kinematics.ik import ToolIK
from robot_agent.leaders.deepseek import DeepSeekPlanner
from robot_agent.leaders.smolvla import SmolVLAConfig, SmolVLALeader
from robot_agent.perception.depth_vision import (
    DEFAULT_DEPTH_MODEL,
    MetricDepthEstimator,
    lift_box_to_3d_with_depth,
)
from robot_agent.perception.gdino import GroundingDINOTool
from robot_agent.perception.qwen_vl import HybridGrounder, Qwen3VLGrounder
from robot_agent.sim.config import load_scene_config
from robot_agent.sim.follower import SimFollower
from robot_agent.sim.objects import load_catalog
from robot_agent.sim.servo_check import GraspState, ServoGraspChecker
from robot_agent.sim.state import PrivilegedState
from robot_agent.tasks.packing import PackingScorer, generate, load_packing_config
from robot_agent.viz.projection import ActionChunkProjector


def parse_items_from_instruction(instruction: str) -> list[str]:
    """Parse item names purely from the plain-English instruction text (never reads ep.targets)."""
    m = re.search(r"pack\s+(.*?)\s+into\s+the\s+box", instruction, flags=re.IGNORECASE)
    if not m:
        return []
    body = m.group(1)
    parts = re.split(r",|\band\b", body)
    items: list[str] = []
    for raw in parts:
        cleaned = re.sub(r"^\s*(the|a|an)\s+", "", raw.strip().lower()).strip(" .")
        if cleaned and cleaned not in items:
            items.append(cleaned)
    return items


def draw_overlay(
    scene_rgb: np.ndarray,
    wrist_rgb: np.ndarray,
    chunk_pts: np.ndarray | None,
    scene_box: dict[str, Any] | None,
    wrist_box: dict[str, Any] | None,
    hud_lines: list[str],
) -> np.ndarray:
    s = cv2.cvtColor(scene_rgb.copy(), cv2.COLOR_RGB2BGR)
    w = cv2.cvtColor(wrist_rgb.copy(), cv2.COLOR_RGB2BGR)
    if scene_box is not None:
        x1, y1, x2, y2 = [int(v) for v in scene_box["box_xyxy"]]
        cv2.rectangle(s, (x1, y1), (x2, y2), (0, 255, 120), 2)
        cv2.putText(
            s,
            f"{scene_box['label']} {scene_box['score']:.2f}",
            (x1, max(16, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 120),
            2,
        )
    if wrist_box is not None:
        x1, y1, x2, y2 = [int(v) for v in wrist_box["box_xyxy"]]
        cv2.rectangle(w, (x1, y1), (x2, y2), (255, 210, 0), 2)
        cv2.putText(
            w,
            f"WRIST: {wrist_box['label']} {wrist_box['score']:.2f}",
            (x1, max(16, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 210, 0),
            2,
        )
    if chunk_pts is not None and len(chunk_pts) > 0:
        n = len(chunk_pts)
        prev = None
        for idx, (px, py) in enumerate(chunk_pts):
            frac = idx / max(1, n - 1)
            col = (255, int(255 * (1 - frac)), int(255 * frac))
            pt = (int(px), int(py))
            if prev is not None:
                cv2.line(s, prev, pt, col, 2)
            cv2.circle(s, pt, 3, col, -1)
            prev = pt
    combo = np.hstack([s, w])
    cv2.rectangle(combo, (0, 0), (1280, 96), (18, 18, 22), -1)
    for idx, line in enumerate(hud_lines[:4]):
        cv2.putText(
            combo,
            line[:135],
            (12, 22 + idx * 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )
    return combo


def _choose_next_item_via_deepseek(
    ds: DeepSeekPlanner | None,
    instruction: str,
    remaining_items: list[str],
    t: float,
    obs: dict[str, Any],
    servo_state: GraspState,
    scene_dets: list[dict[str, Any]],
    history: list[str],
) -> tuple[str | None, str, str]:
    """Ask DeepSeek System 2 which remaining item from ep.instruction to pack next."""
    if not remaining_items:
        return None, "", "all items attempted"
    if ds is None:
        chosen = remaining_items[0]
        return chosen, f"Task: {instruction} Step: Move above the {chosen}.", "parsed-order"
    try:
        plan = ds.next_subtask(
            task_instruction=instruction,
            elapsed_s=t,
            joint_summary=f"remaining={remaining_items}; detections={scene_dets}",
            history=history[-4:],
            camera_images={"scene": obs["scene"], "wrist": obs["wrist"]},
            servo_summary=f"servo={servo_state.value}",
        )
        if plan.done:
            return None, plan.subtask, plan.reason
        low = plan.subtask.lower()
        for item in remaining_items:
            if item in low:
                return item, plan.subtask, plan.reason
        return remaining_items[0], plan.subtask, plan.reason
    except (OSError, RuntimeError, ValueError, KeyError) as exc:
        chosen = remaining_items[0]
        return chosen, f"Task: {instruction} Step: Move above the {chosen}.", f"fallback:{exc}"


def _pixel_to_plane_from_pose(
    cam_pos: np.ndarray,
    cam_rot: np.ndarray,
    fovy_deg: float,
    u: float,
    v: float,
    width: int,
    height: int,
    z_plane: float,
    *,
    bounds: tuple[float, float, float, float] = (0.06, 0.44, -0.32, 0.32),
) -> np.ndarray | None:
    """Intersect a saved camera pixel ray (u, v) with horizontal plane z = z_plane."""
    fovy = math.radians(float(fovy_deg))
    fy = (height / 2.0) / math.tan(fovy / 2.0)
    fx = fy
    ray_cam = np.array([(u - width / 2.0) / fx, -(v - height / 2.0) / fy, -1.0], dtype=np.float64)
    ray_cam /= np.linalg.norm(ray_cam)
    ray_w = np.asarray(cam_rot, dtype=np.float64).reshape(3, 3) @ ray_cam
    if abs(ray_w[2]) < 1e-6:
        return None
    s = (z_plane - float(cam_pos[2])) / float(ray_w[2])
    if s <= 0.0:
        return None
    pt = np.asarray(cam_pos, dtype=np.float64) + s * ray_w
    xmin, xmax, ymin, ymax = bounds
    if not (xmin <= pt[0] <= xmax and ymin <= pt[1] <= ymax):
        return None
    return pt


def run_zero_priv_seed(
    seed: int,
    out_prefix: Path,
    gdino: Any,
    smolvla_path: str,
    steer_cfg: ResidualSteerConfig,
    *,
    use_deepseek: bool = True,
    use_depth: bool = False,
    depth_est: MetricDepthEstimator | None = None,
    use_vlm_retry: bool = False,
    save_video: bool = True,
    n_action_steps: int = 10,
) -> dict[str, Any]:
    """Run one unseen packing episode with zero privileged inputs."""
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    scene_cfg, catalog, pack_cfg = load_scene_config(), load_catalog(), load_packing_config()
    ep = generate(seed, catalog=catalog, task_cfg=pack_cfg)
    follower = SimFollower(scene_cfg, items=ep.items, catalog=catalog)
    follower.reset()
    # PrivilegedState is ONLY passed to PackingScorer for end-of-episode grading, never to control.
    pstate = PrivilegedState(follower.model, follower.data)
    scorer = PackingScorer(ep, catalog=catalog, hold_s=pack_cfg.hold_s)

    table_z = float(scene_cfg.table.height)
    generic_proj_z = table_z + 0.020  # single generic tabletop projection plane (no catalog lookup)
    ik = ToolIK(follower.model, max_pos_err_m=0.025, max_tilt_deg=32.0, max_iters=35)
    data_scratch = mujoco.MjData(follower.model)
    scene_cam = scene_cfg.cameras["scene"].name_in_model or "scene"
    wrist_cam = scene_cfg.cameras["wrist"].name_in_model or "wrist_cam"
    proj = ActionChunkProjector(follower.model, follower.gripper_range, camera=scene_cam)
    vla = SmolVLALeader(
        follower.get_observation,
        ep.instruction,
        cfg=SmolVLAConfig(model_id=smolvla_path, n_action_steps=n_action_steps),
    )
    ds = (
        DeepSeekPlanner(api_key=os.environ.get("DEEPSEEK_API_KEY", ""))
        if use_deepseek and os.environ.get("DEEPSEEK_API_KEY")
        else None
    )
    retry_advisor = (
        VLMRetryAdvisor(api_key=os.environ.get("DEEPSEEK_API_KEY", ""))
        if use_vlm_retry and os.environ.get("DEEPSEEK_API_KEY")
        else None
    )
    smooth_carry_cfg = ResidualSteerConfig(
        enabled=steer_cfg.enabled,
        far_alpha=max(steer_cfg.far_alpha, 0.55),
        near_alpha=max(steer_cfg.near_alpha, 0.72),
        deadband_m=steer_cfg.deadband_m,
        near_dist_m=steer_cfg.near_dist_m,
        max_residual_deg=max(steer_cfg.max_residual_deg, 12.0),
        max_step_deg=6.0,
        table_safety_z_margin_m=steer_cfg.table_safety_z_margin_m,
    )
    servo = ServoGraspChecker()
    gate_cfg = GateConfig(wrist_min_score=0.22, wrist_max_offset_frac=0.45)
    refine_cfg = GraspRefineConfig(
        enable_wrist_servo=steer_cfg.enabled,
        enable_yaw_align=steer_cfg.enabled,
        enable_jaw_geometry=steer_cfg.enabled,
        enable_adaptive_retry=steer_cfg.enabled,
    )

    obs, t, dt = follower.get_observation(), 0.0, 1.0 / 30.0
    frames: list[np.ndarray] = []
    trace: list[dict[str, Any]] = []
    ds_logs: list[dict[str, Any]] = []
    grasp_attempts = grasp_passes = blocked_empty = retries = transit_aborts = 0
    alpha_samples: list[float] = []
    site_id = int(follower.model.site("gripperframe").id)
    last_scene_box = last_wrist_box = None
    gate_banner = "INIT"
    last_st = GraspState.OPEN

    def fk_ee() -> np.ndarray:
        return np.array(follower.data.site_xpos[site_id], dtype=np.float64)

    def run_vla_phase(
        subtask_text: str,
        n_steps: int,
        *,
        target_xy: np.ndarray | None = None,
        finger_yaw: float | None = None,
        est_width_m: float = 0.042,
        apply_jaw_offset: bool = False,
        z_override: float | None = None,
        min_z_floor: float | None = None,
        grip_override: float | None = None,
        grip_schedule: list[float] | None = None,
        check_transit: bool = False,
        stop_on_low_z: bool = False,
        steer_override: ResidualSteerConfig | None = None,
    ) -> tuple[bool, GraspState]:
        nonlocal obs, t, transit_aborts, gate_banner, last_st
        active_steer = steer_cfg if steer_override is None else steer_override
        vla.set_instruction(subtask_text)
        vla.reset()
        total = len(grip_schedule) if grip_schedule is not None else n_steps
        low_z_stall = 0
        prev_z = float(fk_ee()[2])
        cached_ik_lr: dict[str, float] | None = None
        for step_i in range(total):
            g_ov = grip_schedule[step_i] if grip_schedule is not None else grip_override
            vla_act = vla.get_action(t)
            cur_lr = follower.joint_observation()
            if step_i % 4 == 0:
                cached_ik_lr = None
            act, alpha_used, cached_ik_lr = residual_steer_action(
                vla_act,
                cur_lr,
                model=follower.model,
                data_live=follower.data,
                data_scratch=data_scratch,
                site_id=site_id,
                ik=ik,
                gripper_range=follower.gripper_range,
                table_z=table_z,
                target_xy=target_xy,
                finger_yaw=finger_yaw,
                est_width_m=est_width_m,
                apply_jaw_offset=apply_jaw_offset,
                z_override=z_override,
                min_z_floor=min_z_floor,
                grip_override=g_ov,
                cached_ik_lr=cached_ik_lr,
                steer_cfg=active_steer,
                refine_cfg=refine_cfg,
            )
            if alpha_used > 0.0:
                alpha_samples.append(alpha_used)
            follower.send_action(act)
            follower.step()
            obs = follower.get_observation()
            t += dt
            sig = follower.gripper_signals()
            st = servo.update(sig["cmd"], sig["actual"], sig["force"]).state
            last_st = st

            if check_transit:
                td = check_transit_guard(st)
                if not td.allowed:
                    transit_aborts += 1
                    gate_banner = td.reason
                    trace.append({"t": round(t, 1), "gate": "transit", "decision": td.reason})
                    return False, st

            if save_video:
                chunk = vla.last_chunk
                pc = proj.project_chunk(chunk) if chunk is not None else None
                pts = pc.pixels[pc.in_bounds] if pc is not None else None
                sc = scorer.score(pstate, t)
                hud = [
                    f"ZERO-PRIV | t={t:.1f}s | OK={sc.items_correct}/{len(ep.targets)} WRONG={sc.wrong_items} BOX_MOVED={sc.box_moved}",
                    f"S2: {subtask_text.split('Step:')[-1].strip() if 'Step:' in subtask_text else subtask_text}",
                    f"GATE: {gate_banner} | SERVO={st.value} | alpha={alpha_used:.2f}",
                    f"STATS: grasps={grasp_passes}/{grasp_attempts} blocked={blocked_empty} retries={retries}",
                ]
                frames.append(draw_overlay(obs["scene"], obs["wrist"], pts, last_scene_box, last_wrist_box, hud))

            # Stop Lower cleanly once SmolVLA brings the gripper into grasp height and settles
            if stop_on_low_z and step_i >= 18:
                cur_z = float(fk_ee()[2])
                if cur_z <= table_z + 0.036 and abs(cur_z - prev_z) < 0.0012:
                    low_z_stall += 1
                    if low_z_stall >= 6:
                        break
                else:
                    low_z_stall = 0
                prev_z = cur_z
        return True, st

    def _box_center_xy_from_det(bdet: dict[str, Any] | None, rim_h: float) -> np.ndarray | None:
        if bdet is None:
            return None
        bx1, by1, bx2, by2 = bdet["box_xyxy"]
        if (bx2 - bx1) < 65.0 or (by2 - by1) < 50.0:
            return None
        # Geometric 2D bbox midpoint projected at +0.65*rim_h has <0.7cm error (avoids rim parallax).
        u_mid = 0.5 * (float(bx1) + float(bx2))
        v_mid = 0.5 * (float(by1) + float(by2))
        pt_b = pixel_to_table_xyz(
            follower.model, follower.data, scene_cam, u_mid, v_mid, table_z + 0.65 * rim_h
        )
        return None if pt_b is None else pt_b[:2].copy()

    def _inside_detected_box(xy: np.ndarray | None, bxy: np.ndarray) -> bool:
        if xy is None:
            return False
        return abs(float(xy[0] - bxy[0])) < 0.085 and abs(float(xy[1] - bxy[1])) < 0.075

    def _mask_box_in_scene(rgb: np.ndarray, bdet: dict[str, Any] | None) -> np.ndarray:
        """Zero-privilege mask hiding the detected packing box when grounding tabletop items."""
        if bdet is None:
            return rgb
        h_img, w_img = rgb.shape[:2]
        x1, y1, x2, y2 = (round(float(v)) for v in bdet["box_xyxy"])
        x1, y1 = max(0, x1 - 4), max(0, y1 - 4)
        x2, y2 = min(w_img, x2 + 4), min(h_img, y2 + 4)
        if x2 <= x1 or y2 <= y1:
            return rgb
        out = rgb.copy()
        # Fill with median border color around the box (natural tabletop wood tone)
        rx1, ry1 = max(0, x1 - 12), max(0, y1 - 12)
        rx2, ry2 = min(w_img, x2 + 12), min(h_img, y2 + 12)
        patch = rgb[ry1:ry2, rx1:rx2]
        mask = np.ones(patch.shape[:2], dtype=bool)
        mask[y1 - ry1 : y2 - ry1, x1 - rx1 : x2 - rx1] = False
        fill = np.median(patch[mask], axis=0).astype(np.uint8) if np.any(mask) else np.array([170, 150, 125], dtype=np.uint8)
        out[y1:y2, x1:x2] = fill
        return out

    # Parse candidate items purely from plain-English ep.instruction
    remaining = parse_items_from_instruction(ep.instruction)
    box_det = gdino.detect_single(obs["scene"], "box", camera="scene", t=t)
    box_rim_h = 0.075  # generic fallback rim clearance if depth disabled
    if box_det is not None and use_depth and depth_est is not None:
        dmap_box = depth_est.predict(obs["scene"])
        d3d_box = lift_box_to_3d_with_depth(
            dmap_box, box_det["box_xyxy"], follower.model, follower.data, scene_cam, table_z
        )
        if d3d_box is not None:
            box_rim_h = float(np.clip(d3d_box.height_above_table_m, 0.055, 0.11))
    b_init = _box_center_xy_from_det(box_det, box_rim_h)
    box_xy = b_init if b_init is not None else np.array([0.22, -0.18], dtype=np.float64)
    box_slots = [(0.0, 0.0), (0.022, 0.018), (-0.018, 0.018), (0.018, -0.018)]
    placed_count = 0

    max_turns = max(1, len(remaining) + 2)
    for _turn in range(max_turns):
        if not remaining:
            break
        scene_dets = gdino.detect(obs["scene"], remaining + ["box"], camera="scene", t=t)
        label, _, ds_reason = _choose_next_item_via_deepseek(
            ds,
            ep.instruction,
            remaining,
            t,
            obs,
            last_st,
            scene_dets,
            [d["subtask"] for d in ds_logs],
        )
        if label is None:
            ds_logs.append({"t": round(t, 1), "subtask": "DONE", "reason": ds_reason})
            break
        remaining.remove(label)
        ds_logs.append({"t": round(t, 1), "subtask": f"Pick {label}", "reason": ds_reason})

        # Overhead target grounding with detected packing box masked out
        det = gdino.detect_single(_mask_box_in_scene(obs["scene"], box_det), label, camera="scene", t=t)
        last_scene_box = det
        obj_xy: np.ndarray | None = None
        est_height_m: float | None = None
        proj_z = generic_proj_z
        if det is not None:
            if use_depth and depth_est is not None:
                dmap = depth_est.predict(obs["scene"])
                d3d = lift_box_to_3d_with_depth(
                    dmap, det["box_xyxy"], follower.model, follower.data, scene_cam, table_z
                )
                if d3d is not None:
                    est_height_m = d3d.height_above_table_m
                    proj_z = float(
                        np.clip(table_z + 0.30 * est_height_m, table_z + 0.008, table_z + 0.025)
                    )
                    proj_pt_d = pixel_to_table_xyz(
                        follower.model,
                        follower.data,
                        scene_cam,
                        det["center_px"][0],
                        det["center_px"][1],
                        proj_z,
                    )
                    obj_xy = d3d.xyz[:2].copy() if proj_pt_d is None else proj_pt_d[:2].copy()
            if obj_xy is None:
                proj_pt = pixel_to_table_xyz(
                    follower.model,
                    follower.data,
                    scene_cam,
                    det["center_px"][0],
                    det["center_px"][1],
                    generic_proj_z,
                )
                if proj_pt is not None:
                    obj_xy = proj_pt[:2].copy()
        if _inside_detected_box(obj_xy, box_xy):
            trace.append(
                {
                    "t": round(t, 1),
                    "obj": label,
                    "gate": "box_skip",
                    "reason": "SKIP: detected target already inside packing box",
                }
            )
            continue

        picked = False
        active_query = label
        retry_dx = retry_dy = retry_dz = retry_dyaw = 0.0
        vlm_ignore_wrist = False
        vlm_firm_mode = False
        retry_history: list[dict[str, Any]] = []
        for attempt in range(1, 4):
            if attempt > 1 and steer_cfg.enabled and not vlm_ignore_wrist:
                det_r = gdino.detect_single(
                    _mask_box_in_scene(obs["scene"], box_det), active_query, camera="scene", t=t
                )
                if det_r is not None:
                    last_scene_box = det_r
                    pr_xy = None
                    # Skip overhead depth on retries if the arm is occluding the object
                    arm_clear = obj_xy is None or float(np.linalg.norm(fk_ee()[:2] - obj_xy)) > 0.09
                    if use_depth and depth_est is not None and (est_height_m is None or arm_clear):
                        dmap_r = depth_est.predict(obs["scene"])
                        d3d_r = lift_box_to_3d_with_depth(
                            dmap_r, det_r["box_xyxy"], follower.model, follower.data, scene_cam, table_z
                        )
                        if d3d_r is not None:
                            est_height_m = d3d_r.height_above_table_m
                            proj_z = float(
                                np.clip(table_z + 0.30 * est_height_m, table_z + 0.008, table_z + 0.025)
                            )
                            pr_d = pixel_to_table_xyz(
                                follower.model,
                                follower.data,
                                scene_cam,
                                det_r["center_px"][0],
                                det_r["center_px"][1],
                                proj_z,
                            )
                            pr_xy = d3d_r.xyz[:2].copy() if pr_d is None else pr_d[:2].copy()
                    if pr_xy is None:
                        pr = pixel_to_table_xyz(
                            follower.model,
                            follower.data,
                            scene_cam,
                            det_r["center_px"][0],
                            det_r["center_px"][1],
                            proj_z,
                        )
                        if pr is not None:
                            pr_xy = pr[:2].copy()
                    if pr_xy is not None:
                        obj_xy = pr_xy + np.array([retry_dx, retry_dy], dtype=np.float64)

            # 1. Approach: SmolVLA moves above the object; residual IK gently steers XY only
            gate_banner = f"APPROACH {label} (try {attempt})"
            run_vla_phase(
                f"Task: {ep.instruction} Step: Move above the {label}.",
                65,
                target_xy=obj_xy,
                grip_override=80.0,
                steer_override=smooth_carry_cfg if vlm_firm_mode else None,
            )

            # 2. Wrist camera check + light wrist XY refinement
            wdet = gdino.detect_single(obs["wrist"], active_query, camera="wrist", t=t)
            last_wrist_box = wdet
            if steer_cfg.enabled and wdet is not None and obj_xy is not None and not vlm_ignore_wrist:
                for _ in range(2):
                    new_xy, err = wrist_servo_update_xy(
                        follower.model, follower.data, wrist_cam, wdet, proj_z, obj_xy, refine_cfg
                    )
                    if err < 0.008:
                        break
                    obj_xy = new_xy + np.array([retry_dx, retry_dy], dtype=np.float64)
                    run_vla_phase(
                        f"Task: {ep.instruction} Step: Move above the {label}.",
                        25,
                        target_xy=obj_xy,
                        grip_override=80.0,
                    )
                    wdet2 = gdino.detect_single(obs["wrist"], active_query, camera="wrist", t=t)
                    if wdet2 is not None:
                        wdet = wdet2
                        last_wrist_box = wdet
                    else:
                        break
            wd = check_wrist_identity_gate(wdet, target_label=label, cfg=gate_cfg)

            pre_scene_rgb = obs["scene"].copy()
            pre_wrist_rgb = obs["wrist"].copy()
            wcid = mujoco.mj_name2id(follower.model, mujoco.mjtObj.mjOBJ_CAMERA, wrist_cam)
            pre_wrist_cam_pos = (
                np.array(follower.data.cam_xpos[wcid], dtype=np.float64) if wcid >= 0 else None
            )
            pre_wrist_cam_rot = (
                np.array(follower.data.cam_xmat[wcid], dtype=np.float64).reshape(3, 3)
                if wcid >= 0
                else None
            )
            pre_wrist_fovy = float(follower.model.cam_fovy[wcid]) if wcid >= 0 else 60.0
            gate_banner = wd.reason
            trace.append({"t": round(t, 1), "obj": label, "attempt": attempt, "gate": "wrist_id", "allowed": wd.allowed, "reason": wd.reason})

            # Estimate narrow-axis yaw & visual width from wrist RGB crop
            est_width_m = refine_cfg.default_width_m
            fyaw: float | None = None
            if steer_cfg.enabled and obj_xy is not None:
                base_yaw = math.atan2(float(obj_xy[1]), float(obj_xy[0]))
                if wdet is not None and not vlm_ignore_wrist:
                    fyaw, est_width_m, _ = estimate_wrist_grasp_yaw_and_width(
                        obs["wrist"], wdet, follower.model, follower.data, wrist_cam, proj_z, base_yaw, refine_cfg
                    )
                else:
                    fyaw = base_yaw
                if retry_dyaw != 0.0:
                    fyaw = math.atan2(math.sin(fyaw + retry_dyaw), math.cos(fyaw + retry_dyaw))
                elif attempt == 3 and retry_advisor is None:
                    fyaw = math.atan2(math.sin(fyaw + math.pi / 2.0), math.cos(fyaw + math.pi / 2.0))

            open_cmd = tailored_open_cmd(est_width_m, refine_cfg) if steer_cfg.enabled else 80.0
            if steer_cfg.enabled and attempt >= 2:
                open_cmd = max(open_cmd, 74.0)
            # Optional RGB-depth-guided target Z (zero catalog privilege) + VLM dz retry nudge
            z_ov = None
            if use_depth and est_height_m is not None:
                z_ov = max(
                    table_z + 0.0072,
                    min(table_z + 0.024, table_z + 0.30 * est_height_m) + retry_dz,
                )
            elif retry_dz != 0.0:
                z_ov = max(table_z + 0.0072, table_z + 0.016 + retry_dz)

            # 3. Lower: SmolVLA drives Z descent (or RGB-depth Z if --use-depth); residual IK steers XY+yaw
            gate_banner = f"LOWER {label} ({'DEPTH Z' if z_ov is not None else 'VLA Z'})"
            lower_steer = smooth_carry_cfg if vlm_firm_mode else None
            run_vla_phase(
                f"Task: {ep.instruction} Step: Lower to the {label}.",
                60,
                target_xy=obj_xy,
                finger_yaw=fyaw,
                est_width_m=est_width_m,
                apply_jaw_offset=steer_cfg.enabled,
                z_override=z_ov,
                grip_override=open_cmd,
                stop_on_low_z=True,
                steer_override=lower_steer,
            )

            # 4. Close: Harness owns smooth gripper close while SmolVLA holds pose
            sched = close_ramp_schedule(open_cmd, refine_cfg)
            run_vla_phase(
                f"Task: {ep.instruction} Step: Close the gripper.",
                len(sched),
                target_xy=obj_xy,
                finger_yaw=fyaw,
                est_width_m=est_width_m,
                apply_jaw_offset=steer_cfg.enabled,
                z_override=z_ov,
                grip_schedule=sched,
                steer_override=lower_steer,
            )

            # 5. Lift: SmolVLA drives upward lift while Harness locks gripper closed
            _, st = run_vla_phase(
                f"Task: {ep.instruction} Step: Lift the {label}.",
                50,
                target_xy=obj_xy,
                finger_yaw=fyaw,
                grip_override=0.0,
            )
            grasp_attempts += 1
            gd = check_grasp_gate(st)
            gate_banner = gd.reason
            trace.append(
                {
                    "t": round(t, 1),
                    "obj": label,
                    "attempt": attempt,
                    "gate": "grasp",
                    "allowed": gd.allowed,
                    "reason": gd.reason,
                    "ee_z_cm": round((float(fk_ee()[2]) - table_z) * 100.0, 2),
                    "depth_h_cm": None if est_height_m is None else round(est_height_m * 100.0, 2),
                }
            )
            if gd.allowed:
                grasp_passes += 1
                picked = True
                break
            blocked_empty += 1
            retries += 1
            if use_vlm_retry and retry_advisor is not None and attempt < 3:
                adj = retry_advisor.advise(
                    target_label=label,
                    attempt=attempt,
                    failure_reason=gd.reason,
                    scene_rgb=pre_scene_rgb,
                    wrist_rgb=pre_wrist_rgb,
                    scene_box=last_scene_box,
                    wrist_box=last_wrist_box,
                    wrist_cam_rot=pre_wrist_cam_rot,
                    est_height_cm=None if est_height_m is None else est_height_m * 100.0,
                    prev_adjustments=retry_history,
                )
                retry_entry = {
                    "attempt": attempt,
                    "action": adj.action,
                    "uv_pct": None if adj.target_u_pct is None else [adj.target_u_pct, adj.target_v_pct],
                    "dz_cm": round(adj.dz_m * 100.0, 2),
                    "dyaw_deg": round(math.degrees(adj.dyaw_rad), 1),
                    "query_override": adj.query_override,
                    "reason": adj.reason,
                }
                retry_history.append(retry_entry)
                trace.append({"t": round(t, 1), "obj": label, "gate": "vlm_retry", **retry_entry})
                gate_banner = f"VLM_RETRY: {adj.reason[:65]}"
                if adj.action == "skip":
                    run_vla_phase(f"Task: {ep.instruction} Step: Open the gripper.", 15, grip_override=80.0)
                    break
                # Exact camera-ray projection of DeepSeek's 0-100 wrist grid point (no cm guessing)
                if (
                    adj.target_u_pct is not None
                    and adj.target_v_pct is not None
                    and pre_wrist_cam_pos is not None
                    and pre_wrist_cam_rot is not None
                ):
                    pt_r = _pixel_to_plane_from_pose(
                        pre_wrist_cam_pos,
                        pre_wrist_cam_rot,
                        pre_wrist_fovy,
                        adj.target_u_pct * 6.4,
                        adj.target_v_pct * 4.8,
                        640,
                        480,
                        proj_z,
                    )
                    if pt_r is not None and not _inside_detected_box(pt_r[:2], box_xy):
                        obj_xy = pt_r[:2].copy()
                        vlm_ignore_wrist = True
                else:
                    retry_dx = float(np.clip(0.5 * retry_dx + adj.dx_m, -0.015, 0.015))
                    retry_dy = float(np.clip(0.5 * retry_dy + adj.dy_m, -0.015, 0.015))
                if adj.dz_m <= -0.004:
                    vlm_firm_mode = True
                retry_dz = float(np.clip(retry_dz + adj.dz_m, -0.012, 0.006))
                retry_dyaw = float(
                    math.atan2(
                        math.sin(retry_dyaw + adj.dyaw_rad),
                        math.cos(retry_dyaw + adj.dyaw_rad),
                    )
                )
                if adj.query_override:
                    active_query = adj.query_override
            run_vla_phase(f"Task: {ep.instruction} Step: Open the gripper.", 20, grip_override=80.0)

        if not picked:
            continue

        # 6. Transfer + Release: SmolVLA moves over box & lowers; Harness holds grip + rim clearance floor
        box_det_live = None
        if float(np.linalg.norm(fk_ee()[:2] - box_xy)) > 0.14:
            box_det_live = gdino.detect_single(obs["scene"], "box", camera="scene", t=t)
            b_live = _box_center_xy_from_det(box_det_live, box_rim_h)
            if b_live is not None:
                box_xy = b_live
                box_det = box_det_live
        transit_z_floor = table_z + box_rim_h + 0.055 if steer_cfg.enabled else None
        release_z_floor = table_z + box_rim_h + 0.012 if steer_cfg.enabled else None
        sx, sy = box_slots[placed_count % len(box_slots)]
        place_xy = np.array([box_xy[0] + sx, box_xy[1] + sy], dtype=np.float64)
        # First rise cleanly above the box rim before swinging laterally over the box
        if steer_cfg.enabled:
            run_vla_phase(
                f"Task: {ep.instruction} Step: Lift the {label}.",
                25,
                target_xy=fk_ee()[:2].copy(),
                min_z_floor=transit_z_floor,
                grip_override=0.0,
                steer_override=smooth_carry_cfg,
            )
        ok, _ = run_vla_phase(
            f"Task: {ep.instruction} Step: Move over the box.",
            75,
            target_xy=place_xy,
            min_z_floor=transit_z_floor,
            grip_override=0.0,
            check_transit=True,
            steer_override=smooth_carry_cfg,
        )
        if not ok:
            run_vla_phase(f"Task: {ep.instruction} Step: Open the gripper.", 20, grip_override=80.0)
            continue

        # Smoothly finish centering inside the detected box interior before lowering/opening
        drop_steer = smooth_carry_cfg
        if steer_cfg.enabled and float(np.linalg.norm(fk_ee()[:2] - place_xy)) > 0.016:
            ok, _ = run_vla_phase(
                f"Task: {ep.instruction} Step: Move over the box.",
                45,
                target_xy=place_xy,
                min_z_floor=transit_z_floor,
                grip_override=0.0,
                check_transit=True,
                steer_override=smooth_carry_cfg,
            )
            if not ok:
                run_vla_phase(f"Task: {ep.instruction} Step: Open the gripper.", 20, grip_override=80.0)
                continue

        run_vla_phase(
            f"Task: {ep.instruction} Step: Lower into the box.",
            35,
            target_xy=place_xy,
            min_z_floor=release_z_floor,
            grip_override=0.0,
            steer_override=drop_steer,
        )
        run_vla_phase(
            f"Task: {ep.instruction} Step: Open the gripper.",
            25,
            target_xy=place_xy,
            min_z_floor=release_z_floor,
            grip_override=80.0,
            steer_override=drop_steer,
        )
        run_vla_phase(
            f"Task: {ep.instruction} Step: Back off.",
            35,
            target_xy=place_xy,
            min_z_floor=transit_z_floor,
            grip_override=80.0,
        )
        placed_count += 1
        sc = scorer.score(pstate, t)
        trace.append({"t": round(t, 1), "obj": label, "correct_so_far": sc.items_correct, "wrong": sc.wrong_items, "box_moved": sc.box_moved})

    sc = scorer.score(pstate, t)
    if save_video and frames:
        mp4, raw_mp4 = str(out_prefix) + ".mp4", str(out_prefix) + "_raw.mp4"
        vw = cv2.VideoWriter(raw_mp4, cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (1280, 480))
        for fr in frames:
            vw.write(fr)
        vw.release()
        os.system(
            f"ffmpeg -y -loglevel error -i {raw_mp4} -vcodec libx264 -pix_fmt yuv420p -crf 23 {mp4} && rm -f {raw_mp4}"
        )

    rep = {
        "seed": seed,
        "instruction": ep.instruction,
        "steer_enabled": steer_cfg.enabled,
        "mean_alpha": round(float(np.mean(alpha_samples)), 3) if alpha_samples else 0.0,
        "correct": sc.items_correct,
        "total": len(ep.targets),
        "wrong": sc.wrong_items,
        "box_moved": sc.box_moved,
        "grasp_passes": grasp_passes,
        "grasp_attempts": grasp_attempts,
        "blocked_empty_drops": blocked_empty,
        "retries": retries,
        "transit_aborts": transit_aborts,
        "frames": len(frames),
        "deepseek_logs": ds_logs,
        "trace": trace,
    }
    Path(str(out_prefix) + ".json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(
        f"ZERO_PRIV SEED={seed} | steer={steer_cfg.enabled} mean_alpha={rep['mean_alpha']} | "
        f"correct={sc.items_correct}/{len(ep.targets)} wrong={sc.wrong_items} box_moved={sc.box_moved} | "
        f"grasps={grasp_passes}/{grasp_attempts} retries={retries}",
        flush=True,
    )
    return rep


def main() -> None:
    ap = argparse.ArgumentParser(description="Zero-privilege SmolVLA + residual IK + Harness-gripper eval.")
    ap.add_argument("--seeds", type=str, default="10000,10001,10002")
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--gdino", type=str, default="Qwen/Qwen3-VL-4B-Instruct")
    ap.add_argument("--smolvla", type=str, default="/data/checkpoints/smolvla_stage2_full/checkpoints/008500/pretrained_model")
    ap.add_argument("--steer", action="store_true", help="Enable gentle residual XY/yaw IK steering.")
    ap.add_argument("--use-depth", action="store_true", help="Lift 2D boxes with Depth Anything V2 Metric Indoor.")
    ap.add_argument("--depth-model", type=str, default=DEFAULT_DEPTH_MODEL)
    ap.add_argument("--vlm-retry", action="store_true", help="Ask DeepSeek VLM to visually adjust failed grasps.")
    ap.add_argument("--far-alpha", type=float, default=0.35)
    ap.add_argument("--near-alpha", type=float, default=0.60)
    ap.add_argument("--max-residual-deg", type=float, default=9.0)
    ap.add_argument("--n-action-steps", type=int, default=10)
    ap.add_argument("--no-deepseek", action="store_true")
    ap.add_argument("--no-video", action="store_true")
    args = ap.parse_args()

    steer_cfg = ResidualSteerConfig(
        enabled=args.steer,
        far_alpha=args.far_alpha,
        near_alpha=args.near_alpha,
        max_residual_deg=args.max_residual_deg,
    )
    if "qwen" in args.gdino.lower():
        qwen_g = Qwen3VLGrounder(model_id=args.gdino)
        fallback_path = Path("/data/checkpoints/gdino_ycb_ft")
        if fallback_path.exists():
            fb_g = GroundingDINOTool(model_id=str(fallback_path), box_threshold=0.22, text_threshold=0.22)
            gdino: Any = HybridGrounder(qwen_g, fb_g)
        else:
            gdino = qwen_g
    else:
        gdino = GroundingDINOTool(model_id=args.gdino, box_threshold=0.22, text_threshold=0.22)
    depth_est = MetricDepthEstimator(model_id=args.depth_model) if args.use_depth else None
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    reports = [
        run_zero_priv_seed(
            sd,
            out_dir / f"seed_{sd}",
            gdino,
            args.smolvla,
            steer_cfg,
            use_deepseek=not args.no_deepseek,
            use_depth=args.use_depth,
            depth_est=depth_est,
            use_vlm_retry=args.vlm_retry,
            save_video=not args.no_video,
            n_action_steps=args.n_action_steps,
        )
        for sd in seeds
    ]
    tot_correct = sum(r["correct"] for r in reports)
    tot_items = sum(r["total"] for r in reports)
    tot_wrong = sum(r["wrong"] for r in reports)
    tot_gpass = sum(r["grasp_passes"] for r in reports)
    tot_gatt = sum(r["grasp_attempts"] for r in reports)
    summary = {
        "steer_enabled": steer_cfg.enabled,
        "mean_alpha": round(float(np.mean([r["mean_alpha"] for r in reports])), 3) if reports else 0.0,
        "correct": tot_correct,
        "total": tot_items,
        "wrong": tot_wrong,
        "box_moved_seeds": sum(1 for r in reports if r["box_moved"]),
        "grasp_passes": tot_gpass,
        "grasp_attempts": tot_gatt,
        "grasp_rate": round(tot_gpass / max(1, tot_gatt), 3),
        "pack_rate": round(tot_correct / max(1, tot_items), 3),
        "per_seed": [
            {
                "seed": r["seed"],
                "correct": r["correct"],
                "total": r["total"],
                "wrong": r["wrong"],
                "box_moved": r["box_moved"],
                "grasp_passes": r["grasp_passes"],
                "grasp_attempts": r["grasp_attempts"],
                "mean_alpha": r["mean_alpha"],
            }
            for r in reports
        ],
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("ZERO_PRIV_SUMMARY:", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
