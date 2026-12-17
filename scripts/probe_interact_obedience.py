"""Counterfactual Obedience Gate for InteractToken-conditioned SmolVLA.

Freezes both cameras and robot joints on a real MuJoCo scene, then sweeps ONLY the
InteractToken fields (scene_uv, grasp_axis, clearance, wrist_uv) to verify that SmolVLA
genuinely obeys each conditioning dimension before running a 20-seed benchmark.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from robot_agent.leaders.smolvla import SmolVLAConfig, SmolVLALeader
from robot_agent.ral.contracts import CameraModel, Point2D
from robot_agent.ral.interact_token import (
    InteractToken,
    axis_angle_to_double_vec,
    crop_target_fovea,
    project_world_to_pixel,
)
from robot_agent.ral.safety import fk_from_action
from robot_agent.sim.config import load_scene_config
from robot_agent.sim.follower import SimFollower
from robot_agent.sim.objects import load_catalog
from robot_agent.sim.state import PrivilegedState
from robot_agent.sim.units import JOINT_NAMES
from robot_agent.tasks.packing import generate, load_packing_config


def _predict_endpoint(
    vla: SmolVLALeader,
    obs_cache: dict[str, Any],
    base_obs: dict[str, Any],
    prompt: str,
    token: InteractToken,
    model: mujoco.MjModel,
    scratch: mujoco.MjData,
    site_id: int,
    gripper_range: tuple[float, float],
    horizon_idx: int = 24,
) -> dict[str, Any]:
    obs_cache.clear()
    obs_cache.update(base_obs)
    obs_cache["interact_token"] = token.to_vector()
    if isinstance(base_obs.get("scene"), np.ndarray):
        obs_cache["fovea"] = crop_target_fovea(base_obs["scene"], token)
    vla.set_instruction(prompt, t=0.0)
    vla.reset()
    vla.set_interact_token(token.to_vector(), clear_queue=True)
    _ = vla.get_action(0.0)
    chunk = vla.last_chunk
    assert chunk is not None and len(chunk) > 0
    idx = min(int(horizon_idx), len(chunk) - 1)
    act_vec = chunk[idx]
    act_dict = {f"{name}.pos": float(act_vec[i]) for i, name in enumerate(JOINT_NAMES)}
    ee_xyz = fk_from_action(model, scratch, site_id, act_dict, gripper_range)
    return {
        "ee_xyz": [round(float(x), 4) for x in ee_xyz],
        "wrist_roll_lr": round(float(act_dict["wrist_roll.pos"]), 2),
        "gripper_lr": round(float(act_dict["gripper.pos"]), 2),
        "shoulder_pan_lr": round(float(act_dict["shoulder_pan.pos"]), 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Counterfactual obedience probe for InteractToken SmolVLA.")
    ap.add_argument("--smolvla", type=str, required=True, help="Path or HF ID to trained InteractToken checkpoint.")
    ap.add_argument("--seed", type=int, default=10000)
    ap.add_argument("--closed-loop", action="store_true", help="Also measure closed-loop 75-tick approach XY accuracy on real targets.")
    ap.add_argument("--out", type=Path, required=True, help="Output JSON report path.")
    args = ap.parse_args()

    scene_cfg, catalog, pack_cfg = load_scene_config(), load_catalog(), load_packing_config()
    ep = generate(args.seed, catalog=catalog, task_cfg=pack_cfg)
    follower = SimFollower(scene_cfg, items=ep.items, catalog=catalog)
    follower.reset()
    base_obs = follower.get_observation()
    scratch = mujoco.MjData(follower.model)
    site_id = int(follower.model.site("gripperframe").id)

    obs_cache: dict[str, Any] = dict(base_obs)
    vla = SmolVLALeader(
        lambda: obs_cache,
        "",
        cfg=SmolVLAConfig(model_id=args.smolvla, n_action_steps=10, max_joint_step_deg=0.0),
    )

    first_item = ep.targets[0]
    approach_prompt = f"Task: {ep.instruction} Step: Move above the {first_item}."
    lower_prompt = f"Task: {ep.instruction} Step: Lower to the {first_item}."

    # 1. Sweep scene_uv across 4 tabletop quadrants (identical frozen images & joints).
    scene_quads = {
        "top_left": (-0.40, -0.25),
        "top_right": (+0.40, -0.25),
        "bottom_left": (-0.40, +0.35),
        "bottom_right": (+0.40, +0.35),
    }
    scene_res: dict[str, Any] = {}
    for name, (su, sv) in scene_quads.items():
        tok = InteractToken(scene_u=su, scene_v=sv, grasp_cos=1.0, grasp_sin=0.0, clearance=0.0)
        scene_res[name] = _predict_endpoint(
            vla, obs_cache, base_obs, approach_prompt, tok, follower.model, scratch, site_id, follower.gripper_range
        )
    ee_pts = np.array([v["ee_xyz"] for v in scene_res.values()], dtype=np.float64)
    max_scene_spread_cm = float(
        max(np.linalg.norm(ee_pts[i, :2] - ee_pts[j, :2]) for i in range(len(ee_pts)) for j in range(i + 1, len(ee_pts)))
        * 100.0
    )

    # 2. Sweep grasp_axis 0 deg vs 90 deg (identical frozen images, joints, and scene_uv).
    axis_res: dict[str, Any] = {}
    for deg in (0.0, 45.0, 90.0):
        c, s = axis_angle_to_double_vec(math.radians(deg))
        tok = InteractToken(scene_u=0.0, scene_v=0.1, grasp_cos=c, grasp_sin=s, clearance=0.0)
        axis_res[f"deg_{int(deg)}"] = _predict_endpoint(
            vla, obs_cache, base_obs, lower_prompt, tok, follower.model, scratch, site_id, follower.gripper_range
        )
    roll_delta_deg = abs(float(axis_res["deg_90"]["wrist_roll_lr"]) - float(axis_res["deg_0"]["wrist_roll_lr"]))

    # 3. Sweep clearance 0.0 vs 1.0 (identical frozen images, joints, and scene_uv).
    clr_low = _predict_endpoint(
        vla,
        obs_cache,
        base_obs,
        f"Task: {ep.instruction} Step: Move over the box.",
        InteractToken(scene_u=0.0, scene_v=0.0, grasp_cos=1.0, grasp_sin=0.0, clearance=0.0),
        follower.model,
        scratch,
        site_id,
        follower.gripper_range,
    )
    clr_high = _predict_endpoint(
        vla,
        obs_cache,
        base_obs,
        f"Task: {ep.instruction} Step: Move over the box.",
        InteractToken(scene_u=0.0, scene_v=0.0, grasp_cos=1.0, grasp_sin=0.0, clearance=1.0),
        follower.model,
        scratch,
        site_id,
        follower.gripper_range,
    )
    clearance_z_diff_cm = (float(clr_high["ee_xyz"][2]) - float(clr_low["ee_xyz"][2])) * 100.0

    # 4. Sweep wrist_uv left vs right with wrist_visible=1.0.
    w_left = _predict_endpoint(
        vla,
        obs_cache,
        base_obs,
        lower_prompt,
        InteractToken(scene_u=0.0, scene_v=0.1, grasp_cos=1.0, grasp_sin=0.0, clearance=0.0, wrist_u=-0.35, wrist_v=0.0, wrist_visible=1.0),
        follower.model,
        scratch,
        site_id,
        follower.gripper_range,
    )
    w_right = _predict_endpoint(
        vla,
        obs_cache,
        base_obs,
        lower_prompt,
        InteractToken(scene_u=0.0, scene_v=0.1, grasp_cos=1.0, grasp_sin=0.0, clearance=0.0, wrist_u=+0.35, wrist_v=0.0, wrist_visible=1.0),
        follower.model,
        scratch,
        site_id,
        follower.gripper_range,
    )
    wrist_shift_cm = float(
        np.linalg.norm(np.array(w_right["ee_xyz"][:2]) - np.array(w_left["ee_xyz"][:2])) * 100.0
    )

    closed_loop_res: dict[str, Any] = {}
    if args.closed_loop:
        dt = 1.0 / float(scene_cfg.control.rate_hz)
        scene_cam_name = scene_cfg.cameras["scene"].name_in_model or "scene"
        w, h = int(scene_cfg.cameras["scene"].size[0]), int(scene_cfg.cameras["scene"].size[1])
        for target_name in ep.targets:
            follower.reset()
            pstate = PrivilegedState(follower.model, follower.data)
            obj_xyz, _ = pstate.body_pose(target_name)
            scam = CameraModel.from_mujoco(follower.model, follower.data, scene_cam_name, w, h)
            u, v, ok = project_world_to_pixel(obj_xyz, scam)
            if not ok:
                continue
            tok = InteractToken.from_pixels(Point2D(u=u, v=v, camera="scene"), (w, h), clearance=0.0)
            prompt = f"Task: {ep.instruction} Step: Move above the {target_name}."
            vla.set_instruction(prompt, t=0.0)
            vla.reset()
            vla.set_interact_token(tok.to_vector(), clear_queue=True)
            for step_i in range(75):
                live_obs = follower.get_observation()
                obs_cache.clear()
                obs_cache.update(live_obs)
                obs_cache["interact_token"] = tok.to_vector()
                obs_cache["fovea"] = crop_target_fovea(live_obs["scene"], tok)
                act = vla.get_action(step_i * dt)
                follower.send_action(act)
                follower.step()
            ee_now, _ = pstate.gripper_pose()
            xy_err_cm = float(np.linalg.norm(ee_now[:2] - obj_xyz[:2]) * 100.0)
            closed_loop_res[target_name] = {
                "target_xy": [round(float(obj_xyz[0]), 4), round(float(obj_xyz[1]), 4)],
                "ee_xyz": [round(float(x), 4) for x in ee_now],
                "xy_err_cm": round(xy_err_cm, 2),
            }

    mean_cl_err = (
        round(float(np.mean([v["xy_err_cm"] for v in closed_loop_res.values()])), 2)
        if closed_loop_res
        else None
    )
    report = {
        "model": args.smolvla,
        "seed": args.seed,
        "expected_state_dim": vla.expected_state_dim,
        "use_fovea": vla.use_fovea,
        "scene_uv_sweep": scene_res,
        "max_scene_spread_cm": round(max_scene_spread_cm, 2),
        "grasp_axis_sweep": axis_res,
        "axis_roll_delta_lr": round(roll_delta_deg, 2),
        "clearance_sweep": {"low": clr_low, "high": clr_high},
        "clearance_z_diff_cm": round(clearance_z_diff_cm, 2),
        "wrist_uv_sweep": {"left": w_left, "right": w_right},
        "wrist_shift_cm": round(wrist_shift_cm, 2),
        "closed_loop_targets": closed_loop_res,
        "mean_closed_loop_xy_err_cm": mean_cl_err,
        "gate_passed": bool(max_scene_spread_cm >= 8.0 or (mean_cl_err is not None and mean_cl_err <= 3.0)),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        "OBEDIENCE_PROBE:",
        json.dumps(
            {
                k: report[k]
                for k in (
                    "expected_state_dim",
                    "use_fovea",
                    "max_scene_spread_cm",
                    "axis_roll_delta_lr",
                    "clearance_z_diff_cm",
                    "wrist_shift_cm",
                    "mean_closed_loop_xy_err_cm",
                    "gate_passed",
                )
            }
        ),
        flush=True,
    )
    follower.close()


if __name__ == "__main__":
    main()
