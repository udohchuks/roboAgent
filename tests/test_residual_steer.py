"""Unit tests for zero-privilege residual IK steering."""

from __future__ import annotations

import mujoco
import numpy as np
import pytest

from robot_agent.harness.residual_steer import (
    ResidualSteerConfig,
    compute_steering_alpha,
    fk_from_lerobot_action,
    residual_steer_action,
)
from robot_agent.kinematics.ik import ToolIK
from robot_agent.sim.config import load_scene_config
from robot_agent.sim.follower import SimFollower
from robot_agent.sim.objects import load_catalog
from robot_agent.tasks.packing import generate, load_packing_config


def test_steering_alpha_deadband_and_cap():
    cfg = ResidualSteerConfig(enabled=True, far_alpha=0.25, near_alpha=0.50, deadband_m=0.006)
    assert compute_steering_alpha(0.004, cfg) == 0.0
    assert 0.0 < compute_steering_alpha(0.025, cfg) == pytest.approx(0.50)
    assert compute_steering_alpha(0.10, cfg) == pytest.approx(0.25)
    assert compute_steering_alpha(0.03, ResidualSteerConfig(enabled=False)) == 0.0


def test_residual_steer_preserves_vla_z_and_caps_nudge():
    scene_cfg, catalog, pack_cfg = load_scene_config(), load_catalog(), load_packing_config()
    ep = generate(10001, catalog=catalog, task_cfg=pack_cfg)
    follower = SimFollower(scene_cfg, items=ep.items, catalog=catalog)
    follower.reset()
    table_z = float(scene_cfg.table.height)
    site_id = int(follower.model.site("gripperframe").id)
    ik = ToolIK(follower.model, max_pos_err_m=0.025, max_tilt_deg=32.0)
    scratch = mujoco.MjData(follower.model)

    cur_lr = follower.joint_observation()
    vla_act = dict(cur_lr)
    ee_start = fk_from_lerobot_action(follower.model, scratch, site_id, vla_act, follower.gripper_range)

    # Shift XY target by 3 cm while keeping VLA Z unchanged
    target_xy = ee_start[:2] + np.array([0.03, 0.0])
    cfg = ResidualSteerConfig(enabled=True, near_alpha=0.45, max_residual_deg=5.0)
    steered, alpha_used, _ = residual_steer_action(
        vla_act,
        cur_lr,
        model=follower.model,
        data_live=follower.data,
        data_scratch=scratch,
        site_id=site_id,
        ik=ik,
        gripper_range=follower.gripper_range,
        table_z=table_z,
        target_xy=target_xy,
        grip_override=80.0,
        steer_cfg=cfg,
    )
    assert alpha_used > 0.0
    assert steered["gripper.pos"] == pytest.approx(80.0)
    # Every arm joint residual is strictly bounded by max_residual_deg
    for k in ("shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos", "wrist_flex.pos", "wrist_roll.pos"):
        assert abs(steered[k] - vla_act[k]) <= cfg.max_residual_deg + 1e-6

    ee_after = fk_from_lerobot_action(follower.model, scratch, site_id, steered, follower.gripper_range)
    # Moved closer to target_xy while staying close to VLA's own Z height (no catalog height used)
    assert np.linalg.norm(ee_after[:2] - target_xy) < np.linalg.norm(ee_start[:2] - target_xy)
    assert abs(ee_after[2] - ee_start[2]) < 0.02


def test_residual_steer_applies_z_override_even_when_xy_centered():
    scene_cfg, catalog, pack_cfg = load_scene_config(), load_catalog(), load_packing_config()
    ep = generate(10001, catalog=catalog, task_cfg=pack_cfg)
    follower = SimFollower(scene_cfg, items=ep.items, catalog=catalog)
    follower.reset()
    table_z = float(scene_cfg.table.height)
    site_id = int(follower.model.site("gripperframe").id)
    ik = ToolIK(follower.model, max_pos_err_m=0.025, max_tilt_deg=32.0)
    scratch = mujoco.MjData(follower.model)

    cur_lr = follower.joint_observation()
    vla_act = dict(cur_lr)
    ee_start = fk_from_lerobot_action(follower.model, scratch, site_id, vla_act, follower.gripper_range)

    # Zero XY error, but z_override requests lowering by 3 cm
    cfg = ResidualSteerConfig(enabled=True, near_alpha=0.45, max_residual_deg=5.0)
    steered, alpha_used, _ = residual_steer_action(
        vla_act,
        cur_lr,
        model=follower.model,
        data_live=follower.data,
        data_scratch=scratch,
        site_id=site_id,
        ik=ik,
        gripper_range=follower.gripper_range,
        table_z=table_z,
        target_xy=ee_start[:2].copy(),
        z_override=float(ee_start[2] - 0.03),
        steer_cfg=cfg,
    )
    assert alpha_used > 0.0
    ee_after = fk_from_lerobot_action(follower.model, scratch, site_id, steered, follower.gripper_range)
    assert ee_after[2] < ee_start[2]


def test_residual_steer_enforces_min_z_floor_above_box_rim():
    scene_cfg, catalog, pack_cfg = load_scene_config(), load_catalog(), load_packing_config()
    ep = generate(10001, catalog=catalog, task_cfg=pack_cfg)
    follower = SimFollower(scene_cfg, items=ep.items, catalog=catalog)
    follower.reset()
    table_z = float(scene_cfg.table.height)
    site_id = int(follower.model.site("gripperframe").id)
    ik = ToolIK(follower.model, max_pos_err_m=0.025, max_tilt_deg=32.0)
    scratch = mujoco.MjData(follower.model)

    cur_lr = follower.joint_observation()
    vla_act = dict(cur_lr)
    ee_start = fk_from_lerobot_action(follower.model, scratch, site_id, vla_act, follower.gripper_range)

    cfg = ResidualSteerConfig(enabled=True, near_alpha=0.50, max_residual_deg=8.0)
    steered, alpha_used, _ = residual_steer_action(
        vla_act,
        cur_lr,
        model=follower.model,
        data_live=follower.data,
        data_scratch=scratch,
        site_id=site_id,
        ik=ik,
        gripper_range=follower.gripper_range,
        table_z=table_z,
        target_xy=ee_start[:2].copy(),
        min_z_floor=float(ee_start[2] + 0.04),
        steer_cfg=cfg,
    )
    assert alpha_used > 0.0
    ee_after = fk_from_lerobot_action(follower.model, scratch, site_id, steered, follower.gripper_range)
    assert ee_after[2] > ee_start[2]
