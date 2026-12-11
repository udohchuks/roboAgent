"""Unit tests for vision-and-kinematics grasp refinement (zero privileged poses)."""

from __future__ import annotations

import math

import cv2
import numpy as np
import pytest

from robot_agent.harness.grasp_refiner import (
    GraspRefineConfig,
    apply_so101_jaw_offset,
    close_ramp_schedule,
    compute_grasp_z,
    estimate_wrist_grasp_yaw_and_width,
    pixel_to_table_xyz,
    retry_plan_for_attempt,
    tailored_open_cmd,
    wrist_servo_update_xy,
)
from robot_agent.sim.config import load_scene_config
from robot_agent.sim.follower import SimFollower
from robot_agent.sim.objects import load_catalog
from robot_agent.tasks.packing import generate, load_packing_config


def test_so101_jaw_offset_matches_asymmetric_geometry():
    cfg = GraspRefineConfig(enable_jaw_geometry=True)
    obj_xy = np.array([0.25, 0.05], dtype=np.float64)
    # width=0.05m, clearance=0.011m => 0.5*0.05 + 0.011 = 0.036m
    # offset = 0.019 - 0.036 = -0.017m along yaw=0 (+X)
    shifted = apply_so101_jaw_offset(obj_xy, finger_yaw=0.0, width_m=0.05, cfg=cfg)
    assert shifted[0] == pytest.approx(0.25 - 0.017, abs=1e-6)
    assert shifted[1] == pytest.approx(0.05, abs=1e-6)


def test_grasp_z_bounds_and_pad_offset():
    cfg = GraspRefineConfig(enable_jaw_geometry=True)
    table_z = 0.75
    # Normal height: subtracts 2mm pad offset
    assert compute_grasp_z(0.77, table_z, cfg) == pytest.approx(0.768, abs=1e-6)
    # Very tall object: capped at max_grasp_height_m (3.0cm above table)
    assert compute_grasp_z(0.83, table_z, cfg) == pytest.approx(0.780, abs=1e-6)
    # Very flat object or negative retry nudge: floored at min_grasp_height_m (7.2mm)
    assert compute_grasp_z(0.755, table_z, cfg, z_nudge_m=-0.01) == pytest.approx(0.7572, abs=1e-6)


def test_tailored_open_and_smooth_close_schedule():
    cfg = GraspRefineConfig(enable_jaw_geometry=True)
    open_narrow = tailored_open_cmd(0.02, cfg)
    open_wide = tailored_open_cmd(0.06, cfg)
    assert cfg.min_open_cmd <= open_narrow < open_wide <= cfg.max_open_cmd
    sched = close_ramp_schedule(open_wide, cfg)
    assert len(sched) == cfg.close_ramp_ticks + cfg.close_hold_ticks
    assert sched[0] == pytest.approx(open_wide)
    assert sched[-1] == 0.0
    assert all(sched[i] >= sched[i + 1] for i in range(len(sched) - 1))


def test_adaptive_retry_plan_progresses():
    cfg_off = GraspRefineConfig(enable_adaptive_retry=False)
    assert retry_plan_for_attempt(2, cfg_off).z_nudge_m == 0.0
    assert not retry_plan_for_attempt(2, cfg_off).redetect_scene

    cfg_on = GraspRefineConfig(enable_adaptive_retry=True)
    p1 = retry_plan_for_attempt(1, cfg_on)
    p2 = retry_plan_for_attempt(2, cfg_on)
    p3 = retry_plan_for_attempt(3, cfg_on)
    assert p1.z_nudge_m == 0.0 and not p1.redetect_scene
    assert p2.z_nudge_m < 0.0 and p2.yaw_delta_rad == 0.0 and p2.redetect_scene
    assert p3.z_nudge_m < p2.z_nudge_m and abs(p3.yaw_delta_rad) > 1.0 and p3.redetect_scene


def test_wrist_projection_and_yaw_alignment_on_real_mujoco_scene():
    scene_cfg, catalog, pack_cfg = load_scene_config(), load_catalog(), load_packing_config()
    ep = generate(10001, catalog=catalog, task_cfg=pack_cfg)
    follower = SimFollower(scene_cfg, items=ep.items, catalog=catalog)
    follower.reset()
    table_z = float(scene_cfg.table.height)
    wrist_cam = scene_cfg.cameras["wrist"].name_in_model or "wrist_cam"

    # Center pixel of wrist_cam at home pose should project cleanly onto table_z
    pt = pixel_to_table_xyz(follower.model, follower.data, wrist_cam, 320.0, 240.0, table_z + 0.02)
    assert pt is not None
    assert 0.06 <= pt[0] <= 0.44

    # Wrist servo update moves cur_obj_xy toward projected wrist center with damping and cap
    cfg = GraspRefineConfig(enable_wrist_servo=True, enable_yaw_align=True)
    cur_xy = pt[:2] + np.array([0.02, -0.015])
    new_xy, err = wrist_servo_update_xy(
        follower.model,
        follower.data,
        wrist_cam,
        {"center_px": [320.0, 240.0]},
        table_z + 0.02,
        cur_xy,
        cfg,
    )
    assert err == pytest.approx(math.hypot(0.02, 0.015), abs=1e-4)
    assert np.linalg.norm(new_xy - pt[:2]) < np.linalg.norm(cur_xy - pt[:2])

    # Synthetic tilted brown rectangle on beige wood background in wrist frame
    img = np.full((480, 640, 3), (185, 165, 140), dtype=np.uint8)
    box = cv2.boxPoints(((320.0, 240.0), (140.0, 50.0), 30.0)).astype(np.int32)
    cv2.fillConvexPoly(img, box, (60, 30, 25))
    x1, y1 = box[:, 0].min(), box[:, 1].min()
    x2, y2 = box[:, 0].max(), box[:, 1].max()
    wdet = {"box_xyxy": [float(x1), float(y1), float(x2), float(y2)], "center_px": [320.0, 240.0]}

    yaw, est_w, aligned = estimate_wrist_grasp_yaw_and_width(
        img, wdet, follower.model, follower.data, wrist_cam, table_z + 0.02, 0.0, cfg
    )
    assert aligned is True
    assert cfg.min_width_m <= est_w <= cfg.max_width_m
    assert -math.pi <= yaw <= math.pi
