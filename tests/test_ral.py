"""Comprehensive unit and integration tests for OpenRAL-Lite v2."""

from __future__ import annotations

import math

import mujoco
import numpy as np
import pytest

from robot_agent.kinematics.ik import ToolIK
from robot_agent.ral import (
    CameraModel,
    DA3MetricDepth,
    ExecutionBudget,
    GraspState,
    Molmo2ERReasoner,
    OpenRALLiteRuntime,
    Point2D,
    SafetyConfig,
    SafetyKernel,
    ServoGraspGate,
    SimHAL,
    SkillKind,
    SteerConfig,
    SupervisorDecision,
    anchor_depth_at_point,
    anchor_depth_to_table_plane,
    apply_asymmetric_jaw_offset,
    canonical_to_metric_depth,
    close_ramp_schedule,
    compute_steering_alpha,
    depth_to_world_xyz,
    draw_debug_frame,
    estimate_local_grasp_pose,
    fk_from_action,
    lift_point_to_3d,
    parse_instruction_items,
    parse_molmo2_points,
    parse_supervisor_decision,
    path_clearance_z,
    ray_plane_intersect_z,
    residual_steer,
    step_instruction_for,
)
from robot_agent.sim.config import load_scene_config
from robot_agent.sim.follower import SimFollower
from robot_agent.sim.objects import load_catalog
from robot_agent.sim.units import JOINT_NAMES
from robot_agent.tasks.packing import generate, load_packing_config


def test_da3_canonical_focal_and_mujoco_backprojection_roundtrip():
    scene_cfg, catalog, pack_cfg = load_scene_config(), load_catalog(), load_packing_config()
    ep = generate(10000, catalog=catalog, task_cfg=pack_cfg)
    follower = SimFollower(scene_cfg, items=ep.items, catalog=catalog)
    follower.reset()
    hal = SimHAL(
        follower,
        scene_cam=scene_cfg.cameras["scene"].name_in_model or "scene",
        wrist_cam=scene_cfg.cameras["wrist"].name_in_model or "wrist_cam",
    )
    for cam_key in ("scene", "wrist"):
        cam = hal.camera_model(cam_key)
        assert isinstance(cam, CameraModel)

        # Known 3D point directly in front of the camera optical axis
        target_world = cam.pos + cam.rot @ np.array([0.02, -0.01, -0.35], dtype=np.float64)
        p_cam = cam.rot.T @ (target_world - cam.pos)
        true_depth = float(-p_cam[2])
        u = cam.cx + cam.fx * (p_cam[0] / true_depth)
        v = cam.cy - cam.fy * (p_cam[1] / true_depth)

        # Test (1, H, W) and (H, W, 1) inputs with exact processed raster scaling
        fx_s = cam.fx * (504.0 / cam.width)
        fy_s = cam.fy * (378.0 / cam.height)
        raw_val = true_depth * (300.0 / (0.5 * (fx_s + fy_s)))
        raw_hw1 = np.full((378, 504, 1), raw_val, dtype=np.float32)

        metric = canonical_to_metric_depth(raw_hw1, cam)
        assert metric.shape == (cam.height, cam.width)
        assert float(metric[round(v), round(u)]) == pytest.approx(true_depth, rel=1e-3)

        xyz_map = depth_to_world_xyz(metric, cam)
        pt_world = xyz_map[round(v), round(u)]
        assert np.allclose(pt_world, target_world, atol=3e-3)

    # Verify non-4:3 aspect ratio scaling (16:9 1280x720 -> 504x280 DA3 raster)
    cam_16_9 = CameraModel(
        name="wide", width=1280, height=720, fx=900.0, fy=900.0, cx=640.0, cy=360.0,
        pos=np.zeros(3), rot=np.eye(3),
    )
    raw_16_9 = np.full((280, 504), 1.0, dtype=np.float32)
    m_16_9 = canonical_to_metric_depth(raw_16_9, cam_16_9)
    expected_f = 0.5 * (900.0 * (504.0 / 1280.0) + 900.0 * (280.0 / 720.0))
    assert float(m_16_9[0, 0]) == pytest.approx(expected_f / 300.0, rel=1e-4)

    with pytest.raises(ValueError, match="does not match camera"):
        depth_to_world_xyz(np.zeros((10, 10), dtype=np.float32), cam_16_9)

    # Verify zero-privilege tabletop-plane scale anchoring removes 1.30x monocular scale drift
    scam = hal.camera_model("scene")
    us, vs = np.meshgrid(
        np.arange(scam.width, dtype=np.float64),
        np.arange(scam.height, dtype=np.float64),
        indexing="xy",
    )
    ray_c = np.stack(((us - scam.cx) / scam.fx, (scam.cy - vs) / scam.fy, -np.ones((scam.height, scam.width))), axis=-1)
    ray_w = np.einsum("ij,hwj->hwi", scam.rot, ray_c)
    true_d_table = (hal.table_z - scam.pos[2]) / np.minimum(ray_w[..., 2], -0.1)
    # Simulate background floor outside tabletop (z=0.0) and raised objects (3 cm above table)
    xy_tbl = scam.pos[:2][None, None, :] + true_d_table[..., None] * ray_w[..., :2]
    on_table = (xy_tbl[..., 0] >= -0.15) & (xy_tbl[..., 0] <= 0.55) & (np.abs(xy_tbl[..., 1]) <= 0.35)
    true_d_floor = (0.0 - scam.pos[2]) / np.minimum(ray_w[..., 2], -0.1)
    true_d = np.where(on_table, true_d_table, true_d_floor)
    obj_patch = (np.abs(xy_tbl[..., 0] - 0.20) < 0.03) & (np.abs(xy_tbl[..., 1] - 0.05) < 0.03)
    true_d_obj = ((hal.table_z + 0.03) - scam.pos[2]) / np.minimum(ray_w[..., 2], -0.1)
    true_d = np.where(obj_patch, true_d_obj, true_d)
    biased_d = (true_d * 1.30).astype(np.float32)

    anchored_d, scale = anchor_depth_to_table_plane(biased_d, scam, hal.table_z)
    assert scale == pytest.approx(1.0 / 1.30, rel=5e-3)
    xyz_cal = depth_to_world_xyz(anchored_d, scam)
    assert float(np.median(xyz_cal[obj_patch, 2])) == pytest.approx(hal.table_z + 0.03, abs=3e-3)

    # Verify ray_plane_intersect_z and object-height wrist depth anchoring
    hit = ray_plane_intersect_z(scam.cx, scam.cy, scam, hal.table_z + 0.03)
    assert hit is not None
    hit_xyz, hit_d = hit
    assert float(hit_xyz[2]) == pytest.approx(hal.table_z + 0.03, abs=1e-6)
    d_biased_pt = np.full((scam.height, scam.width), hit_d * 1.40, dtype=np.float32)
    d_fixed_pt, s_pt = anchor_depth_at_point(d_biased_pt, scam, scam.cx, scam.cy, hal.table_z + 0.03)
    assert s_pt == pytest.approx(1.0 / 1.40, rel=1e-3)
    assert float(d_fixed_pt[round(scam.cy), round(scam.cx)]) == pytest.approx(hit_d, rel=1e-3)
    follower.close()


def test_world_state_pca_pose_jaw_offset_and_arm_excluded_clearance():
    xyz = np.zeros((200, 200, 3), dtype=np.float64)
    table_z = 0.75
    for r in range(200):
        for c in range(200):
            xyz[r, c] = [0.20 + (c - 100) * 0.002, (r - 100) * 0.002, table_z]

    # Elongated bar: 40 px long in X (8 cm), 12 px wide in Y (2.4 cm), 3 cm tall
    xyz[94:106, 80:120, 2] = table_z + 0.03
    # Add high gripper-jaw clutter 9 cm above table in corner of patch (must be ignored by 3D band)
    xyz[60:72, 60:72, 2] = table_z + 0.09

    yaw, width_m = estimate_local_grasp_pose(
        xyz, Point2D(100.0, 100.0, "wrist"), table_z=table_z, fallback_yaw=math.pi / 2.0
    )
    assert abs(abs(yaw) - math.pi / 2.0) < 0.15
    assert 0.015 <= width_m <= 0.035

    # Verify SO-101 asymmetric fixed-jaw offset shifts along jaw_yaw by fixed_jaw_offset - (0.5*w + clearance)
    shifted = apply_asymmetric_jaw_offset(
        np.array([0.20, 0.0]), jaw_yaw=0.0, est_width_m=0.050, fixed_jaw_offset_m=0.019, clearance_m=0.011
    )
    assert shifted[0] == pytest.approx(0.20 + (0.019 - 0.036), abs=1e-6)
    assert shifted[1] == pytest.approx(0.0, abs=1e-6)

    # Put robot arm links (13 cm tall) right over start_xy (0.20, 0.0) and a 6.5 cm box rim near goal (0.20, -0.18)
    xyz[95:105, 95:105, 2] = table_z + 0.13
    xyz[15:30, 90:110, 0] = 0.20
    xyz[15:30, 90:110, 1] = -0.15
    xyz[15:30, 90:110, 2] = table_z + 0.065
    z_clear = path_clearance_z(
        xyz, np.array([0.20, 0.0]), np.array([0.20, -0.18]), table_z=table_z, margin_m=0.045
    )
    # Must ignore the 13 cm arm at start_xy and clear the 6.5 cm box rim -> ~table_z + 0.11 m
    assert z_clear == pytest.approx(table_z + 0.11, abs=0.008)

    # Lift clamps surface below table_z cleanly
    xyz[10, 10, 2] = table_z - 0.05
    lifted_low = lift_point_to_3d(xyz, Point2D(10.0, 10.0, "scene"), table_z=table_z, patch_radius=0)
    assert lifted_low is not None and lifted_low.xyz[2] == pytest.approx(table_z)


def test_molmo2_er_point_parsing_all_formats_and_reasoner():
    # Official 4-token Molmo2-ER format: "image_idx point_id x y"
    pts4 = parse_molmo2_points('<points coords="1 1 555 169">pear</points>', 640, 480)
    assert len(pts4) == 1
    assert pts4[0].u == pytest.approx(0.555 * 640.0)
    assert pts4[0].v == pytest.approx(0.169 * 480.0)

    # Multi-point + multi-frame semicolon-separated Molmo2-ER format
    pts_multi = parse_molmo2_points(
        '<points coords="1 1 500 250 2 400 300; 2 1 750 500">items</points>', 640, 480
    )
    assert len(pts_multi) == 3
    assert pts_multi[0].u == pytest.approx(320.0) and pts_multi[0].v == pytest.approx(120.0)
    assert pts_multi[1].u == pytest.approx(256.0) and pts_multi[1].v == pytest.approx(144.0)
    assert pts_multi[2].u == pytest.approx(480.0) and pts_multi[2].v == pytest.approx(240.0)

    # 3-token triple and reversed <point y=.. x=..> fallback
    pts3 = parse_molmo2_points('<points coords="1 500 250">pear</points>', 640, 480)
    assert len(pts3) == 1 and pts3[0].u == pytest.approx(320.0)
    pts_rev = parse_molmo2_points('<point y="50.0" x="25.0"/>', 640, 480)
    assert len(pts_rev) == 1 and pts_rev[0].u == pytest.approx(160.0) and pts_rev[0].v == pytest.approx(240.0)

    assert parse_instruction_items("Put the padlock and the pear in the bin.") == ["padlock", "pear"]

    def fake_gen(images, prompt):
        del images
        if "Remaining candidate items" in prompt:
            if "['clamp']" in prompt:
                return "DONE"
            return "The pear is already packed.\nclamp"
        if "empty open spot" in prompt:
            return '<points coords="1 1 100 100 2 300 300 3 320 310">box</points>'
        if "padlock" in prompt:
            return "NONE"
        return '<points coords="1 1 600 400">clamp</points>'

    reasoner = Molmo2ERReasoner(generate_override=fake_gen)
    rgb = np.zeros((480, 640, 3), dtype=np.uint8)
    # Conversational last-line preference picks clamp, not pear
    nxt, _ = reasoner.plan_next("Pack the pear and the clamp into the box.", rgb, ["pear", "clamp"], [])
    assert nxt == "clamp"
    # Even with 1 remaining item, VLM can report DONE
    done, _ = reasoner.plan_next("Pack the clamp into the box.", rgb, ["clamp"], [])
    assert done is None
    # NONE reply returns None point
    miss_pt, _ = reasoner.point_grasp("padlock", rgb, camera="wrist")
    assert miss_pt is None
    # Multi-point place picks median-closest interior point (300, 300), not corner (100, 100)
    pp, _ = reasoner.point_place("clamp", rgb)
    assert pp is not None and pp.u == pytest.approx(0.300 * 640.0)

    # Verify VLM supervisor key-value parsing & SmolVLA step prompt formatting
    dec = parse_supervisor_decision(
        "**PHASE:** LOWER\nITEM: foam brick\nASSIST: strong\nHEIGHT_CM: 1.5\nDURATION_S: 1.2",
        ["foam brick", "pear"],
        GraspState.OPEN,
    )
    assert isinstance(dec, SupervisorDecision)
    assert dec.phase == SkillKind.LOWER
    assert dec.item == "foam brick"
    assert dec.assist_alpha == pytest.approx(0.65)
    assert dec.height_cm == pytest.approx(1.5)
    assert dec.duration_s == pytest.approx(1.2)
    assert "Step: Lower to the foam brick." in step_instruction_for("Pack the foam brick into the box.", dec.phase, dec.item)

    dec_done = parse_supervisor_decision("PHASE: DONE\nITEM: none\nASSIST: none\nHEIGHT_CM: 0\nDURATION_S: 1.0", ["pear"], GraspState.OPEN)
    assert dec_done.phase is None and dec_done.assist_alpha == 0.0


def test_residual_steer_safety_kernel_fk_z_floor_servo_and_budget():
    scene_cfg, catalog, pack_cfg = load_scene_config(), load_catalog(), load_packing_config()
    ep = generate(10000, catalog=catalog, task_cfg=pack_cfg)
    follower = SimFollower(scene_cfg, items=ep.items, catalog=catalog)
    follower.reset()
    hal = SimHAL(follower)
    ik = ToolIK(hal.model, max_pos_err_m=0.025, max_tilt_deg=32.0, max_iters=35)
    scratch = mujoco.MjData(hal.model)

    scfg = SteerConfig(enabled=True, far_alpha=0.35, near_alpha=0.60, deadband_m=0.006, near_dist_m=0.060)
    assert compute_steering_alpha(0.005, scfg) == 0.0
    assert compute_steering_alpha(0.025, scfg) == pytest.approx(0.60)
    assert compute_steering_alpha(0.10, scfg) == pytest.approx(0.35)
    # Custom narrow range never yields negative alpha
    assert compute_steering_alpha(0.015, SteerConfig(deadband_m=0.01, near_dist_m=0.02)) > 0.0

    # residual_steer nudges EE closer to a reachable tabletop target
    cur = hal.joint_observation()
    ee_before = fk_from_action(hal.model, scratch, hal.site_id, cur, hal.gripper_range)
    goal_xyz = np.array([0.22, -0.04, hal.table_z + 0.08], dtype=np.float64)
    prop, alpha, _ = residual_steer(
        cur,
        cur,
        ee_xyz=ee_before,
        model=hal.model,
        data_scratch=scratch,
        site_id=hal.site_id,
        ik=ik,
        gripper_range=hal.gripper_range,
        table_z=hal.table_z,
        target_xyz=goal_xyz,
        steer_cfg=scfg,
    )
    ee_after = fk_from_action(hal.model, scratch, hal.site_id, prop, hal.gripper_range)
    assert alpha > 0.0
    assert float(np.linalg.norm(ee_after - goal_xyz)) < float(np.linalg.norm(ee_before - goal_xyz))

    # SafetyKernel blocks NaN, enforces carry clamp, AND enforces FK Z floor even with alpha=0
    kernel = SafetyKernel(SafetyConfig(max_step_free_deg=12.0, max_step_carry_deg=6.0))
    bad = dict(cur)
    bad["shoulder_pan.pos"] = float("nan")
    v_nan = kernel.filter(bad, cur)
    assert v_nan.clamped and v_nan.reason == "non_finite" and math.isfinite(v_nan.action["shoulder_pan.pos"])

    # Propose a downward elbow/shoulder move that violates a high min_z_floor
    down = dict(cur)
    down["shoulder_lift.pos"] = cur["shoulder_lift.pos"] + 10.0
    down_z = float(fk_from_action(hal.model, scratch, hal.site_id, down, hal.gripper_range)[2])
    if down_z < ee_before[2]:
        v_z = kernel.filter(
            down,
            cur,
            model=hal.model,
            data_scratch=scratch,
            site_id=hal.site_id,
            gripper_range=hal.gripper_range,
            table_z=hal.table_z,
            min_z_floor=float(ee_before[2]) - 0.0001,
        )
        safe_z = float(fk_from_action(hal.model, scratch, hal.site_id, v_z.action, hal.gripper_range)[2])
        assert v_z.clamped and v_z.reason == "z_floor_clamp"
        assert safe_z >= float(ee_before[2]) - 0.002

    # close_ramp_schedule includes dwell hold ticks at 0.0
    sched = close_ramp_schedule(75.0, ramp_steps=10, hold_steps=12)
    assert len(sched) == 22 and all(v == 0.0 for v in sched[-12:])

    # ServoGraspGate 1-tick hysteresis: single dip does NOT drop HOLDING
    gate = ServoGraspGate(confirm_ticks=2)
    assert gate.update(0.0, 12.0, 0.5) == GraspState.CLOSING
    assert gate.update(0.0, 12.0, 0.5) == GraspState.HOLDING
    assert gate.update(0.0, 0.5, 0.01) == GraspState.HOLDING  # 1-tick dip ignored
    assert gate.update(0.0, 0.5, 0.01) == GraspState.EMPTY    # 2nd consecutive confirms EMPTY

    # Goal-gated ExecutionBudget refuses to settle while still far above target_xyz
    budget = ExecutionBudget(max_steps=25, settle_tol_m=0.002, settle_ticks=3)
    high_ee = np.array([0.2, 0.0, 0.90])
    low_tgt = np.array([0.2, 0.0, 0.77])
    misses = [budget.tick(high_ee, allow_settle_after=5, target_xyz=low_tgt) for _ in range(12)]
    assert all(m is None for m in misses)
    follower.close()


def test_openral_lite_runtime_full_cycle_with_trajectory_overlay():
    scene_cfg, catalog, pack_cfg = load_scene_config(), load_catalog(), load_packing_config()
    ep = generate(10001, catalog=catalog, task_cfg=pack_cfg)
    follower = SimFollower(scene_cfg, items=ep.items, catalog=catalog)
    follower.reset()
    hal = SimHAL(
        follower,
        scene_cam=scene_cfg.cameras["scene"].name_in_model or "scene",
        wrist_cam=scene_cfg.cameras["wrist"].name_in_model or "wrist_cam",
    )

    class DummyVLA:
        def __init__(self) -> None:
            self.last_chunk: np.ndarray | None = None
            self.pending_chunk: np.ndarray | None = None

        def set_instruction(self, text: str) -> None:
            del text

        def reset(self) -> None:
            pass

        def get_action(self, t: float) -> dict[str, float]:
            del t
            cur = hal.joint_observation()
            row = np.array([cur[f"{n}.pos"] for n in JOINT_NAMES], dtype=np.float64)
            self.last_chunk = np.tile(row, (4, 1))
            self.pending_chunk = self.last_chunk
            return cur

    turn_counter = [0]

    def fake_reasoner(images, prompt):
        del images
        if "You supervise SmolVLA" in prompt:
            turn_counter[0] += 1
            if turn_counter[0] == 1:
                return "PHASE: APPROACH\nITEM: pear\nASSIST: light\nHEIGHT_CM: 10\nDURATION_S: 0.6"
            if turn_counter[0] == 2:
                return "PHASE: CLOSE\nITEM: pear\nASSIST: none\nHEIGHT_CM: 0\nDURATION_S: 0.6"
            return "PHASE: DONE\nITEM: none\nASSIST: none\nHEIGHT_CM: 0\nDURATION_S: 0.5"
        return '<points coords="1 1 500 500">pear</points>'

    step_ticks: list[float] = []
    reasoner = Molmo2ERReasoner(generate_override=fake_reasoner)
    depth = DA3MetricDepth(predictor_override=lambda rgb: np.full((378, 504), 0.55, dtype=np.float32))
    rt = OpenRALLiteRuntime(hal, DummyVLA(), reasoner, depth, record_frames=True)
    res = rt.run_episode(
        "Pack the pear into the box.",
        max_turns=5,
        on_step=step_ticks.append,
        status_fn=lambda t_now: f"t={t_now:.1f}",
    )
    assert res.grasp_attempts == 1
    assert len(step_ticks) >= 24
    assert len(res.frames) == len(step_ticks)
    assert res.frames[0].shape == (480, 1280, 3)

    # Also verify standalone draw_debug_frame renders cleanly
    rgb = np.zeros((480, 640, 3), dtype=np.uint8)
    fr = draw_debug_frame(
        rgb, rgb, traj_pixels=np.array([[100.0, 100.0], [140.0, 130.0]]), current_ee_px=(100.0, 100.0)
    )
    assert fr.shape == (480, 1280, 3)
    follower.close()
