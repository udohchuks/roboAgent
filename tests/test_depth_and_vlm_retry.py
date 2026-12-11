"""Unit tests for RGB metric depth 3D lifting and VLM retry visual diagnosis."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from robot_agent.harness.vlm_retry import (
    VLMRetryAdvisor,
    annotate_retry_images,
    draw_som_grid,
    parse_retry_json,
    sanitize_query_override,
    wrist_shift_to_world_xy,
)
from robot_agent.perception.depth_vision import (
    MetricDepthEstimator,
    _camera_ray_world,
    lift_box_to_3d_with_depth,
)
from robot_agent.perception.qwen_vl import (
    HybridGrounder,
    Qwen3VLGrounder,
    parse_qwen_grounding_json,
)
from robot_agent.sim.config import load_scene_config
from robot_agent.sim.follower import SimFollower
from robot_agent.sim.objects import load_catalog
from robot_agent.tasks.packing import generate, load_packing_config


def test_depth_lifting_recovers_elevated_object_height_and_self_calibrates():
    scene_cfg, catalog, pack_cfg = load_scene_config(), load_catalog(), load_packing_config()
    ep = generate(10001, catalog=catalog, task_cfg=pack_cfg)
    follower = SimFollower(scene_cfg, items=ep.items, catalog=catalog)
    follower.reset()
    table_z = float(scene_cfg.table.height)
    scene_cam = scene_cfg.cameras["scene"].name_in_model or "scene"

    # Synthetic unscaled depth map: table at 1.00, elevated 5cm object box at 0.92 (closer to camera)
    depth = np.full((480, 640), 1.00, dtype=np.float32)
    depth[210:270, 290:350] = 0.92

    est = lift_box_to_3d_with_depth(
        depth,
        [290.0, 210.0, 350.0, 270.0],
        follower.model,
        follower.data,
        scene_cam,
        table_z,
    )
    assert est is not None
    assert est.table_scale > 0.4
    assert 0.02 <= est.height_above_table_m <= 0.12
    assert est.xyz[2] > table_z
    assert 0.06 <= est.xyz[0] <= 0.44


def test_metric_depth_estimator_override_roundtrip():
    est = MetricDepthEstimator(estimator_override=lambda img: np.ones(img.shape[:2], dtype=np.float32) * 0.8)
    out = est.predict(np.zeros((120, 160, 3), dtype=np.uint8))
    assert out.shape == (120, 160)
    assert out.dtype == np.float32
    assert float(out.mean()) == pytest.approx(0.8)


def test_parse_retry_json_clamps_extreme_values():
    raw = (
        "Here is my diagnosis:\n"
        '{"action": "retry", "dx_cm": 15.0, "dy_cm": -9.0, "dz_cm": -5.0, '
        '"dyaw_deg": 180.0, "query_override": "small gray padlock", "reason": "wrong box"}'
    )
    adj = parse_retry_json(raw)
    assert adj.action == "retry"
    assert adj.dx_m == pytest.approx(0.015)
    assert adj.dy_m == pytest.approx(-0.015)
    assert adj.dz_m == pytest.approx(-0.008)
    assert adj.dyaw_rad == pytest.approx(math.pi / 2.0)
    assert adj.query_override == "small gray padlock"


def test_sanitize_query_override_blocks_wrong_scene_object():
    assert sanitize_query_override("green sponge block", "strawberry") is None
    assert sanitize_query_override("yellow foam brick", "pear") is None
    assert sanitize_query_override("small red strawberry", "strawberry") == "small red strawberry"
    assert sanitize_query_override("green foam brick", "foam brick") == "green foam brick"


def test_wrist_grid_overlay_and_retry_grid_pointing():
    rgb = np.zeros((240, 320, 3), dtype=np.uint8)
    cands = [{"label": "padlock", "score": 0.90, "box_xyxy": [120, 90, 170, 140]}]
    ann = draw_som_grid(rgb, cands, show_crosshair=True)
    assert ann.shape == rgb.shape

    adj = parse_retry_json(
        '{"action": "retry", "target_u_pct": 38.5, "target_v_pct": 62.0, '
        '"dz_cm": -0.5, "dyaw_deg": 0.0, "query_override": null, "reason": "target at 38.5,62"}'
    )
    assert adj.action == "retry"
    assert adj.target_u_pct == pytest.approx(38.5)
    assert adj.target_v_pct == pytest.approx(62.0)
    assert adj.dz_m == pytest.approx(-0.005)


def test_qwen3vl_grounder_parses_normalized_bbox_and_point():
    raw = '{"found": true, "bbox_2d": [200, 300, 400, 500], "point_2d": [310, 410]}'
    dets = parse_qwen_grounding_json(raw, 640, 480, label="foam brick", camera="wrist", t=1.5)
    assert len(dets) == 1
    d = dets[0]
    assert d.box_xyxy == pytest.approx((128.0, 144.0, 256.0, 240.0))
    assert d.center_xy == pytest.approx((198.4, 196.8))

    g = Qwen3VLGrounder(generate_override=lambda img, prompt: raw)
    rgb = np.zeros((480, 640, 3), dtype=np.uint8)
    res = g.detect_single(rgb, "foam brick", camera="wrist", t=2.0)
    assert res is not None
    assert res["label"] == "foam brick"
    assert res["center_px"] == [198.4, 196.8]

    g_none = Qwen3VLGrounder(generate_override=lambda img, prompt: '{"found": false}')
    assert g_none.detect_single(rgb, "padlock", camera="scene", t=2.0) is None

    hyb = HybridGrounder(g_none, g)
    fb_res = hyb.detect_single(rgb, "foam brick", camera="scene", t=2.0)
    assert fb_res is not None and fb_res["center_px"] == [198.4, 196.8]


def test_vlm_retry_advisor_with_mock_transport_and_annotation():
    seen_payloads: list[dict] = []

    def fake_transport(url, headers, payload):
        seen_payloads.append(payload)
        return {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "action": "retry",
                                "dx_cm": 1.2,
                                "dy_cm": -0.8,
                                "dz_cm": -0.5,
                                "dyaw_deg": 45.0,
                                "query_override": None,
                                "reason": "Pinched left edge; shift right and lower.",
                            }
                        )
                    }
                }
            ]
        }

    advisor = VLMRetryAdvisor(api_key="test-key", transport=fake_transport)
    rgb = np.zeros((240, 320, 3), dtype=np.uint8)
    s_ann, w_ann = annotate_retry_images(rgb, rgb, {"box_xyxy": [40, 40, 100, 100]}, {"box_xyxy": [80, 60, 140, 120]})
    assert s_ann.shape == rgb.shape and w_ann.shape == rgb.shape

    adj = advisor.advise(
        target_label="pear",
        attempt=1,
        failure_reason="servo=DROPPED",
        scene_rgb=rgb,
        wrist_rgb=rgb,
        est_height_cm=5.2,
    )
    assert len(seen_payloads) == 1
    assert adj.dx_m == pytest.approx(0.012)
    assert adj.dy_m == pytest.approx(-0.008)
    assert adj.dz_m == pytest.approx(-0.005)
    assert adj.dyaw_rad == pytest.approx(math.radians(45.0))


def test_wrist_shift_to_world_xy_matches_wrist_camera_rays():
    import mujoco

    scene_cfg, catalog, pack_cfg = load_scene_config(), load_catalog(), load_packing_config()
    ep = generate(10001, catalog=catalog, task_cfg=pack_cfg)
    follower = SimFollower(scene_cfg, items=ep.items, catalog=catalog)
    follower.reset()
    table_z = float(scene_cfg.table.height)
    wrist_cam = scene_cfg.cameras["wrist"].name_in_model or "wrist_cam"
    cid = mujoco.mj_name2id(follower.model, mujoco.mjtObj.mjOBJ_CAMERA, wrist_cam)
    cam_rot = np.array(follower.data.cam_xmat[cid], dtype=np.float64).reshape(3, 3)

    # Project center pixel, right pixel (+60u), and down pixel (+60v) to tabletop
    def ray_hit_xy(u: float, v: float) -> np.ndarray:
        cpos, ray = _camera_ray_world(follower.model, follower.data, wrist_cam, u, v, 640, 480)
        s = (table_z - cpos[2]) / ray[2]
        return (cpos + s * ray)[:2]

    p_center = ray_hit_xy(320.0, 240.0)
    p_right = ray_hit_xy(380.0, 240.0)
    p_down = ray_hit_xy(320.0, 300.0)

    dx_r, dy_r = wrist_shift_to_world_xy(cam_rot, 0.02, 0.0)
    dx_d, dy_d = wrist_shift_to_world_xy(cam_rot, 0.0, 0.02)

    # Positive shift_right aligns with ray_hit_xy(+u) - ray_hit_xy(center)
    assert float(np.dot([dx_r, dy_r], p_right - p_center)) > 0.0
    # Positive shift_down aligns with ray_hit_xy(+v) - ray_hit_xy(center)
    assert float(np.dot([dx_d, dy_d], p_down - p_center)) > 0.0

    # parse_retry_json uses wrist_cam_rot to project shift_wrist_right_cm/down_cm
    raw = json.dumps(
        {
            "action": "retry",
            "shift_wrist_right_cm": 1.2,
            "shift_wrist_down_cm": 0.0,
            "dz_cm": -0.5,
            "dyaw_deg": 0.0,
            "query_override": None,
            "reason": "Object is right of white crosshair.",
        }
    )
    dx_r12, dy_r12 = wrist_shift_to_world_xy(cam_rot, 0.012, 0.0)
    adj = parse_retry_json(raw, wrist_cam_rot=cam_rot)
    assert adj.dx_m == pytest.approx(dx_r12)
    assert adj.dy_m == pytest.approx(dy_r12)
    assert adj.shift_right_m == pytest.approx(0.012)
