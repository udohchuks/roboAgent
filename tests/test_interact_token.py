"""Fast unit tests for slim InteractToken, pure-2D grasp axis, checks, and fixed harness."""

from __future__ import annotations

import math
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from robot_agent.leaders.smolvla import SmolVLAConfig, SmolVLALeader
from robot_agent.ral.checks import (
    CheckThresholds,
    check_box_margin,
    check_ee_settled,
    check_servo_grasp,
    check_wrist_centered,
)
from robot_agent.ral.contracts import GraspState, Point2D
from robot_agent.ral.harness import HarnessConfig, InteractTokenHarness
from robot_agent.ral.interact_token import (
    INTERACT_DIM,
    InteractToken,
    TokenNoiseConfig,
    WristPatchTracker,
    axis_angle_to_double_vec,
    compute_training_interact_tokens,
    crop_target_fovea,
    draw_interact_overlay,
    draw_wrist_grid,
    estimate_2d_grasp_axis,
    is_valid_wrist_point,
)
from robot_agent.ral.reasoner import Molmo2ERReasoner
from robot_agent.ral.runtime import SimHAL
from robot_agent.ral.safety import ServoGraspGate
from robot_agent.sim.config import load_scene_config
from robot_agent.sim.follower import SimFollower
from robot_agent.sim.objects import load_catalog
from robot_agent.sim.units import JOINT_NAMES
from robot_agent.tasks.packing import generate, load_packing_config


def test_interact_token_packing_and_wrist_dropout() -> None:
    pt = Point2D(u=480.0, v=120.0, camera="scene", label="pear")
    tok = InteractToken.from_pixels(pt, (640, 480), grasp_axis=(0.0, 1.0), clearance=1.0)
    vec = tok.to_vector()
    assert vec.shape == (INTERACT_DIM,)
    assert np.isclose(vec[0], 0.5, atol=1e-5)
    assert np.isclose(vec[1], -0.5, atol=1e-5)
    assert np.isclose(vec[4], 1.0, atol=1e-5)
    assert vec[5] == 0.0 and vec[6] == 0.0 and vec[7] == 0.0

    # Adding wrist point activates wrist_visible=1.0.
    tok_w = tok.with_wrist(Point2D(u=160.0, v=360.0, camera="wrist"), (640, 480))
    vec_w = tok_w.to_vector()
    assert np.isclose(vec_w[5], -0.5, atol=1e-5)
    assert np.isclose(vec_w[6], 0.5, atol=1e-5)
    assert vec_w[7] == 1.0


def test_estimate_2d_grasp_axis_brick_and_circle() -> None:
    # Horizontal elongated rectangle (width=70, height=30) -> narrow side is vertical (theta = pi/2)
    # -> cos(2 * pi/2) = -1.0, sin(2 * pi/2) = 0.0.
    img = np.full((240, 320, 3), (195, 185, 170), dtype=np.uint8)
    cv2.rectangle(img, (125, 105), (195, 135), (210, 40, 40), -1)
    c, s = estimate_2d_grasp_axis(img, 160.0, 120.0)
    assert c < -0.9 and abs(s) < 0.25

    # Vertical elongated rectangle (width=30, height=70) -> narrow side is horizontal (theta = 0)
    # -> cos(0) = +1.0, sin(0) = 0.0.
    img_v = np.full((240, 320, 3), (195, 185, 170), dtype=np.uint8)
    cv2.rectangle(img_v, (145, 85), (175, 155), (210, 40, 40), -1)
    cv_, sv_ = estimate_2d_grasp_axis(img_v, 160.0, 120.0)
    assert cv_ > 0.9 and abs(sv_) < 0.25

    # Circle -> isotropic -> canonical (1.0, 0.0), even with a yellow arm bar near the crop corner.
    img_c = np.full((240, 320, 3), (195, 185, 170), dtype=np.uint8)
    cv2.circle(img_c, (160, 120), 16, (220, 95, 45), -1)
    cv2.rectangle(img_c, (192, 76), (225, 102), (240, 200, 25), -1)
    cc, sc = estimate_2d_grasp_axis(img_c, 160.0, 120.0)
    assert (cc, sc) == (1.0, 0.0)


def test_wrist_patch_tracker_and_border_validation() -> None:
    assert is_valid_wrist_point(Point2D(u=320.0, v=240.0, camera="wrist"), (640, 480)) is True
    assert is_valid_wrist_point(Point2D(u=630.0, v=240.0, camera="wrist"), (640, 480)) is False
    assert is_valid_wrist_point(Point2D(u=295.7, v=12.0, camera="wrist"), (640, 480)) is False

    def _frame_with_target(tx: int, ty: int) -> np.ndarray:
        fr = np.full((240, 320, 3), 175, dtype=np.uint8)
        cv2.circle(fr, (tx, ty), 10, (40, 60, 210), -1)
        cv2.rectangle(fr, (tx - 5, ty - 3), (tx + 5, ty + 3), (240, 220, 50), -1)
        return fr

    trk = WristPatchTracker()
    assert trk.init(_frame_with_target(150, 110), Point2D(u=316.0, v=110.0, camera="wrist")) is None
    p0 = trk.init(_frame_with_target(150, 110), Point2D(u=150.0, v=110.0, camera="wrist", label="padlock"))
    assert p0 is not None and trk.active

    p1 = trk.update(_frame_with_target(166, 122))
    assert p1 is not None
    assert abs(p1.u - 166.0) <= 2.0 and abs(p1.v - 122.0) <= 2.0

    # Blank / occluded frame drops wrist_visible cleanly instead of holding a stale coordinate.
    p_occ = trk.update(np.full((240, 320, 3), 175, dtype=np.uint8))
    assert p_occ is None and not trk.active


def test_crop_target_fovea_centers_target_and_zeros_inactive() -> None:
    scene = np.zeros((480, 640, 3), dtype=np.uint8)
    inactive_fov = crop_target_fovea(scene, InteractToken.inactive())
    assert inactive_fov.shape == (256, 256, 3)
    assert int(inactive_fov.max()) == 0

    # Place a bright 9x9 marker near the upper-right quadrant (u=480, v=120 -> su=+0.5, sv=-0.5).
    scene[116:125, 476:485] = (250, 30, 80)
    tok = InteractToken.from_pixels(Point2D(u=480.0, v=120.0, camera="scene"), (640, 480))
    fov = crop_target_fovea(scene, tok, crop_px=160, out_size=(256, 256), draw_reticle=False)
    assert fov.shape == (256, 256, 3)
    assert int(fov[128, 128, 0]) > 220 and int(fov[128, 128, 1]) < 60


def test_molmo_wrist_pointer_clean_rgb_and_margin_guard() -> None:
    seen_imgs: list[np.ndarray] = []
    replies = iter(
        [
            '<points coords="1 1 462 025">grid text near top edge</points>',
            '<points coords="1 1 520 480">padlock center</points>',
        ]
    )

    def _fake_vlm(images: list[np.ndarray], prompt: str) -> str:
        del prompt
        seen_imgs.append(images[0].copy())
        return next(replies)

    reasoner = Molmo2ERReasoner(generate_override=_fake_vlm)
    clean_wrist = np.full((240, 320, 3), 128, dtype=np.uint8)

    # First call clicks y=25/1000 (border) -> rejected as None, and clean_wrist was NOT scribbled on.
    pt_bad, _ = reasoner.point_grasp_wrist_grid("padlock", clean_wrist)
    assert pt_bad is None
    assert np.array_equal(seen_imgs[0], clean_wrist)

    # Second call clicks interior (520, 480) -> accepted cleanly.
    pt_ok, _ = reasoner.point_grasp_wrist_grid("padlock", clean_wrist)
    assert pt_ok is not None
    assert np.isclose(pt_ok.u, 0.52 * 320.0, atol=1.0)
    assert np.isclose(pt_ok.v, 0.48 * 240.0, atol=1.0)


def test_double_angle_continuity_mod_pi() -> None:
    c0, s0 = axis_angle_to_double_vec(0.25)
    cpi, spi = axis_angle_to_double_vec(0.25 + math.pi)
    assert np.isclose(c0, cpi, atol=1e-6)
    assert np.isclose(s0, spi, atol=1e-6)


def test_smolvla_leader_supports_14d_and_6d_states() -> None:
    captured: list[np.ndarray] = []

    class _FakePolicy:
        def __init__(self, state_dim: int) -> None:
            self.config = SimpleNamespace(
                n_action_steps=5,
                input_features={"observation.state": SimpleNamespace(shape=(state_dim,))},
            )

        def predict_action_chunk(self, batch: dict) -> np.ndarray:
            captured.append(np.asarray(batch["observation.state"]))
            return np.zeros((1, 5, 6), dtype=np.float32)

        def reset(self) -> None:
            pass

    obs = {f"{j}.pos": float(i) for i, j in enumerate(JOINT_NAMES)}
    obs["scene"] = np.zeros((64, 64, 3), dtype=np.uint8)
    obs["wrist"] = np.zeros((64, 64, 3), dtype=np.uint8)

    leader14 = SmolVLALeader(lambda: obs, "test", policy_override=_FakePolicy(14))
    assert leader14.expected_state_dim == 14
    leader14.set_interact_token(InteractToken(scene_u=0.25, scene_v=-0.5, clearance=1.0).to_vector())
    _ = leader14.get_action(0.0)
    assert captured[-1].shape == (1, 14)
    assert np.isclose(captured[-1][0, 6], 0.25)
    assert np.isclose(captured[-1][0, 7], -0.5)
    assert np.isclose(captured[-1][0, 10], 1.0)

    leader6 = SmolVLALeader(lambda: obs, "test", policy_override=_FakePolicy(6))
    assert leader6.expected_state_dim == 6
    _ = leader6.get_action(0.0)
    assert captured[-1].shape == (1, 6)

    captured_batches: list[dict] = []

    class _FakeFoveaPolicy:
        def __init__(self) -> None:
            self.config = SimpleNamespace(
                n_action_steps=5,
                input_features={"observation.state": SimpleNamespace(shape=(14,))},
            )

        def predict_action_chunk(self, batch: dict) -> np.ndarray:
            captured_batches.append(dict(batch))
            return np.zeros((1, 5, 6), dtype=np.float32)

        def reset(self) -> None:
            pass

    cam_keys = ["observation.images.camera1", "observation.images.camera2", "observation.images.camera3"]
    leader_fov = SmolVLALeader(
        lambda: obs,
        "test",
        cfg=SmolVLAConfig(use_fovea=True),
        policy_override=_FakeFoveaPolicy(),
        image_keys_override=cam_keys,
    )
    leader_fov.set_interact_token(InteractToken(scene_u=0.2, scene_v=-0.2).to_vector())
    _ = leader_fov.get_action(0.0)
    assert "observation.images.camera3" in captured_batches[-1]
    assert captured_batches[-1]["observation.images.camera3"].shape == (256, 256, 3)


def test_fixed_checks_library() -> None:
    servo = ServoGraspGate()
    thr = CheckThresholds(chunk0_guard_ticks=4, settle_window=4, settle_tol_m=0.005, min_skill_ticks=4)
    # Chunk-0 spike guard ignores open spike during first 4 ticks of transit.
    st0 = check_servo_grasp(
        servo, {"cmd": 30.0, "actual": 30.0, "force": 0.0}, step_in_skill=0, thresholds=thr, ignore_transit_spike=True
    )
    assert st0 == GraspState.OPEN

    hist: deque[np.ndarray] = deque([np.array([0.1, 0.2, 0.8]) for _ in range(5)])
    assert check_ee_settled(hist, step_in_skill=5, thresholds=thr) is True
    assert check_wrist_centered(Point2D(u=320.0, v=240.0, camera="wrist"), (640, 480), thresholds=thr) is True
    assert check_wrist_centered(Point2D(u=40.0, v=40.0, camera="wrist"), (640, 480), thresholds=thr) is False
    assert check_box_margin(Point2D(u=200.0, v=200.0, camera="scene"), (640, 480), thresholds=thr) is True
    assert check_box_margin(Point2D(u=5.0, v=200.0, camera="scene"), (640, 480), thresholds=thr) is False


def test_fixed_harness_zero_ik_end_to_end() -> None:
    scene_cfg, catalog, pack_cfg = load_scene_config(), load_catalog(), load_packing_config()
    ep = generate(10000, catalog=catalog, task_cfg=pack_cfg)

    class _DummyRenderer:
        def render(self, data: object, camera: str) -> np.ndarray:
            del data, camera
            return np.full((120, 160, 3), 180, dtype=np.uint8)

    follower = SimFollower(scene_cfg, items=ep.items, catalog=catalog, renderer_override=_DummyRenderer())
    follower.reset()
    hal = SimHAL(follower)
    obs_cache: dict = {}
    seen_tokens: list[np.ndarray] = []
    seen_prompts: list[str] = []
    current_prompt: list[str] = [""]

    class _MockVLA:
        def set_instruction(self, text: str, t: float | None = None) -> None:
            del t
            current_prompt[0] = text
            seen_prompts.append(text)

        def reset(self) -> None:
            pass

        def set_interact_token(self, tok: np.ndarray, *, clear_queue: bool = False) -> None:
            if clear_queue:
                seen_tokens.append((current_prompt[0], np.asarray(tok, dtype=np.float32).copy()))

        def get_action(self, t: float) -> dict[str, float]:
            del t
            return hal.joint_observation()

    def _mock_vlm(images: list[np.ndarray], prompt: str) -> str:
        del images
        if "Which ONE item" in prompt:
            return ep.targets[0]
        if "wrist camera view" in prompt:
            return '<points coords="1 1 520 480">item</points>'
        return '<points coords="1 1 500 500">item</points>'

    reasoner = Molmo2ERReasoner(generate_override=_mock_vlm)
    harness = InteractTokenHarness(
        hal,
        _MockVLA(),
        reasoner,
        cfg=HarnessConfig(
            max_attempts_per_item=1,
            max_total_cycles=1,
            approach_steps=5,
            lower_steps=5,
            close_steps=5,
            lift_steps=5,
            retreat_steps=5,
            home_steps=5,
        ),
        record_frames=True,
        obs_cache=obs_cache,
    )
    res = harness.run_episode(ep.instruction)
    follower.close()

    assert res.mean_alpha == 0.0
    assert res.grasp_attempts == 1
    assert len(seen_tokens) > 0
    assert seen_tokens[0][1].shape == (INTERACT_DIM,)
    # Verify CLOSE never holds a stale wrist_visible=1.0 coordinate and retry parks HOME.
    close_toks = [tok for pr, tok in seen_tokens if "Step: Close the gripper." in pr]
    assert len(close_toks) == 1 and close_toks[0][7] == 0.0
    assert any("Step: Go home." in pr for pr in seen_prompts)
    assert len(res.frames) > 0
    # Verify grid & overlay helpers run cleanly.
    gridded = draw_wrist_grid(np.zeros((120, 160, 3), dtype=np.uint8))
    assert gridded.shape == (120, 160, 3)
    ov = draw_interact_overlay(gridded, gridded, InteractToken(scene_u=0.1, scene_v=-0.1, wrist_visible=1.0))
    assert ov.shape == (120, 320, 3)


def test_prepare_init_checkpoint_14d(tmp_path: Path) -> None:
    import json
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from train_interact_poc import prepare_init_checkpoint

    fake_src = tmp_path / "src_ckpt"
    fake_src.mkdir()
    (fake_src / "config.json").write_text(
        json.dumps(
            {
                "type": "smolvla",
                "input_features": {"observation.state": {"type": "STATE", "shape": [6]}},
                "freeze_vision_encoder": True,
                "train_expert_only": True,
                "train_state_proj": True,
            }
        ),
        encoding="utf-8",
    )
    (fake_src / "model.safetensors").write_bytes(b"stub")
    (fake_src / "policy_preprocessor.json").write_text("{}", encoding="utf-8")

    dst = prepare_init_checkpoint(fake_src, tmp_path / "dst_ckpt", state_dim=14, unfreeze_vision=True)
    cfg = json.loads((dst / "config.json").read_text(encoding="utf-8"))
    assert cfg["input_features"]["observation.state"]["shape"] == [14]
    assert cfg["freeze_vision_encoder"] is False
    assert cfg["train_expert_only"] is False
    assert not (dst / "policy_preprocessor.json").exists()


def test_training_tokens_anchor_lift_and_restrict_wrist_to_descend() -> None:
    import mujoco

    from robot_agent.data.raw_record import PHASE_ID, SIM_STATE_SPEC, RawRun
    from robot_agent.sim.state import PrivilegedState

    scene_cfg, catalog, pack_cfg = load_scene_config(), load_catalog(), load_packing_config()
    ep = generate(1000, catalog=catalog, task_cfg=pack_cfg)

    class _NoRender:
        def render(self, data: object, camera: str) -> None:
            raise RuntimeError("no render")

    follower = SimFollower(scene_cfg, items=ep.items, catalog=catalog, renderer_override=_NoRender())
    follower.reset()
    try:
        pstate = PrivilegedState(follower.model, follower.data)
        items = [it.name for it in ep.items]
        target_name = ep.targets[0]
        oid = items.index(target_name)

        sim_state = np.empty(mujoco.mj_stateSize(follower.model, SIM_STATE_SPEC), dtype=np.float64)
        mujoco.mj_getState(follower.model, follower.data, sim_state, SIM_STATE_SPEC)
        base_pos = np.stack([pstate.body_pose(n)[0] for n in items]).astype(np.float32)
        base_quat = np.stack([pstate.body_pose(n)[1] for n in items]).astype(np.float32)

        # Build 4 frames: approach -> descend -> close -> lift (with object lifted +8 cm in Z on frame 3).
        phases = ["approach", "descend", "close", "lift"]
        pos_seq = np.repeat(base_pos[None, :, :], 4, axis=0)
        pos_seq[3, oid, 2] += 0.08  # lifted 8 cm above tabletop during lift!
        quat_seq = np.repeat(base_quat[None, :, :], 4, axis=0)

        run = RawRun(
            run_dir=Path("synthetic_run"),
            meta={"seed": 1000, "instruction": ep.instruction, "items": items, "targets": list(ep.targets)},
            events=[],
            frames={
                "t": np.arange(4, dtype=np.float64) / 30.0,
                "sim_state": np.repeat(sim_state[None, :], 4, axis=0),
                "phase_id": np.array([PHASE_ID[p] for p in phases]),
                "obj_id": np.array([oid, oid, oid, oid]),
                "retry": np.zeros(4, dtype=np.int32),
                "item_pos": pos_seq,
                "item_quat": quat_seq,
            },
        )
        toks = compute_training_interact_tokens(
            run,
            follower.model,
            follower.data,
            catalog,
            noise_cfg=TokenNoiseConfig(
                scene_bias_px=0.0,
                scene_outlier_prob=0.0,
                scene_frame_jitter_px=0.0,
                axis_bias_deg=0.0,
                wrist_noise_px=0.0,
                wrist_dropout_prob=0.0,
            ),
        )
    finally:
        follower.close()

    # scene_uv during lift (frame 3) must match tabletop approach (frame 0) with zero Z-elevation drift!
    assert np.allclose(toks[3, :2], toks[0, :2], atol=1e-6)
    assert toks[0, 4] == 0.0 and toks[3, 4] == 1.0  # clearance flips 0 -> 1 on lift
    # wrist_visible must ALWAYS be 0 during approach, close, and lift (only descend may activate wrist_uv).
    assert toks[0, 7] == 0.0 and toks[2, 7] == 0.0 and toks[3, 7] == 0.0
