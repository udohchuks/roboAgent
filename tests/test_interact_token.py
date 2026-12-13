"""Fast unit tests for slim InteractToken, pure-2D grasp axis, checks, and fixed harness."""

from __future__ import annotations

import math
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from robot_agent.leaders.smolvla import SmolVLALeader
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
    axis_angle_to_double_vec,
    draw_interact_overlay,
    draw_wrist_grid,
    estimate_2d_grasp_axis,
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

    # Circle -> isotropic -> canonical (1.0, 0.0).
    img_c = np.full((240, 320, 3), (195, 185, 170), dtype=np.uint8)
    cv2.circle(img_c, (160, 120), 22, (230, 180, 30), -1)
    cc, sc = estimate_2d_grasp_axis(img_c, 160.0, 120.0)
    assert (cc, sc) == (1.0, 0.0)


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

    class _MockVLA:
        def set_instruction(self, text: str, t: float | None = None) -> None:
            del text, t

        def reset(self) -> None:
            pass

        def set_interact_token(self, tok: np.ndarray, *, clear_queue: bool = False) -> None:
            del clear_queue
            seen_tokens.append(np.asarray(tok, dtype=np.float32))

        def get_action(self, t: float) -> dict[str, float]:
            del t
            return hal.joint_observation()

    def _mock_vlm(images: list[np.ndarray], prompt: str) -> str:
        del images
        if "Which ONE item" in prompt:
            return ep.targets[0]
        if "0-100 coordinate grid" in prompt:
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
        ),
        record_frames=True,
        obs_cache=obs_cache,
    )
    res = harness.run_episode(ep.instruction)
    follower.close()

    assert res.mean_alpha == 0.0
    assert res.grasp_attempts == 1
    assert len(seen_tokens) > 0
    assert seen_tokens[0].shape == (INTERACT_DIM,)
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
