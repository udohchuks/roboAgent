"""Privileged pick-and-place teacher implementing the Leader protocol."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import yaml

from robot_agent.kinematics.ik import IKResult, ToolIK
from robot_agent.kinematics.trajectory import JointMove, duration_for
from robot_agent.sim.config import SceneConfig, resolve_path
from robot_agent.sim.objects import Catalog, ObjectSpec
from robot_agent.sim.state import PrivilegedState
from robot_agent.sim.units import JOINT_NAMES, to_lerobot, to_sim
from robot_agent.tasks.episode import Episode
from robot_agent.tasks.rules import in_container

DEFAULT_TEACHER_CONFIG = Path("configs/teacher/default.yaml")


@dataclass(frozen=True)
class TeacherIKConfig:
    """IK solver settings for the privileged teacher."""

    max_pos_err_m: float
    max_tilt_deg: float
    orientation_cost: tuple[float, float, float]
    max_iters: int
    dt: float
    damping: float
    posture_cost: float
    max_self_collision_m: float
    air_pos_err_m: float
    air_tilt_slack_deg: float
    grasp_air_pos_err_m: float
    tall_approach_tilt_deg: float
    tall_approach_tilt_cost: float
    lower_max_joint_delta_rad: float


@dataclass(frozen=True)
class TeacherMotionConfig:
    """Heights, speeds, gripper commands, and dwell durations."""

    max_speed_deg_s: float
    min_duration_s: float
    carry_height_m: float
    fallback_carry_height_m: float
    min_grasp_height_m: float
    max_grasp_height_m: float
    approach_clearance_m: float
    approach_fallback_clearance_m: float
    transfer_clearance_m: float
    transfer_min_clearance_m: float
    place_clearance_m: float
    lower_item_clearance_m: float
    min_lower_height_m: float
    retreat_height_m: float
    tall_object_half_height_m: float
    gripper_open_margin_m: float
    gripper_release_margin_m: float
    gripper_min_open_cmd: float
    gripper_close_cmd: float
    gripper_open_cmd: float
    close_wait_s: float
    release_wait_s: float
    back_off_rise_m: float


@dataclass(frozen=True)
class TeacherGripperConfig:
    """Physical SO-101 jaw geometry and grasp clearance offsets."""

    jaw_min_m: float
    jaw_max_m: float
    fixed_jaw_offset_m: float
    jaw_pad_z_offset_m: float
    fixed_jaw_clearance_m: float


@dataclass(frozen=True)
class TeacherPlacementConfig:
    """Container slot offsets, orientation rules, and grasp confirmation bounds."""

    container_slots: tuple[tuple[float, float], ...]
    long_object_length_m: float
    alt_box_max_width_m: float
    in_gripper_min_lift_m: float
    in_gripper_max_dist_m: float


@dataclass(frozen=True)
class TeacherCollisionConfig:
    """Environment and self-collision tolerances and transit path sampling."""

    env_pen_tol_m: float
    fast_accept_pen_m: float
    lower_pen_tol_m: float
    transit_samples: int
    transit_min_delta_rad: float


@dataclass(frozen=True)
class TeacherRetryConfig:
    """Re-planning and retry limits."""

    max_retries_per_object: int
    replan_move_threshold_m: float
    pre_descend_move_limit_m: float
    escaped_jaws_limit_m: float
    arrival_tol_m: float


@dataclass(frozen=True)
class TeacherConfig:
    """Complete teacher configuration loaded from YAML."""

    ik: TeacherIKConfig
    motion: TeacherMotionConfig
    gripper: TeacherGripperConfig
    placement: TeacherPlacementConfig
    collision: TeacherCollisionConfig
    retries: TeacherRetryConfig


def _check_keys(raw: Any, required: set[str], section: str) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise TypeError(f"Section '{section}' must be a mapping, got {type(raw).__name__}")
    keys = set(raw.keys())
    unknown = sorted(keys - required)
    if unknown:
        raise ValueError(f"Unknown key(s) in '{section}': {', '.join(unknown)}")
    missing = sorted(required - keys)
    if missing:
        raise ValueError(f"Missing required key(s) in '{section}': {', '.join(missing)}")
    return raw


def load_teacher_config(path: str | Path | None = None) -> TeacherConfig:
    """Load and validate ``TeacherConfig`` from YAML."""
    cfg_path = resolve_path(DEFAULT_TEACHER_CONFIG if path is None else path)
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    root = _check_keys(
        raw,
        {"ik", "motion", "gripper", "placement", "collision", "retries"},
        "root",
    )

    ik_raw = _check_keys(
        root["ik"],
        {
            "max_pos_err_m",
            "max_tilt_deg",
            "orientation_cost",
            "max_iters",
            "dt",
            "damping",
            "posture_cost",
            "max_self_collision_m",
            "air_pos_err_m",
            "air_tilt_slack_deg",
            "grasp_air_pos_err_m",
            "tall_approach_tilt_deg",
            "tall_approach_tilt_cost",
            "lower_max_joint_delta_rad",
        },
        "ik",
    )
    oc = ik_raw["orientation_cost"]
    if not isinstance(oc, list) or len(oc) != 3:
        raise ValueError("Field 'ik.orientation_cost' must be a list of 3 numbers")
    ik_cfg = TeacherIKConfig(
        max_pos_err_m=float(ik_raw["max_pos_err_m"]),
        max_tilt_deg=float(ik_raw["max_tilt_deg"]),
        orientation_cost=(float(oc[0]), float(oc[1]), float(oc[2])),
        max_iters=int(ik_raw["max_iters"]),
        dt=float(ik_raw["dt"]),
        damping=float(ik_raw["damping"]),
        posture_cost=float(ik_raw["posture_cost"]),
        max_self_collision_m=float(ik_raw["max_self_collision_m"]),
        air_pos_err_m=float(ik_raw["air_pos_err_m"]),
        air_tilt_slack_deg=float(ik_raw["air_tilt_slack_deg"]),
        grasp_air_pos_err_m=float(ik_raw["grasp_air_pos_err_m"]),
        tall_approach_tilt_deg=float(ik_raw["tall_approach_tilt_deg"]),
        tall_approach_tilt_cost=float(ik_raw["tall_approach_tilt_cost"]),
        lower_max_joint_delta_rad=float(ik_raw["lower_max_joint_delta_rad"]),
    )

    m_raw = _check_keys(
        root["motion"],
        {
            "max_speed_deg_s",
            "min_duration_s",
            "carry_height_m",
            "fallback_carry_height_m",
            "min_grasp_height_m",
            "max_grasp_height_m",
            "approach_clearance_m",
            "approach_fallback_clearance_m",
            "transfer_clearance_m",
            "transfer_min_clearance_m",
            "place_clearance_m",
            "lower_item_clearance_m",
            "min_lower_height_m",
            "retreat_height_m",
            "tall_object_half_height_m",
            "gripper_open_margin_m",
            "gripper_release_margin_m",
            "gripper_min_open_cmd",
            "gripper_close_cmd",
            "gripper_open_cmd",
            "close_wait_s",
            "release_wait_s",
            "back_off_rise_m",
        },
        "motion",
    )
    motion_cfg = TeacherMotionConfig(
        max_speed_deg_s=float(m_raw["max_speed_deg_s"]),
        min_duration_s=float(m_raw["min_duration_s"]),
        carry_height_m=float(m_raw["carry_height_m"]),
        fallback_carry_height_m=float(m_raw["fallback_carry_height_m"]),
        min_grasp_height_m=float(m_raw["min_grasp_height_m"]),
        max_grasp_height_m=float(m_raw["max_grasp_height_m"]),
        approach_clearance_m=float(m_raw["approach_clearance_m"]),
        approach_fallback_clearance_m=float(m_raw["approach_fallback_clearance_m"]),
        transfer_clearance_m=float(m_raw["transfer_clearance_m"]),
        transfer_min_clearance_m=float(m_raw["transfer_min_clearance_m"]),
        place_clearance_m=float(m_raw["place_clearance_m"]),
        lower_item_clearance_m=float(m_raw["lower_item_clearance_m"]),
        min_lower_height_m=float(m_raw["min_lower_height_m"]),
        retreat_height_m=float(m_raw["retreat_height_m"]),
        tall_object_half_height_m=float(m_raw["tall_object_half_height_m"]),
        gripper_open_margin_m=float(m_raw["gripper_open_margin_m"]),
        gripper_release_margin_m=float(m_raw["gripper_release_margin_m"]),
        gripper_min_open_cmd=float(m_raw["gripper_min_open_cmd"]),
        gripper_close_cmd=float(m_raw["gripper_close_cmd"]),
        gripper_open_cmd=float(m_raw["gripper_open_cmd"]),
        close_wait_s=float(m_raw["close_wait_s"]),
        release_wait_s=float(m_raw["release_wait_s"]),
        back_off_rise_m=float(m_raw["back_off_rise_m"]),
    )

    g_raw = _check_keys(
        root["gripper"],
        {
            "jaw_min_m",
            "jaw_max_m",
            "fixed_jaw_offset_m",
            "jaw_pad_z_offset_m",
            "fixed_jaw_clearance_m",
        },
        "gripper",
    )
    gripper_cfg = TeacherGripperConfig(
        jaw_min_m=float(g_raw["jaw_min_m"]),
        jaw_max_m=float(g_raw["jaw_max_m"]),
        fixed_jaw_offset_m=float(g_raw["fixed_jaw_offset_m"]),
        jaw_pad_z_offset_m=float(g_raw["jaw_pad_z_offset_m"]),
        fixed_jaw_clearance_m=float(g_raw["fixed_jaw_clearance_m"]),
    )

    p_raw = _check_keys(
        root["placement"],
        {
            "container_slots",
            "long_object_length_m",
            "alt_box_max_width_m",
            "in_gripper_min_lift_m",
            "in_gripper_max_dist_m",
        },
        "placement",
    )
    raw_slots = p_raw["container_slots"]
    if not isinstance(raw_slots, list) or not raw_slots:
        raise ValueError("Field 'placement.container_slots' must be a non-empty list of [x, y] pairs")
    slots: list[tuple[float, float]] = []
    for slot in raw_slots:
        if not isinstance(slot, list) or len(slot) != 2:
            raise ValueError("Each entry in 'placement.container_slots' must have 2 numbers")
        slots.append((float(slot[0]), float(slot[1])))
    placement_cfg = TeacherPlacementConfig(
        container_slots=tuple(slots),
        long_object_length_m=float(p_raw["long_object_length_m"]),
        alt_box_max_width_m=float(p_raw["alt_box_max_width_m"]),
        in_gripper_min_lift_m=float(p_raw["in_gripper_min_lift_m"]),
        in_gripper_max_dist_m=float(p_raw["in_gripper_max_dist_m"]),
    )

    c_raw = _check_keys(
        root["collision"],
        {
            "env_pen_tol_m",
            "fast_accept_pen_m",
            "lower_pen_tol_m",
            "transit_samples",
            "transit_min_delta_rad",
        },
        "collision",
    )
    collision_cfg = TeacherCollisionConfig(
        env_pen_tol_m=float(c_raw["env_pen_tol_m"]),
        fast_accept_pen_m=float(c_raw["fast_accept_pen_m"]),
        lower_pen_tol_m=float(c_raw["lower_pen_tol_m"]),
        transit_samples=int(c_raw["transit_samples"]),
        transit_min_delta_rad=float(c_raw["transit_min_delta_rad"]),
    )

    r_raw = _check_keys(
        root["retries"],
        {
            "max_retries_per_object",
            "replan_move_threshold_m",
            "pre_descend_move_limit_m",
            "escaped_jaws_limit_m",
            "arrival_tol_m",
        },
        "retries",
    )
    retry_cfg = TeacherRetryConfig(
        max_retries_per_object=int(r_raw["max_retries_per_object"]),
        replan_move_threshold_m=float(r_raw["replan_move_threshold_m"]),
        pre_descend_move_limit_m=float(r_raw["pre_descend_move_limit_m"]),
        escaped_jaws_limit_m=float(r_raw["escaped_jaws_limit_m"]),
        arrival_tol_m=float(r_raw["arrival_tol_m"]),
    )
    return TeacherConfig(
        ik=ik_cfg,
        motion=motion_cfg,
        gripper=gripper_cfg,
        placement=placement_cfg,
        collision=collision_cfg,
        retries=retry_cfg,
    )


def make_tool_ik(model: mujoco.MjModel, cfg: TeacherConfig | None = None) -> ToolIK:
    """Build a ``ToolIK`` configured from ``TeacherConfig``."""
    t_cfg = load_teacher_config() if cfg is None else cfg
    return ToolIK(
        model,
        max_pos_err_m=t_cfg.ik.max_pos_err_m,
        max_tilt_deg=t_cfg.ik.max_tilt_deg,
        orientation_cost=t_cfg.ik.orientation_cost,
        max_iters=t_cfg.ik.max_iters,
        dt=t_cfg.ik.dt,
        damping=t_cfg.ik.damping,
        posture_cost=t_cfg.ik.posture_cost,
        max_self_collision_m=t_cfg.ik.max_self_collision_m,
    )


def _grasp_yaw_and_width(obj: ObjectSpec, quat: np.ndarray) -> tuple[float, float]:
    """Return ``(finger_yaw, grasp_width_m)`` so the jaws close across the narrow side."""
    rot = np.empty(9, dtype=np.float64)
    mujoco.mju_quat2Mat(rot, quat)
    rot_m = rot.reshape(3, 3)
    obj_yaw = math.atan2(float(rot_m[1, 0]), float(rot_m[0, 0]))

    if obj.shape in ("box", "mesh"):
        lx, ly, _ = obj.size
        if lx <= ly:
            return obj_yaw, lx
        return obj_yaw + math.pi / 2.0, ly
    if obj.shape == "cylinder":
        radius = obj.size[0]
        if obj.horizontal:
            return obj_yaw + math.pi / 2.0, 2.0 * radius
        # If an upright cylinder (e.g. glue_stick) has tipped onto its side, grasp across it.
        if abs(float(rot_m[2, 2])) < 0.7:
            cyl_yaw = math.atan2(float(rot_m[1, 2]), float(rot_m[0, 2]))
            return cyl_yaw + math.pi / 2.0, 2.0 * radius
        return obj_yaw, 2.0 * radius
    if obj.shape == "sphere":
        return 0.0, 2.0 * obj.size[0]
    raise ValueError(f"Unsupported object shape: {obj.shape!r}")


def _gripper_cmd_for_width(
    width_m: float,
    margin_m: float,
    gripper_cfg: TeacherGripperConfig,
    min_open_cmd: float,
) -> float:
    """Convert desired jaw opening (metres) to LeRobot gripper units (0-100)."""
    desired = width_m + margin_m
    span = gripper_cfg.jaw_max_m - gripper_cfg.jaw_min_m
    cmd = (desired - gripper_cfg.jaw_min_m) / span * 100.0
    return float(max(min_open_cmd, min(100.0, cmd)))


def retry_grasp_order(pairs: list[tuple[float, float]], attempt: int) -> list[tuple[float, float]]:
    """Order the (yaw, width) grasp candidates for a retry so each attempt changes something.

    Attempt 0 keeps the order. Odd attempts flip the grasp (yaw + pi), so the fixed jaw sits
    on the other side of the object; even attempts start from the next candidate yaw.
    Example with candidates [a, b]: attempt 0 -> [a, b], 1 -> [a+pi, b+pi], 2 -> [b, a],
    3 -> [b+pi, a+pi]. With a single candidate only two grasps exist, so attempt 2 repeats 0.
    """
    if attempt <= 0 or not pairs:
        return list(pairs)
    k = (attempt // 2) % len(pairs)
    out = pairs[k:] + pairs[:k]
    if attempt % 2 == 1:
        out = [(y + math.pi, w) for y, w in out]
    return out


class PrivilegedTeacher:
    """State-machine leader that picks and places every target using ``PrivilegedState``."""

    def __init__(
        self,
        scene_cfg: SceneConfig,
        episode: Episode,
        catalog: Catalog,
        state: PrivilegedState,
        ik: ToolIK,
        teacher_cfg: TeacherConfig | None = None,
        gripper_range: tuple[float, float] = (-0.17453, 1.74533),
        on_phase: Callable[[float, str, str], None] | None = None,
        only_objects: list[str] | None = None,
        wide_open_margin_m: float | None = None,
        wide_min_open_cmd: float | None = None,
    ) -> None:
        self.scene_cfg = scene_cfg
        self.episode = episode
        self.catalog = catalog
        self.state = state
        self.ik = ik
        self.cfg = load_teacher_config() if teacher_cfg is None else teacher_cfg
        self._gripper_range = gripper_range
        self._on_phase = on_phase
        self._wide_open_margin_m = wide_open_margin_m
        self._wide_min_open_cmd = wide_min_open_cmd

        if isinstance(episode.targets, list):
            target_map = {name: "box" for name in episode.targets}
        else:
            target_map = dict(episode.targets)

        if only_objects is not None:
            target_map = {name: target_map[name] for name in only_objects if name in target_map}

        self._all_targets = target_map
        self.skipped: dict[str, str] = {}

        # Private collision scratch data tracking all scene objects/containers for obstacle checks.
        model = self.ik._model
        self._col_data = mujoco.MjData(model)
        self._gripper_qadr = int(model.jnt_qposadr[model.joint("gripper").id])
        self._free_body_qadr: dict[str, int] = {}
        for bid in range(1, model.nbody):
            name = model.body(bid).name
            if (name in self.catalog.objects or name in self.catalog.containers) and int(
                model.body_jntnum[bid]
            ) == 1:
                jadr = int(model.body_jntadr[bid])
                if model.jnt_type[jadr] == mujoco.mjtJoint.mjJNT_FREE:
                    self._free_body_qadr[name] = int(model.jnt_qposadr[jadr])
        self._robot_body_ids = set(self.ik._robot_body_ids)
        self._base_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base")
        self._table_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "table")

        self.reset()

    def reset(self) -> None:
        """Reset the teacher state machine to the beginning of the episode."""
        self._remaining: dict[str, str] = dict(self._all_targets)
        self._failed_slots: dict[str, set[int]] = {}
        self._requeues: dict[str, int] = {}
        self._slot_choice: tuple[str, int] | None = None
        self._retries: dict[str, int] = {}
        self.skipped = {}

        self._current_obj: str | None = None
        self._current_container: str | None = None
        self._phase: str = "idle"
        self._planned_obj_pos: np.ndarray | None = None
        self._grasp_yaw: float = 0.0
        self._place_yaw: float = 0.0
        self._grasp_width: float = 0.02
        self._open_cmd: float = self.cfg.motion.gripper_open_cmd
        self._release_open_cmd: float = self.cfg.motion.gripper_open_cmd
        self._descend_z: float | None = None
        self._waypoint_next: dict[str, float] | None = None
        self._current_cmd: dict[str, float] = dict(self.scene_cfg.home_pose)
        self._move: JointMove | None = None
        self._move_start_t: float = 0.0

    @property
    def phase(self) -> str:
        """Current phase name for logging and inspection."""
        return self._phase

    @property
    def finished(self) -> bool:
        """Return True once all objects have been processed and the arm is back at home."""
        return self._phase == "done"

    @property
    def current_object(self) -> str | None:
        """Object the teacher is handling now, or None (idle, going home, done)."""
        return self._current_obj

    @property
    def retry_count(self) -> int:
        """Retries so far for the current object (0 on the first attempt)."""
        return self._retries.get(self._current_obj, 0) if self._current_obj else 0

    def _emit_phase(self, t: float, obj: str, phase: str) -> None:
        if self._on_phase is not None:
            self._on_phase(t, obj, phase)

    def _arm_q_rad(self, pose: dict[str, float]) -> np.ndarray:
        return to_sim(pose, self._gripper_range)[:5]

    def _pose_from_arm_q(self, arm_q_rad: np.ndarray, gripper_cmd: float) -> dict[str, float]:
        full = np.empty(len(JOINT_NAMES), dtype=np.float64)
        full[:5] = arm_q_rad
        full[5] = 0.0
        pose = to_lerobot(full, self._gripper_range)
        pose["gripper.pos"] = float(gripper_cmd)
        return pose

    def _start_move(self, target_pose: dict[str, float], t: float, min_dur: float | None = None) -> None:
        dur = duration_for(
            self._current_cmd,
            target_pose,
            max_speed_deg_s=self.cfg.motion.max_speed_deg_s,
            min_duration_s=self.cfg.motion.min_duration_s if min_dur is None else min_dur,
        )
        self._move = JointMove(dict(self._current_cmd), dict(target_pose), dur)
        self._move_start_t = t

    def _sync_col_data(self) -> None:
        d = self._col_data
        d.qpos[:] = self.ik._model.qpos0
        for name, qadr in self._free_body_qadr.items():
            pos, quat = self.state.body_pose(name)
            d.qpos[qadr : qadr + 3] = pos
            d.qpos[qadr + 3 : qadr + 7] = quat

    def _collision_depth(
        self,
        arm_q: np.ndarray,
        gripper_cmd: float,
        *,
        ignore_bodies: set[str] | None = None,
        include_self: bool = True,
        sync: bool = True,
    ) -> float:
        """Return max robot-to-environment (and optionally self) penetration depth in metres."""
        if sync:
            self._sync_col_data()
        model = self.ik._model
        d = self._col_data
        d.qpos[self.ik._arm_qpos_adr] = arm_q
        g_min, g_max = self._gripper_range
        d.qpos[self._gripper_qadr] = g_min + (float(gripper_cmd) / 100.0) * (g_max - g_min)
        mujoco.mj_kinematics(model, d)
        mujoco.mj_collision(model, d)

        ignore_ids: set[int] = set()
        if ignore_bodies:
            for nm in ignore_bodies:
                bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, nm)
                if bid >= 0:
                    ignore_ids.add(int(bid))

        max_pen = 0.0
        for i in range(d.ncon):
            con = d.contact[i]
            if con.dist >= 0.0:
                continue
            g1, g2 = int(con.geom1), int(con.geom2)
            b1, b2 = int(model.geom_bodyid[g1]), int(model.geom_bodyid[g2])
            r1 = b1 in self._robot_body_ids
            r2 = b2 in self._robot_body_ids
            if r1 and r2:
                if include_self:
                    max_pen = max(max_pen, float(-con.dist))
                continue
            if not (r1 or r2):
                continue
            other_b = b2 if r1 else b1
            other_g = g2 if r1 else g1
            rob_b = b1 if r1 else b2
            if other_b in ignore_ids:
                continue
            if rob_b == self._base_body_id and other_g == self._table_geom_id:
                continue
            max_pen = max(max_pen, float(-con.dist))
        return max_pen

    def _path_env_collision(
        self,
        q_from_pose: dict[str, float],
        q_to_pose: dict[str, float],
        *,
        ignore_bodies: set[str] | None = None,
    ) -> float:
        """Check worst obstacle penetration along a minimum-jerk joint-space move."""
        self._sync_col_data()
        q_a = self._arm_q_rad(q_from_pose)
        q_b = self._arm_q_rad(q_to_pose)
        g_a = float(q_from_pose["gripper.pos"])
        g_b = float(q_to_pose["gripper.pos"])
        n_samples = self.cfg.collision.transit_samples
        worst = 0.0
        for k in range(1, n_samples + 1):
            u = k / (n_samples + 1)
            s = u * u * u * (10.0 + u * (-15.0 + 6.0 * u))
            pen = self._collision_depth(
                q_a + s * (q_b - q_a),
                g_a + s * (g_b - g_a),
                ignore_bodies=ignore_bodies,
                include_self=False,
                sync=False,
            )
            worst = max(worst, pen)
        return worst

    def _make_high_transit_pose(self, target_pose: dict[str, float]) -> dict[str, float] | None:
        cur_q = self._arm_q_rad(self._current_cmd)
        via = dict(self.scene_cfg.home_pose)
        via["shoulder_pan.pos"] = 0.5 * (
            float(self._current_cmd["shoulder_pan.pos"]) + float(target_pose["shoulder_pan.pos"])
        )
        via["wrist_roll.pos"] = float(target_pose["wrist_roll.pos"])
        via["gripper.pos"] = float(target_pose["gripper.pos"])
        if float(np.linalg.norm(cur_q - self._arm_q_rad(via))) < self.cfg.collision.transit_min_delta_rad:
            return None
        return via

    def _live_half_height(self, obj: str) -> float:
        """Return world vertical half-extent (m) of ``obj`` in its current orientation."""
        spec = self.catalog.objects[obj]
        _, quat = self.state.body_pose(obj)
        rot = np.empty(9, dtype=np.float64)
        mujoco.mju_quat2Mat(rot, quat)
        rot_m = rot.reshape(3, 3)
        if spec.shape == "sphere":
            return spec.size[0]
        if spec.shape in ("box", "mesh"):
            hx, hy, hz = spec.size[0] / 2.0, spec.size[1] / 2.0, spec.size[2] / 2.0
            return (
                abs(float(rot_m[2, 0])) * hx
                + abs(float(rot_m[2, 1])) * hy
                + abs(float(rot_m[2, 2])) * hz
            )
        if spec.shape == "cylinder":
            r, hl = spec.size[0], spec.size[1] / 2.0
            axis = rot_m[:, 0] if spec.horizontal else rot_m[:, 2]
            sin_t = math.sqrt(max(0.0, 1.0 - float(axis[2]) ** 2))
            return abs(float(axis[2])) * hl + sin_t * r
        return spec.resting_z_offset()

    def _solve_with_carry_fallback(
        self,
        xy: tuple[float, float],
        yaw: float,
        table_z: float,
        height: float | None = None,
        *,
        allow_flip: bool = True,
        allow_lower_fallback: bool = True,
    ) -> IKResult:
        q_start = self._arm_q_rad(self._current_cmd)
        q_home = self._arm_q_rad(self.scene_cfg.home_pose)
        h_primary = self.cfg.motion.carry_height_m if height is None else height
        air_err = self.cfg.ik.air_pos_err_m
        tilt_lim = self.cfg.ik.max_tilt_deg + self.cfg.ik.air_tilt_slack_deg

        def _acceptable(r: IKResult) -> bool:
            return r.ok or (r.pos_err_m <= air_err and r.tilt_deg <= tilt_lim)

        res = self.ik.solve((xy[0], xy[1], table_z + h_primary), yaw, q_start, allow_flip=allow_flip)
        if _acceptable(res):
            return IKResult(res.q, res.pos_err_m, res.tilt_deg, True)
        res_home = self.ik.solve(
            (xy[0], xy[1], table_z + h_primary), yaw, q_home, allow_flip=allow_flip
        )
        if _acceptable(res_home):
            return IKResult(res_home.q, res_home.pos_err_m, res_home.tilt_deg, True)
        h_fallback = self.cfg.motion.fallback_carry_height_m
        if allow_lower_fallback and abs(h_fallback - h_primary) > 1e-6:
            res_fb = self.ik.solve(
                (xy[0], xy[1], table_z + h_fallback), yaw, q_start, allow_flip=allow_flip
            )
            if _acceptable(res_fb):
                return IKResult(res_fb.q, res_fb.pos_err_m, res_fb.tilt_deg, True)
            res_fb_home = self.ik.solve(
                (xy[0], xy[1], table_z + h_fallback), yaw, q_home, allow_flip=allow_flip
            )
            if _acceptable(res_fb_home):
                return IKResult(res_fb_home.q, res_fb_home.pos_err_m, res_fb_home.tilt_deg, True)
        return res

    def _select_next_object(self) -> tuple[str, str] | None:
        if not self._remaining:
            return None
        grip_xy = self.state.gripper_pose()[0][:2]
        tall_thresh = self.cfg.motion.tall_object_half_height_m
        best_name = min(
            sorted(self._remaining),
            key=lambda name: (
                0 if self._live_half_height(name) > tall_thresh else 1,
                float(np.linalg.norm(self.state.body_pose(name)[0][:2] - grip_xy)),
            ),
        )
        return best_name, self._remaining[best_name]

    def _skip_current(self, t: float, reason: str) -> None:
        assert self._current_obj is not None
        obj = self._current_obj
        self.skipped[obj] = reason
        self._remaining.pop(obj, None)
        self._emit_phase(t, obj, f"skip ({reason})")
        self._current_obj = None
        self._current_container = None
        self._plan_next_or_home(t)

    def _retry_or_skip(self, t: float, reason: str) -> None:
        assert self._current_obj is not None
        obj = self._current_obj
        count = self._retries.get(obj, 0) + 1
        self._retries[obj] = count
        if count > self.cfg.retries.max_retries_per_object:
            self._skip_current(t, reason)
            return
        self._emit_phase(t, obj, f"retry {count} ({reason})")
        self._plan_back_off(t)

    def _plan_back_off(self, t: float) -> None:
        """Before a retry: open the gripper and rise straight up, then approach again.

        Without this the retry jumps straight into a new approach, which no single
        instruction ("Back off.") could describe in the training data.
        """
        assert self._current_obj is not None
        obj = self._current_obj
        table_z = float(self.state.body_pose("base")[0][2])
        grip_pos, _ = self.state.gripper_pose()
        rise_h = max(
            float(grip_pos[2]) - table_z + self.cfg.motion.back_off_rise_m,
            self.cfg.motion.fallback_carry_height_m,
        )
        res = self._solve_with_carry_fallback(
            (float(grip_pos[0]), float(grip_pos[1])),
            self._grasp_yaw,
            table_z,
            height=rise_h,
            allow_flip=False,
            allow_lower_fallback=True,
        )
        if not res.ok:
            self._plan_approach(t)
            return
        self._phase = "back_off"
        self._emit_phase(t, obj, "back_off")
        self._start_move(self._pose_from_arm_q(res.q, self._open_cmd), t)

    def _plan_next_or_home(self, t: float) -> None:
        nxt = self._select_next_object()
        if nxt is None:
            self._phase = "home"
            self._emit_phase(t, "arm", "home")
            self._start_move(self.scene_cfg.home_pose, t)
            return
        self._current_obj, self._current_container = nxt
        self._plan_approach(t)

    def _grasp_target_xy(
        self,
        obj_xy: tuple[float, float],
        yaw: float,
        width_m: float,
        *,
        fixed_clearance_override: float | None = None,
    ) -> tuple[float, float]:
        if fixed_clearance_override is not None:
            fixed_clearance = float(fixed_clearance_override)
        else:
            fixed_clearance = min(
                self.cfg.gripper.fixed_jaw_clearance_m,
                0.5 * self.cfg.motion.gripper_open_margin_m,
            )
        offset = self.cfg.gripper.fixed_jaw_offset_m - (0.5 * width_m + fixed_clearance)
        return (
            obj_xy[0] + offset * math.cos(yaw),
            obj_xy[1] + offset * math.sin(yaw),
        )

    def _effective_fixed_clearance(self, width_m: float, gripper_cmd: float | None) -> float | None:
        """Center the object symmetrically between open jaws when wide-gripper mode is active."""
        if self._wide_open_margin_m is None or gripper_cmd is None:
            return None
        span = self.cfg.gripper.jaw_max_m - self.cfg.gripper.jaw_min_m
        opening_m = self.cfg.gripper.jaw_min_m + (float(gripper_cmd) / 100.0) * span
        margin_m = max(0.0, opening_m - float(width_m))
        return min(0.015, 0.5 * margin_m)

    def _solve_grasp_pose(
        self,
        obj_xy: tuple[float, float],
        z: float,
        yaw: float,
        width_m: float,
        *,
        allow_flip: bool = True,
        ignore_obj: str | None = None,
        gripper_cmd: float | None = None,
        tilt_cost_override: float | None = None,
        max_tilt_override: float | None = None,
    ) -> tuple[IKResult, float, float]:
        """Solve IK for a grasp pose, ranking open-jaw obstacle-free configurations first."""
        q_start = self._arm_q_rad(self._current_cmd)
        q_home = self._arm_q_rad(self.scene_cfg.home_pose)
        candidates = (yaw, yaw + math.pi) if allow_flip else (yaw,)
        gcmd = self._open_cmd if gripper_cmd is None else gripper_cmd
        fixed_clr = self._effective_fixed_clearance(width_m, gcmd)
        ignore = {ignore_obj} if ignore_obj else set()
        self._sync_col_data()

        pen_tol = self.cfg.collision.env_pen_tol_m
        fast_pen = self.cfg.collision.fast_accept_pen_m
        grasp_air_err = self.cfg.ik.grasp_air_pos_err_m
        tilt_lim = self.cfg.ik.max_tilt_deg if max_tilt_override is None else max_tilt_override

        best: tuple[tuple[Any, ...], IKResult, float, float] | None = None
        for cand_yaw in candidates:
            tx, ty = self._grasp_target_xy(
                obj_xy, cand_yaw, width_m, fixed_clearance_override=fixed_clr
            )
            for seed in (q_start, q_home):
                res = self.ik.solve(
                    (tx, ty, z),
                    cand_yaw,
                    seed,
                    allow_flip=False,
                    tilt_cost_override=tilt_cost_override,
                    max_tilt_override=max_tilt_override,
                )
                pen = self._collision_depth(
                    res.q, gcmd, ignore_bodies=ignore, include_self=True, sync=False
                )
                usable = res.ok or (res.pos_err_m <= grasp_air_err and res.tilt_deg <= tilt_lim)
                key = (
                    0 if usable else 1,
                    1 if pen > pen_tol else 0,
                    0 if res.ok else 1,
                    round(pen, 4),
                    round(res.pos_err_m, 4) if not res.ok else 0.0,
                    float(np.linalg.norm(res.q - q_start)),
                )
                if best is None or key < best[0]:
                    best = (key, res, cand_yaw, pen)
                if res.ok and pen <= fast_pen:
                    break
        assert best is not None
        return best[1], best[2], best[3]

    def _candidate_yaws_for_obj(self, obj: str, obj_quat: np.ndarray) -> list[tuple[float, float]]:
        spec = self.catalog.objects[obj]
        yaw, width = _grasp_yaw_and_width(spec, obj_quat)
        out = [(yaw, width)]
        if spec.shape == "sphere":
            for k in range(1, 4):
                out.append((yaw + k * math.pi / 4.0, width))
        elif spec.shape == "cylinder" and not spec.horizontal:
            rot = np.empty(9, dtype=np.float64)
            mujoco.mju_quat2Mat(rot, obj_quat)
            if abs(float(rot.reshape(3, 3)[2, 2])) >= 0.7:
                for k in range(1, 4):
                    out.append((yaw + k * math.pi / 4.0, width))
        elif spec.shape in ("box", "mesh"):
            lx, ly, _ = spec.size
            other_w = max(lx, ly)
            if other_w <= self.cfg.placement.alt_box_max_width_m and abs(lx - ly) > 1e-4:
                out.append((yaw + math.pi / 2.0, other_w))
        return out

    def _plan_approach(self, t: float) -> None:
        assert self._current_obj is not None
        obj = self._current_obj
        # Every new attempt picks its placement slot afresh from the current box contents.
        self._slot_choice = None
        obj_pos, obj_quat = self.state.body_pose(obj)
        yaw_width_pairs = self._candidate_yaws_for_obj(obj, obj_quat)
        # A retry must change something: start from another candidate yaw, and on odd
        # attempts flip the grasp so the fixed jaw sits on the other side of the object.
        yaw_width_pairs = retry_grasp_order(yaw_width_pairs, self._retries.get(obj, 0))

        table_z = float(self.state.body_pose("base")[0][2])
        obj_top_h = 2.0 * self._live_half_height(obj)
        is_tall = obj_top_h > 2.0 * self.cfg.motion.tall_object_half_height_m
        approach_h = max(
            self.cfg.motion.carry_height_m, obj_top_h + self.cfg.motion.approach_clearance_m
        )
        fallback_h = max(
            self.cfg.motion.fallback_carry_height_m,
            obj_top_h + self.cfg.motion.approach_fallback_clearance_m,
        )
        desired_grasp_z = min(
            float(obj_pos[2]) - self.cfg.gripper.jaw_pad_z_offset_m,
            table_z + self.cfg.motion.max_grasp_height_m,
        )
        grasp_z = max(desired_grasp_z, table_z + self.cfg.motion.min_grasp_height_m)

        pen_tol = self.cfg.collision.env_pen_tol_m
        fast_pen = self.cfg.collision.fast_accept_pen_m
        grasp_air_err = self.cfg.ik.grasp_air_pos_err_m
        min_tall_site_z = table_z + obj_top_h + self.cfg.motion.approach_fallback_clearance_m

        best_pair = None
        for cand_yaw, cand_w in yaw_width_pairs:
            tight_cmd = _gripper_cmd_for_width(
                cand_w,
                self.cfg.motion.gripper_open_margin_m,
                self.cfg.gripper,
                self.cfg.motion.gripper_min_open_cmd,
            )
            open_cmds: list[float] = [tight_cmd]
            if self._wide_open_margin_m is not None:
                wide_cmd = _gripper_cmd_for_width(
                    cand_w,
                    float(self._wide_open_margin_m),
                    self.cfg.gripper,
                    float(
                        self.cfg.motion.gripper_min_open_cmd
                        if self._wide_min_open_cmd is None
                        else self._wide_min_open_cmd
                    ),
                )
                if wide_cmd > tight_cmd + 0.5:
                    # Prefer wide jaw aperture when obstacle-free; fall back to tight near neighbors.
                    open_cmds = [wide_cmd, tight_cmd]

            for open_cmd in open_cmds:
                grasp_res, pref_yaw, g_pen = self._solve_grasp_pose(
                    (float(obj_pos[0]), float(obj_pos[1])),
                    grasp_z,
                    cand_yaw,
                    cand_w,
                    allow_flip=True,
                    ignore_obj=obj,
                    gripper_cmd=open_cmd,
                )
                grasp_usable = grasp_res.ok or (
                    grasp_res.pos_err_m <= grasp_air_err and grasp_res.tilt_deg <= self.cfg.ik.max_tilt_deg
                )
                allow_flip = not (grasp_usable and g_pen <= pen_tol)
                app_res, chosen_yaw, a_pen = self._solve_grasp_pose(
                    (float(obj_pos[0]), float(obj_pos[1])),
                    table_z + approach_h,
                    pref_yaw,
                    cand_w,
                    allow_flip=allow_flip,
                    ignore_obj=None,
                    gripper_cmd=open_cmd,
                )
                if not app_res.ok or a_pen > pen_tol or (is_tall and self.ik.site_z_for(app_res.q) < min_tall_site_z):
                    fb_res, fb_yaw, fb_pen = self._solve_grasp_pose(
                        (float(obj_pos[0]), float(obj_pos[1])),
                        table_z + fallback_h,
                        pref_yaw,
                        cand_w,
                        allow_flip=allow_flip,
                        ignore_obj=None,
                        gripper_cmd=open_cmd,
                    )
                    if is_tall and (not app_res.ok or self.ik.site_z_for(app_res.q) < min_tall_site_z):
                        for h_tall in (approach_h, fallback_h):
                            t_res, t_yaw, t_pen = self._solve_grasp_pose(
                                (float(obj_pos[0]), float(obj_pos[1])),
                                table_z + h_tall,
                                pref_yaw,
                                cand_w,
                                allow_flip=True,
                                ignore_obj=None,
                                gripper_cmd=open_cmd,
                                tilt_cost_override=self.cfg.ik.tall_approach_tilt_cost,
                                max_tilt_override=self.cfg.ik.tall_approach_tilt_deg,
                            )
                            if t_res.ok and self.ik.site_z_for(t_res.q) >= min_tall_site_z:
                                app_res, chosen_yaw, a_pen = t_res, t_yaw, t_pen
                                break
                    elif (fb_res.ok and fb_pen < a_pen) or (
                        not app_res.ok and fb_res.pos_err_m < app_res.pos_err_m
                    ):
                        app_res, chosen_yaw, a_pen = fb_res, fb_yaw, fb_pen

                app_usable = app_res.ok or app_res.pos_err_m <= grasp_air_err
                desc_pen = 0.0
                if open_cmd > tight_cmd + 0.5 and grasp_usable and app_usable:
                    desc_pen = self._path_env_collision(
                        self._pose_from_arm_q(app_res.q, open_cmd),
                        self._pose_from_arm_q(grasp_res.q, open_cmd),
                        ignore_bodies={obj},
                    )
                worst_pen = max(g_pen, a_pen, desc_pen)
                score = (
                    0 if (grasp_usable and app_usable) else 1,
                    0 if worst_pen <= pen_tol else 1,
                    round(g_pen + a_pen + desc_pen, 4),
                    -round(open_cmd, 1) if self._wide_open_margin_m is not None else 0.0,
                    app_res.pos_err_m,
                )
                if best_pair is None or score < best_pair[0]:
                    best_pair = (score, cand_w, open_cmd, app_res, chosen_yaw)
                if grasp_res.ok and app_res.ok and worst_pen <= fast_pen:
                    break
            if (
                best_pair is not None
                and best_pair[0][0] == 0
                and best_pair[0][1] == 0
                and best_pair[0][2] <= fast_pen
            ):
                break

        assert best_pair is not None
        _, width, open_cmd, res, chosen_yaw = best_pair
        self._grasp_width = width
        self._open_cmd = open_cmd
        self._planned_obj_pos = obj_pos.copy()

        if not res.ok and res.pos_err_m > self.cfg.retries.pre_descend_move_limit_m:
            self._skip_current(t, f"approach IK failed (err={res.pos_err_m:.3f}m)")
            return

        self._grasp_yaw = chosen_yaw
        target_pose = self._pose_from_arm_q(res.q, self._open_cmd)
        if self._path_env_collision(self._current_cmd, target_pose, ignore_bodies=set()) > pen_tol:
            via_pose = self._make_high_transit_pose(target_pose)
            if via_pose is not None:
                self._phase = "approach_via"
                self._waypoint_next = target_pose
                self._emit_phase(t, obj, "approach_via")
                self._start_move(via_pose, t)
                return

        self._phase = "approach"
        self._emit_phase(t, obj, "approach")
        self._start_move(target_pose, t)

    def _plan_descend(self, t: float) -> None:
        assert self._current_obj is not None
        obj = self._current_obj
        obj_pos, _ = self.state.body_pose(obj)
        if self._planned_obj_pos is not None:
            moved = float(np.linalg.norm(obj_pos[:2] - self._planned_obj_pos[:2]))
            limit = max(
                self.cfg.retries.pre_descend_move_limit_m,
                self.cfg.retries.replan_move_threshold_m,
            )
            if moved > limit:
                self._retry_or_skip(t, "object moved before descend")
                return

        table_z = float(self.state.body_pose("base")[0][2])
        desired_z = min(
            float(obj_pos[2]) - self.cfg.gripper.jaw_pad_z_offset_m,
            table_z + self.cfg.motion.max_grasp_height_m,
        )
        grasp_z = max(desired_z, table_z + self.cfg.motion.min_grasp_height_m)
        res, chosen_yaw, pen = self._solve_grasp_pose(
            (float(obj_pos[0]), float(obj_pos[1])),
            grasp_z,
            self._grasp_yaw,
            self._grasp_width,
            allow_flip=False,
            ignore_obj=obj,
            gripper_cmd=self._open_cmd,
        )
        pen_tol = self.cfg.collision.env_pen_tol_m
        grasp_air_err = self.cfg.ik.grasp_air_pos_err_m
        usable = res.ok or (res.pos_err_m <= grasp_air_err and res.tilt_deg <= self.cfg.ik.max_tilt_deg)
        if not usable or pen > pen_tol:
            res2, yaw2, pen2 = self._solve_grasp_pose(
                (float(obj_pos[0]), float(obj_pos[1])),
                grasp_z,
                self._grasp_yaw,
                self._grasp_width,
                allow_flip=True,
                ignore_obj=obj,
                gripper_cmd=self._open_cmd,
            )
            usable2 = res2.ok or (
                res2.pos_err_m <= grasp_air_err and res2.tilt_deg <= self.cfg.ik.max_tilt_deg
            )
            if (usable2 and pen2 < pen) or (not usable and res2.pos_err_m < res.pos_err_m):
                res, chosen_yaw, pen = res2, yaw2, pen2

        if not res.ok and res.pos_err_m > self.cfg.retries.replan_move_threshold_m:
            self._retry_or_skip(t, f"descend IK failed (err={res.pos_err_m:.3f}m)")
            return
        self._grasp_yaw = chosen_yaw
        self._descend_z = grasp_z

        self._planned_obj_pos = obj_pos.copy()
        self._phase = "descend"
        self._emit_phase(t, obj, "descend")
        self._start_move(self._pose_from_arm_q(res.q, self._open_cmd), t)

    def _plan_close(self, t: float) -> None:
        assert self._current_obj is not None
        # Close only once the gripper has actually reached grasp height. A finger resting on a
        # neighbour or on the object top leaves it high, and closing there grabs air.
        if self._descend_z is not None:
            grip_pos, _ = self.state.gripper_pose()
            high_by = float(grip_pos[2]) - self._descend_z
            if high_by > self.cfg.retries.arrival_tol_m:
                self._retry_or_skip(t, f"blocked above grasp height ({high_by:.3f}m)")
                return
        target = dict(self._current_cmd)
        target["gripper.pos"] = self.cfg.motion.gripper_close_cmd
        self._phase = "close"
        self._emit_phase(t, self._current_obj, "close")
        # Close gripper immediately and hold for close_wait_s so clamping force settles before lift.
        self._move = JointMove(dict(target), dict(target), self.cfg.motion.close_wait_s)
        self._move_start_t = t

    def _plan_lift(self, t: float) -> None:
        assert self._current_obj is not None
        obj = self._current_obj
        obj_pos, _ = self.state.body_pose(obj)
        grip_pos, _ = self.state.gripper_pose()
        if float(np.linalg.norm(obj_pos[:2] - grip_pos[:2])) > self.cfg.retries.escaped_jaws_limit_m:
            self._retry_or_skip(t, "object escaped jaws before lift")
            return
        # Empty grasp: the jaws closed but are not pressing the object. Back off at once
        # instead of lifting and carrying nothing (as a person would on feeling an empty grip).
        if not self.state.held_between_jaws(obj):
            self._retry_or_skip(t, "empty grasp")
            return

        table_z = float(self.state.body_pose("base")[0][2])
        res = self._solve_with_carry_fallback(
            (float(grip_pos[0]), float(grip_pos[1])),
            self._grasp_yaw,
            table_z,
            allow_flip=False,
            allow_lower_fallback=True,
        )
        if not res.ok:
            self._skip_current(t, f"lift IK failed (err={res.pos_err_m:.3f}m)")
            return

        self._phase = "lift"
        self._emit_phase(t, obj, "lift")
        self._start_move(self._pose_from_arm_q(res.q, self.cfg.motion.gripper_close_cmd), t)

    def _object_in_gripper(self, obj: str) -> bool:
        table_z = float(self.state.body_pose("base")[0][2])
        rest_z = table_z + self.catalog.resting_z_offset(obj)
        obj_pos, _ = self.state.body_pose(obj)
        grip_pos, _ = self.state.gripper_pose()
        lifted = float(obj_pos[2]) > rest_z + self.cfg.placement.in_gripper_min_lift_m
        near_gripper = float(np.linalg.norm(obj_pos - grip_pos)) < self.cfg.placement.in_gripper_max_dist_m
        return lifted and near_gripper

    def _current_slot_index(self, container: str, obj: str) -> int:
        """Return this attempt's placement slot, choosing it once per attempt."""
        if self._slot_choice is None or self._slot_choice[0] != obj:
            self._slot_choice = (obj, self._choose_slot_index(container, obj))
        return self._slot_choice[1]

    def _choose_slot_index(self, container: str, obj: str) -> int:
        """Pick the slot with the most free space around it (privileged: reads packed items).

        Slots are ranked by: not already missed by this object, object footprint fits
        inside the cavity, then largest clearance to items already packed. This keeps
        later items from landing on top of earlier ones (e.g. the 51 mm foam brick).
        """
        slots = self.cfg.placement.container_slots
        cont_spec = self.catalog.containers[container]
        ix, iy, _ = cont_spec.inner_size
        c_pos, c_quat = self.state.body_pose(container)
        rot = np.empty(9, dtype=np.float64)
        mujoco.mju_quat2Mat(rot, c_quat)
        rot_m = rot.reshape(3, 3)
        r_obj = self.catalog.objects[obj].footprint_radius()

        packed: list[tuple[np.ndarray, float]] = []
        for other in self._free_body_qadr:
            if other == obj or other not in self.catalog.objects:
                continue
            if in_container(self.state, other, container, self.catalog):
                op, _ = self.state.body_pose(other)
                packed.append((op[:2].copy(), self.catalog.objects[other].footprint_radius()))

        missed = self._failed_slots.get(obj, set())
        best_idx = 0
        best_key: tuple[bool, bool, float] | None = None
        for idx, (dx, dy) in enumerate(slots):
            fits = abs(dx) + r_obj <= ix / 2.0 and abs(dy) + r_obj <= iy / 2.0
            world_xy = c_pos[:2] + (rot_m @ np.array([dx, dy, 0.0], dtype=np.float64))[:2]
            clearance = min(
                (float(np.linalg.norm(world_xy - p_xy)) - r_p - r_obj for p_xy, r_p in packed),
                default=math.inf,
            )
            key = (idx not in missed, fits, clearance)
            if best_key is None or key > best_key:
                best_key = key
                best_idx = idx
        return best_idx

    def _slot_world_xy_and_yaw(
        self,
        container: str,
        obj: str,
        yaw_override: float | None = None,
    ) -> tuple[tuple[float, float], float]:
        obj_spec = self.catalog.objects[obj]
        c_pos, c_quat = self.state.body_pose(container)
        rot = np.empty(9, dtype=np.float64)
        mujoco.mju_quat2Mat(rot, c_quat)
        rot_m = rot.reshape(3, 3)

        ref_yaw = self._grasp_yaw if yaw_override is None else yaw_override
        is_long = (
            obj_spec.shape == "cylinder"
            and obj_spec.horizontal
            and obj_spec.size[1] >= self.cfg.placement.long_object_length_m
        ) or (
            obj_spec.shape in ("box", "mesh")
            and max(obj_spec.size[0], obj_spec.size[1]) >= self.cfg.placement.long_object_length_m
        )
        if is_long:
            dx, dy = 0.0, 0.0
            cont_yaw = math.atan2(float(rot_m[1, 0]), float(rot_m[0, 0]))
            ix, iy, _ = self.catalog.containers[container].inner_size
            diag_angle = math.atan2(iy, ix)
            base_yaw = cont_yaw + diag_angle + math.pi / 2.0
            diff = (base_yaw - ref_yaw + math.pi) % (2.0 * math.pi) - math.pi
            if abs(diff) > math.pi / 2.0:
                base_yaw += math.pi
            place_yaw = base_yaw
        else:
            slot_idx = self._current_slot_index(container, obj)
            dx, dy = self.cfg.placement.container_slots[slot_idx]
            place_yaw = ref_yaw

        world_offset = rot_m @ np.array([dx, dy, 0.0], dtype=np.float64)
        closed_offset = max(0.0, self.cfg.gripper.fixed_jaw_offset_m - 0.5 * self._grasp_width)
        tx = float(c_pos[0] + world_offset[0]) + closed_offset * math.cos(place_yaw)
        ty = float(c_pos[1] + world_offset[1]) + closed_offset * math.sin(place_yaw)
        return (tx, ty), place_yaw

    def _plan_transfer(self, t: float) -> None:
        assert self._current_obj is not None and self._current_container is not None
        obj = self._current_obj
        if not self._object_in_gripper(obj):
            self._retry_or_skip(t, "object not in gripper after lift")
            return

        table_z = float(self.state.body_pose("base")[0][2])
        cont_spec = self.catalog.containers[self._current_container]
        wall_top = cont_spec.wall + cont_spec.inner_size[2]
        obj_pos, _ = self.state.body_pose(obj)
        grip_pos, _ = self.state.gripper_pose()
        half_h = self._live_half_height(obj)
        bottom_below_grip = max(0.0, float(grip_pos[2] - obj_pos[2])) + half_h
        min_safe_h = wall_top + bottom_below_grip + self.cfg.motion.transfer_min_clearance_m
        transfer_h = max(
            self.cfg.motion.carry_height_m,
            wall_top + bottom_below_grip + self.cfg.motion.transfer_clearance_m,
        )

        slot_xy_0, place_yaw_0 = self._slot_world_xy_and_yaw(self._current_container, obj)
        slot_xy_pi, place_yaw_pi = self._slot_world_xy_and_yaw(
            self._current_container, obj, yaw_override=place_yaw_0 + math.pi
        )
        q_start = self._arm_q_rad(self._current_cmd)
        q_home = self._arm_q_rad(self.scene_cfg.home_pose)
        air_err = self.cfg.ik.air_pos_err_m
        tilt_lim = self.cfg.ik.max_tilt_deg + self.cfg.ik.air_tilt_slack_deg

        chosen: tuple[IKResult, float] | None = None
        for h_try in (transfer_h, transfer_h + self.cfg.motion.transfer_clearance_m, min_safe_h):
            for s_xy, py in ((slot_xy_0, place_yaw_0), (slot_xy_pi, place_yaw_pi)):
                for seed in (q_start, q_home):
                    r = self.ik.solve((s_xy[0], s_xy[1], table_z + h_try), py, seed, allow_flip=False)
                    if r.ok or (r.pos_err_m <= air_err and r.tilt_deg <= tilt_lim):
                        chosen = (IKResult(r.q, r.pos_err_m, r.tilt_deg, True), py)
                        break
                if chosen is not None:
                    break
            if chosen is not None:
                break

        if chosen is None:
            for s_xy, py in ((slot_xy_0, place_yaw_0), (slot_xy_pi, place_yaw_pi)):
                r = self.ik.solve(
                    (s_xy[0], s_xy[1], table_z + min_safe_h),
                    py,
                    q_home,
                    allow_flip=False,
                    tilt_cost_override=self.cfg.ik.tall_approach_tilt_cost,
                    max_tilt_override=self.cfg.ik.tall_approach_tilt_deg,
                )
                if r.ok or r.pos_err_m <= air_err:
                    chosen = (IKResult(r.q, r.pos_err_m, r.tilt_deg, True), py)
                    break

        if chosen is None:
            self._skip_current(t, "transfer IK failed")
            return

        res, chosen_yaw = chosen
        self._place_yaw = chosen_yaw
        target_pose = self._pose_from_arm_q(res.q, self.cfg.motion.gripper_close_cmd)
        # The path check cannot see the carried object, so the carry always goes over a high
        # waypoint. It moves directly only when the arm is already close to that waypoint.
        via_pose = self._make_high_transit_pose(target_pose)
        if via_pose is not None:
            self._phase = "transfer_via"
            self._waypoint_next = target_pose
            self._emit_phase(t, obj, "transfer_via")
            self._start_move(via_pose, t)
            return

        self._phase = "transfer"
        self._emit_phase(t, obj, "transfer")
        self._start_move(target_pose, t)

    def _plan_lower(self, t: float) -> None:
        assert self._current_obj is not None and self._current_container is not None
        obj = self._current_obj
        if not self._object_in_gripper(obj):
            self._retry_or_skip(t, "object dropped during transfer")
            return
        cont = self._current_container
        cont_spec = self.catalog.containers[cont]
        c_pos, _ = self.state.body_pose(cont)
        floor_top_z = float(c_pos[2]) + cont_spec.wall
        wall_top_z = floor_top_z + cont_spec.inner_size[2]

        release_open = min(
            self.cfg.motion.gripper_open_cmd,
            _gripper_cmd_for_width(
                self._grasp_width,
                self.cfg.motion.gripper_release_margin_m,
                self.cfg.gripper,
                self.cfg.motion.gripper_min_open_cmd,
            ),
        )
        self._release_open_cmd = release_open

        slot_xy, place_yaw = self._slot_world_xy_and_yaw(cont, obj, yaw_override=self._place_yaw)
        closed_offset = max(0.0, self.cfg.gripper.fixed_jaw_offset_m - 0.5 * self._grasp_width)
        target_obj_x = slot_xy[0] - closed_offset * math.cos(place_yaw)
        target_obj_y = slot_xy[1] - closed_offset * math.sin(place_yaw)

        max_occ_z = floor_top_z
        for other in self._free_body_qadr:
            if other == obj or other not in self.catalog.objects:
                continue
            if in_container(self.state, other, cont, self.catalog):
                op, _ = self.state.body_pose(other)
                other_spec = self.catalog.objects[other]
                other_hh = self._live_half_height(other)
                other_r = (
                    other_spec.size[0]
                    if (other_spec.shape == "cylinder" and not other_spec.horizontal and other_hh > 0.025)
                    else other_spec.footprint_radius()
                )
                if math.hypot(float(op[0]) - target_obj_x, float(op[1]) - target_obj_y) <= other_r + 0.012:
                    max_occ_z = max(max_occ_z, float(op[2]) + other_hh)

        obj_pos, _ = self.state.body_pose(obj)
        grip_pos, _ = self.state.gripper_pose()
        below_grip = max(0.0, float(grip_pos[2] - obj_pos[2])) + self._live_half_height(obj)

        table_z = float(self.state.body_pose("base")[0][2])
        top_lower_z = wall_top_z + self.cfg.motion.place_clearance_m
        desired_lower_z = max(
            max_occ_z + self.cfg.motion.lower_item_clearance_m + below_grip,
            table_z + self.cfg.motion.min_lower_height_m,
        )
        desired_lower_z = min(desired_lower_z, top_lower_z)

        q_start = self._arm_q_rad(self._current_cmd)
        max_delta = self.cfg.ik.lower_max_joint_delta_rad

        z_cands = [desired_lower_z]
        if top_lower_z - desired_lower_z > 0.012:
            z_cands.append(0.5 * (desired_lower_z + top_lower_z))
        if top_lower_z - desired_lower_z > 0.004:
            z_cands.append(top_lower_z)

        chosen_res: IKResult | None = None
        self._sync_col_data()
        lower_tol = self.cfg.collision.lower_pen_tol_m
        for z_try in z_cands:
            res = self.ik.solve((slot_xy[0], slot_xy[1], z_try), place_yaw, q_start, allow_flip=False)
            if res.ok and float(np.linalg.norm(res.q - q_start)) <= max_delta:
                pen_closed = self._collision_depth(
                    res.q,
                    self.cfg.motion.gripper_close_cmd,
                    ignore_bodies={obj},
                    include_self=True,
                    sync=False,
                )
                pen_open = self._collision_depth(
                    res.q, release_open, ignore_bodies={obj}, include_self=True, sync=False
                )
                if max(pen_closed, pen_open) <= lower_tol:
                    chosen_res = res
                    break

        if chosen_res is None:
            res = self.ik.solve(
                (slot_xy[0], slot_xy[1], top_lower_z), place_yaw, q_start, allow_flip=False
            )
            if not res.ok or float(np.linalg.norm(res.q - q_start)) > max_delta:
                self._plan_release(t)
                return
            chosen_res = res

        self._phase = "lower"
        self._emit_phase(t, obj, "lower")
        self._start_move(self._pose_from_arm_q(chosen_res.q, self.cfg.motion.gripper_close_cmd), t)

    def _plan_release(self, t: float) -> None:
        assert self._current_obj is not None and self._current_container is not None
        target = dict(self._current_cmd)
        target["gripper.pos"] = self._release_open_cmd
        self._phase = "release"
        self._emit_phase(t, self._current_obj, "release")
        self._start_move(target, t, min_dur=self.cfg.motion.release_wait_s)

    def _plan_retreat(self, t: float) -> None:
        assert self._current_obj is not None
        obj = self._current_obj
        table_z = float(self.state.body_pose("base")[0][2])
        grip_pos, _ = self.state.gripper_pose()
        keep_g = self._release_open_cmd
        res = self._solve_with_carry_fallback(
            (float(grip_pos[0]), float(grip_pos[1])),
            self._place_yaw,
            table_z,
            height=self.cfg.motion.retreat_height_m,
            allow_flip=False,
            allow_lower_fallback=True,
        )
        self._phase = "retreat"
        self._emit_phase(t, obj, "retreat")
        if res.ok and self.ik.last_self_collision_m <= self.cfg.ik.max_self_collision_m:
            self._start_move(self._pose_from_arm_q(res.q, keep_g), t)
        else:
            hp = dict(self.scene_cfg.home_pose)
            hp["gripper.pos"] = keep_g
            self._start_move(hp, t)

    def _finish_or_retry_object(self, t: float) -> None:
        assert self._current_obj is not None and self._current_container is not None
        obj = self._current_obj
        cont = self._current_container
        if in_container(self.state, obj, cont, self.catalog):
            self._remaining.pop(obj, None)
            # Placing can knock an earlier item out of the box. If so, queue it again.
            for other, other_cont in self._all_targets.items():
                if other == obj or other in self._remaining or other in self.skipped:
                    continue
                if not in_container(self.state, other, other_cont, self.catalog):
                    count = self._requeues.get(other, 0) + 1
                    self._requeues[other] = count
                    if count > self.cfg.retries.max_retries_per_object:
                        self.skipped[other] = "left the box too often"
                        continue
                    self._remaining[other] = other_cont
                    self._emit_phase(t, other, "re-queued (left the box)")
            self._current_obj = None
            self._current_container = None
            self._plan_next_or_home(t)
        else:
            # Do not reuse a slot this object just missed; the retry picks another one.
            if self._slot_choice is not None and self._slot_choice[0] == obj:
                self._failed_slots.setdefault(obj, set()).add(self._slot_choice[1])
            self._retry_or_skip(t, "object missed container after release")

    def _advance_phase(self, t: float) -> None:
        if self._phase == "idle":
            self._plan_next_or_home(t)
        elif self._phase == "approach_via":
            assert self._current_obj is not None and self._waypoint_next is not None
            nxt = self._waypoint_next
            self._waypoint_next = None
            self._phase = "approach"
            self._emit_phase(t, self._current_obj, "approach")
            self._start_move(nxt, t)
        elif self._phase == "approach":
            self._plan_descend(t)
        elif self._phase == "descend":
            self._plan_close(t)
        elif self._phase == "close":
            self._plan_lift(t)
        elif self._phase == "lift":
            self._plan_transfer(t)
        elif self._phase == "transfer_via":
            assert self._current_obj is not None and self._waypoint_next is not None
            nxt = self._waypoint_next
            self._waypoint_next = None
            self._phase = "transfer"
            self._emit_phase(t, self._current_obj, "transfer")
            self._start_move(nxt, t)
        elif self._phase == "transfer":
            self._plan_lower(t)
        elif self._phase == "lower":
            self._plan_release(t)
        elif self._phase == "release":
            self._plan_retreat(t)
        elif self._phase == "retreat":
            self._finish_or_retry_object(t)
        elif self._phase == "back_off":
            self._plan_approach(t)
        elif self._phase == "home":
            self._phase = "done"
            self._move = None

    def get_action(self, t: float) -> dict[str, float]:
        """Return the smooth LeRobot joint-target action at simulated time ``t``."""
        if self._phase == "idle":
            self._advance_phase(t)

        # Advance through any completed moves (guarding against infinite loops).
        for _ in range(10):
            if self._move is None:
                break
            local_t = t - self._move_start_t
            if self._move.done(local_t):
                self._current_cmd = self._move.sample(self._move.duration_s)
                self._advance_phase(t)
            else:
                self._current_cmd = self._move.sample(local_t)
                break

        return dict(self._current_cmd)
