"""OpenRAL-Lite dual-system runtime: Molmo2-ER + DA3METRIC-LARGE + SmolVLA + SafetyKernel.

Includes live debug trajectory rendering via ``ActionChunkProjector`` so every frame
shows SmolVLA's predicted future trajectory alongside Molmo2-ER's pointed target.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import cv2
import mujoco
import numpy as np

from robot_agent.kinematics.ik import ToolIK
from robot_agent.ral.contracts import (
    CameraModel,
    GraspState,
    Point2D,
    Point3D,
    SkillGoal,
    SkillKind,
)
from robot_agent.ral.depth import (
    DA3MetricDepth,
    anchor_depth_at_point,
    depth_to_world_xyz,
    ray_plane_intersect_z,
)
from robot_agent.ral.reasoner import Molmo2ERReasoner, parse_instruction_items
from robot_agent.ral.safety import (
    ExecutionBudget,
    SafetyConfig,
    SafetyKernel,
    ServoGraspGate,
    SteerConfig,
    close_ramp_schedule,
    residual_steer,
)
from robot_agent.ral.world_state import (
    WorldState,
    apply_asymmetric_jaw_offset,
    estimate_local_grasp_pose,
    lift_point_to_3d,
    path_clearance_z,
)
from robot_agent.viz.projection import ActionChunkProjector


class SimHAL:
    """Thin RobotHAL adapter over MuJoCo ``SimFollower`` (zero simulator privilege)."""

    def __init__(self, follower: Any, *, scene_cam: str = "scene", wrist_cam: str = "wrist_cam") -> None:
        self.follower = follower
        self.scene_cam = scene_cam
        self.wrist_cam = wrist_cam
        self._site_id = int(follower.model.site("gripperframe").id)
        self._table_z = float(follower.cfg.table.height)

    @property
    def model(self) -> mujoco.MjModel:
        return self.follower.model

    @property
    def data(self) -> mujoco.MjData:
        return self.follower.data

    @property
    def site_id(self) -> int:
        return self._site_id

    @property
    def gripper_range(self) -> tuple[float, float]:
        return self.follower.gripper_range

    @property
    def table_z(self) -> float:
        return self._table_z

    def get_observation(self) -> dict[str, Any]:
        return self.follower.get_observation()

    def joint_observation(self) -> dict[str, float]:
        return self.follower.joint_observation()

    def send_action(self, action: dict[str, float]) -> dict[str, float]:
        return self.follower.send_action(action)

    def step(self) -> None:
        self.follower.step()
        # Keep site_xpos and body-mounted cam_xpos/cam_xmat fresh for the post-step qpos
        mujoco.mj_kinematics(self.follower.model, self.follower.data)
        mujoco.mj_camlight(self.follower.model, self.follower.data)

    def gripper_signals(self) -> dict[str, float]:
        return self.follower.gripper_signals()

    def camera_model(self, name: str) -> CameraModel:
        cam_cfg = self.follower.cfg.cameras[name]
        cam_name = cam_cfg.name_in_model or (self.scene_cam if name == "scene" else self.wrist_cam)
        w, h = cam_cfg.size
        return CameraModel.from_mujoco(self.follower.model, self.follower.data, cam_name, w, h)

    def ee_xyz(self) -> np.ndarray:
        return np.array(self.follower.data.site_xpos[self._site_id], dtype=np.float64)


def draw_debug_frame(
    scene_rgb: np.ndarray,
    wrist_rgb: np.ndarray,
    *,
    traj_pixels: np.ndarray | None = None,
    current_ee_px: tuple[float, float] | None = None,
    scene_point: Point2D | None = None,
    wrist_point: Point2D | None = None,
    hud_lines: list[str] | None = None,
) -> np.ndarray:
    """Render side-by-side scene + wrist debug frame with projected VLA trajectory and VLM points."""
    s = cv2.cvtColor(scene_rgb, cv2.COLOR_RGB2BGR)
    w = cv2.cvtColor(wrist_rgb, cv2.COLOR_RGB2BGR)

    # Draw SmolVLA's predicted future action-chunk trajectory on overhead scene view
    if traj_pixels is not None and len(traj_pixels) >= 2:
        pts = np.round(traj_pixels).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(s, [pts], isClosed=False, color=(255, 220, 0), thickness=2, lineType=cv2.LINE_AA)
        for idx, (px, py) in enumerate(traj_pixels):
            rad = 4 if idx == len(traj_pixels) - 1 else 2
            col = (0, 255, 255) if idx == len(traj_pixels) - 1 else (255, 190, 0)
            cv2.circle(s, (round(float(px)), round(float(py))), rad, col, -1)

    if current_ee_px is not None:
        cv2.circle(s, (round(current_ee_px[0]), round(current_ee_px[1])), 5, (255, 0, 255), -1)

    if scene_point is not None:
        u, v = round(scene_point.u), round(scene_point.v)
        cv2.drawMarker(s, (u, v), (0, 255, 100), cv2.MARKER_CROSS, 20, 2)
        cv2.circle(s, (u, v), 8, (0, 255, 100), 2)
        if scene_point.label:
            cv2.putText(s, scene_point.label, (u + 10, max(18, v - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 100), 2)

    if wrist_point is not None:
        u, v = round(wrist_point.u), round(wrist_point.v)
        cv2.drawMarker(w, (u, v), (0, 220, 255), cv2.MARKER_CROSS, 20, 2)
        cv2.circle(w, (u, v), 8, (0, 220, 255), 2)
        if wrist_point.label:
            cv2.putText(w, wrist_point.label, (u + 10, max(18, v - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 255), 2)

    frame = np.concatenate([s, w], axis=1)
    if hud_lines:
        banner_h = 22 * len(hud_lines) + 10
        cv2.rectangle(frame, (0, 0), (frame.shape[1], banner_h), (18, 18, 18), -1)
        for i, line in enumerate(hud_lines):
            cv2.putText(frame, line, (10, 20 + i * 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 240, 240), 1, cv2.LINE_AA)
    return frame


@dataclass
class EpisodeResult:
    """Structured telemetry returned by OpenRALLiteRuntime for logging and paper tables."""

    instruction: str
    packed_items: list[str] = field(default_factory=list)
    grasp_attempts: int = 0
    grasp_passes: int = 0
    transit_aborts: int = 0
    mean_alpha: float = 0.0
    sim_time_s: float = 0.0
    trace: list[dict[str, Any]] = field(default_factory=list)
    frames: list[np.ndarray] = field(default_factory=list)


class OpenRALLiteRuntime:
    """Clean dual-system runtime uniting Molmo2-ER, DA3METRIC-LARGE, SmolVLA, and SafetyKernel."""

    def __init__(
        self,
        hal: SimHAL,
        vla: Any,
        reasoner: Molmo2ERReasoner,
        depth: DA3MetricDepth,
        *,
        steer_cfg: SteerConfig | None = None,
        safety_cfg: SafetyConfig | None = None,
        dt: float = 1.0 / 30.0,
        record_frames: bool = True,
        obs_cache: dict[str, Any] | None = None,
    ) -> None:
        self.hal = hal
        self.vla = vla
        self.reasoner = reasoner
        self.depth = depth
        self.steer_cfg = SteerConfig() if steer_cfg is None else steer_cfg
        self.safety_cfg = SafetyConfig() if safety_cfg is None else safety_cfg
        self.kernel = SafetyKernel(self.safety_cfg)
        self.servo = ServoGraspGate()
        self.ik = ToolIK(hal.model, max_pos_err_m=0.025, max_tilt_deg=32.0, max_iters=35)
        self._data_scratch = mujoco.MjData(hal.model)
        scam = hal.camera_model("scene")
        self._projector = ActionChunkProjector(
            hal.model, hal.gripper_range, camera=hal.scene_cam, image_size=(scam.width, scam.height)
        )
        self.dt = float(dt)
        self.record_frames = bool(record_frames)
        self._obs_cache = obs_cache

    def _sync_obs_cache(self, obs: dict[str, Any]) -> None:
        if self._obs_cache is not None:
            self._obs_cache.clear()
            self._obs_cache.update(obs)

    def _execute_skill(
        self,
        goal: SkillGoal,
        *,
        obs: dict[str, Any],
        t: float,
        alpha_samples: list[float],
        frames: list[np.ndarray],
        scene_pt: Point2D | None,
        wrist_pt: Point2D | None,
        hud_prefix: str,
        on_step: Any = None,
        status_fn: Any = None,
    ) -> tuple[bool, GraspState, dict[str, Any], float]:
        """Run one bounded System 1 skill phase through residual IK and SafetyKernel."""
        self.vla.set_instruction(goal.instruction)
        self.vla.reset()
        total_steps = len(goal.grip_schedule) if goal.grip_schedule is not None else goal.max_steps
        budget = ExecutionBudget(total_steps)
        cached_ik: dict[str, float] | None = None
        state = self.servo.state
        lock_yaw = goal.yaw_rad is not None

        for step_i in range(total_steps):
            self._sync_obs_cache(obs)
            vla_act = self.vla.get_action(t)
            cur_lr = self.hal.joint_observation()
            if step_i % 4 == 0:
                cached_ik = None

            proposed, alpha, cached_ik = residual_steer(
                vla_act,
                cur_lr,
                ee_xyz=self.hal.ee_xyz(),
                model=self.hal.model,
                data_scratch=self._data_scratch,
                site_id=self.hal.site_id,
                ik=self.ik,
                gripper_range=self.hal.gripper_range,
                table_z=self.hal.table_z,
                target_xyz=goal.target_xyz,
                yaw_rad=goal.yaw_rad,
                allow_flip=not lock_yaw,
                min_z_floor=goal.min_z_floor,
                max_residual_deg_override=(min(9.0, self.steer_cfg.max_residual_deg) if goal.smooth_carry else None),
                cached_ik_lr=cached_ik,
                steer_cfg=self.steer_cfg,
                safety_cfg=self.safety_cfg,
            )
            verdict = self.kernel.filter(
                proposed,
                cur_lr,
                alpha=alpha,
                smooth_carry=goal.smooth_carry,
                grip_cmd=None,  # Pure SmolVLA 6-DOF: policy drives gripper directly
                model=self.hal.model,
                data_scratch=self._data_scratch,
                site_id=self.hal.site_id,
                gripper_range=self.hal.gripper_range,
                table_z=self.hal.table_z,
                min_z_floor=goal.min_z_floor,
            )
            if verdict.alpha > 0.0:
                alpha_samples.append(verdict.alpha)

            self.hal.send_action(verdict.action)
            self.hal.step()
            obs = self.hal.get_observation()
            t += self.dt
            sig = self.hal.gripper_signals()
            state = self.servo.update(sig["cmd"], sig["actual"], sig["force"])

            if on_step is not None:
                on_step(t)

            if self.record_frames:
                chunk = getattr(self.vla, "pending_chunk", None)
                if chunk is None or len(chunk) == 0:
                    chunk = getattr(self.vla, "last_chunk", None)
                pc = (
                    self._projector.project_chunk(chunk, current_obs=obs)
                    if chunk is not None and len(chunk) > 0
                    else None
                )
                traj_px = pc.pixels[pc.in_bounds] if pc is not None else None
                cur_px = pc.current_pixel if pc is not None else None
                extra = status_fn(t) if status_fn is not None else ""
                hud = [
                    f"OPENRAL-LITE | t={t:.1f}s | {extra}",
                    f"{hud_prefix} | skill={goal.kind.value} | alpha={verdict.alpha:.2f} | servo={state.value}",
                ]
                frames.append(
                    draw_debug_frame(
                        obs["scene"],
                        obs["wrist"],
                        traj_pixels=traj_px,
                        current_ee_px=cur_px,
                        scene_point=scene_pt,
                        wrist_point=wrist_pt,
                        hud_lines=hud,
                    )
                )

            if goal.check_transit and state == GraspState.EMPTY:
                return False, state, obs, t

            miss = budget.tick(
                self.hal.ee_xyz(),
                target_xyz=goal.target_xyz if (goal.stop_on_settle or goal.kind in (SkillKind.APPROACH, SkillKind.TRANSFER)) else None,
                arrive_3d_tol_m=0.025 if goal.kind in (SkillKind.APPROACH, SkillKind.TRANSFER) else None,
            )
            if miss is not None:
                if miss.kind == "arrived":
                    break
                if miss.kind == "settled" and goal.stop_on_settle:
                    break
                if miss.kind == "deadline_exceeded":
                    break

        return True, state, obs, t

    def run_episode(
        self,
        instruction: str,
        *,
        max_attempts_per_item: int = 3,
        on_step: Any = None,
        status_fn: Any = None,
    ) -> EpisodeResult:
        """Execute a complete multi-object episode with zero privileged state."""
        world = WorldState(table_z=self.hal.table_z)
        remaining = parse_instruction_items(instruction)
        obs = self.hal.get_observation()
        self._sync_obs_cache(obs)
        t = 0.0
        alpha_samples: list[float] = []
        trace: list[dict[str, Any]] = []
        frames: list[np.ndarray] = []
        grasp_attempts = grasp_passes = transit_aborts = 0

        self.servo.reset()
        max_turns = max(1, len(remaining) + 2)
        for _ in range(max_turns):
            if not remaining:
                break
            item, plan_raw = self.reasoner.plan_next(instruction, obs["scene"], remaining, world.packed_items)
            trace.append({"t": round(t, 1), "event": "plan", "item": item, "raw": plan_raw})
            if item is None:
                break
            remaining.remove(item)

            picked = False
            scene_pt: Point2D | None = None
            wrist_pt: Point2D | None = None
            for attempt in range(1, max_attempts_per_item + 1):
                if not self.steer_cfg.enabled:
                    # Pure SmolVLA baseline (--no-steer): skip DA3 & pointing, run policy directly
                    for kind, step_txt, nsteps, carry in (
                        (SkillKind.APPROACH, f"Move above the {item}.", 70, False),
                        (SkillKind.LOWER, f"Lower to the {item}.", 55, False),
                        (SkillKind.CLOSE, "Close the gripper.", 30, True),
                        (SkillKind.LIFT, "Lift.", 45, True),
                    ):
                        _, st, obs, t = self._execute_skill(
                            SkillGoal(
                                kind=kind,
                                instruction=f"Task: {instruction} Step: {step_txt}",
                                max_steps=nsteps,
                                smooth_carry=carry,
                            ),
                            obs=obs,
                            t=t,
                            alpha_samples=alpha_samples,
                            frames=frames,
                            scene_pt=None,
                            wrist_pt=None,
                            hud_prefix=f"VLA_ONLY {kind.value.upper()} {item}",
                            on_step=on_step,
                            status_fn=status_fn,
                        )
                    grasp_attempts += 1
                    trace.append({"t": round(t, 1), "event": "grasp_check", "item": item, "attempt": attempt, "servo": st.value})
                    if st == GraspState.HOLDING:
                        grasp_passes += 1
                        picked = True
                        break
                    _, _, obs, t = self._execute_skill(
                        SkillGoal(
                            kind=SkillKind.RELEASE,
                            instruction=f"Task: {instruction} Step: Open the gripper.",
                            max_steps=20,
                        ),
                        obs=obs,
                        t=t,
                        alpha_samples=alpha_samples,
                        frames=frames,
                        scene_pt=None,
                        wrist_pt=None,
                        hud_prefix=f"VLA_ONLY RETRY {item}",
                        on_step=on_step,
                        status_fn=status_fn,
                    )
                    continue

                # 1. Coarse overhead pointing + tabletop-anchored DA3METRIC-LARGE 3D lift
                world.update_scene(
                    self.depth.predict_world_xyz(
                        obs["scene"], self.hal.camera_model("scene"), table_z=world.table_z
                    )
                )
                scene_pt, raw_s = self.reasoner.point_grasp(item, obs["scene"], camera="scene", attempt=attempt)
                pt3d = (
                    lift_point_to_3d(world.xyz_scene, scene_pt, table_z=world.table_z)
                    if scene_pt is not None and world.xyz_scene is not None
                    else None
                )
                world.active_target = pt3d
                trace.append(
                    {
                        "t": round(t, 1),
                        "event": "point_scene",
                        "item": item,
                        "attempt": attempt,
                        "uv": None if scene_pt is None else [round(scene_pt.u, 1), round(scene_pt.v, 1)],
                        "xyz": None if pt3d is None else [round(float(v), 4) for v in pt3d.grasp_xyz],
                        "raw": raw_s,
                    }
                )
                if pt3d is None or float(pt3d.xyz[0]) < 0.03 or float(np.linalg.norm(pt3d.xyz[:2])) > 0.45:
                    continue

                # Estimate narrow-axis orientation and width directly from tabletop-anchored scene 3D
                base_yaw = math.atan2(float(pt3d.grasp_xyz[1]), float(pt3d.grasp_xyz[0]))
                grasp_yaw, est_width_m = (
                    estimate_local_grasp_pose(
                        world.xyz_scene,
                        scene_pt,
                        table_z=world.table_z,
                        fallback_yaw=base_yaw,
                        radius_px=45,
                        min_elev_m=0.006,
                    )
                    if scene_pt is not None and world.xyz_scene is not None
                    else (base_yaw, 0.040)
                )

                # Keep yaw unlocked during high-altitude APPROACH so wrist-roll limits never block travel
                approach_z = max(world.table_z + 0.12, float(pt3d.xyz[2]) + 0.10)
                approach_xyz = np.array([pt3d.grasp_xyz[0], pt3d.grasp_xyz[1], approach_z], dtype=np.float64)
                _, _, obs, t = self._execute_skill(
                    SkillGoal(
                        kind=SkillKind.APPROACH,
                        instruction=f"Task: {instruction} Step: Move above the {item}.",
                        target_xyz=approach_xyz,
                        yaw_rad=None,
                        min_z_floor=world.table_z + 0.09,
                        grip_cmd=80.0,
                        max_steps=95,
                    ),
                    obs=obs,
                    t=t,
                    alpha_samples=alpha_samples,
                    frames=frames,
                    scene_pt=scene_pt,
                    wrist_pt=None,
                    hud_prefix=f"PICK {item} (try {attempt})",
                    on_step=on_step,
                    status_fn=status_fn,
                )

                # 2. Close-up wrist pointing + object-height ray-plane refinement & local 3D PCA
                grasp_pt = pt3d
                wrist_pt = None
                raw_w = "SKIPPED_NOT_OVER_TARGET"
                ee_xy_err = float(np.linalg.norm(self.hal.ee_xyz()[:2] - pt3d.xyz[:2]))
                if ee_xy_err <= 0.07:
                    cam_w = self.hal.camera_model("wrist")
                    wrist_pt, raw_w = self.reasoner.point_grasp(item, obs["wrist"], camera="wrist", attempt=attempt)
                    if wrist_pt is not None:
                        hit = ray_plane_intersect_z(wrist_pt.u, wrist_pt.v, cam_w, float(pt3d.xyz[2]))
                        if hit is not None:
                            w_surf, _ = hit
                            if float(np.linalg.norm(w_surf[:2] - pt3d.xyz[:2])) <= 0.06:
                                surf_z = float(pt3d.xyz[2])
                                g_z = float(world.table_z) + 0.5 * max(0.0, surf_z - float(world.table_z))
                                grasp_pt = Point3D(
                                    xyz=np.array([w_surf[0], w_surf[1], surf_z], dtype=np.float64),
                                    grasp_xyz=np.array([w_surf[0], w_surf[1], g_z], dtype=np.float64),
                                    table_z=world.table_z,
                                    camera="wrist",
                                    label=item,
                                )
                                dm_w_raw = self.depth.predict_metric(obs["wrist"], cam_w)
                                dm_w_cal, _ = anchor_depth_at_point(
                                    dm_w_raw, cam_w, wrist_pt.u, wrist_pt.v, surf_z
                                )
                                world.update_wrist(depth_to_world_xyz(dm_w_cal, cam_w))
                                grasp_yaw, est_width_m = estimate_local_grasp_pose(
                                    world.xyz_wrist,
                                    wrist_pt,
                                    table_z=world.table_z,
                                    fallback_yaw=grasp_yaw,
                                    radius_px=120,
                                    min_elev_m=0.006,
                                    default_width_m=est_width_m,
                                )

                # Account for SO-101 physical asymmetric fixed-jaw geometry on descent
                jaw_xy = apply_asymmetric_jaw_offset(grasp_pt.grasp_xyz[:2], grasp_yaw, est_width_m)
                lower_xyz = np.array([jaw_xy[0], jaw_xy[1], grasp_pt.grasp_xyz[2]], dtype=np.float64)
                trace.append(
                    {
                        "t": round(t, 1),
                        "event": "point_wrist",
                        "item": item,
                        "attempt": attempt,
                        "uv": None if wrist_pt is None else [round(wrist_pt.u, 1), round(wrist_pt.v, 1)],
                        "xyz": [round(float(v), 4) for v in lower_xyz],
                        "yaw_deg": round(math.degrees(grasp_yaw), 1),
                        "width_cm": round(est_width_m * 100.0, 2),
                        "raw": raw_w,
                    }
                )

                # 3. Lower -> Smooth Close (with closed dwell) -> Lift
                _, _, obs, t = self._execute_skill(
                    SkillGoal(
                        kind=SkillKind.LOWER,
                        instruction=f"Task: {instruction} Step: Lower to the {item}.",
                        target_xyz=lower_xyz,
                        yaw_rad=grasp_yaw,
                        grip_cmd=75.0,
                        max_steps=60,
                        stop_on_settle=True,
                    ),
                    obs=obs,
                    t=t,
                    alpha_samples=alpha_samples,
                    frames=frames,
                    scene_pt=scene_pt,
                    wrist_pt=wrist_pt,
                    hud_prefix=f"LOWER {item} (try {attempt})",
                    on_step=on_step,
                    status_fn=status_fn,
                )
                _, _, obs, t = self._execute_skill(
                    SkillGoal(
                        kind=SkillKind.CLOSE,
                        instruction=f"Task: {instruction} Step: Close the gripper.",
                        target_xyz=lower_xyz,
                        yaw_rad=grasp_yaw,
                        grip_schedule=close_ramp_schedule(75.0, ramp_steps=16, hold_steps=14),
                        smooth_carry=True,
                    ),
                    obs=obs,
                    t=t,
                    alpha_samples=alpha_samples,
                    frames=frames,
                    scene_pt=scene_pt,
                    wrist_pt=wrist_pt,
                    hud_prefix=f"CLOSE {item}",
                    on_step=on_step,
                    status_fn=status_fn,
                )
                lift_z = max(world.table_z + 0.09, float(grasp_pt.xyz[2]) + 0.09)
                lift_xyz = np.array([lower_xyz[0], lower_xyz[1], lift_z], dtype=np.float64)
                _, st, obs, t = self._execute_skill(
                    SkillGoal(
                        kind=SkillKind.LIFT,
                        instruction=f"Task: {instruction} Step: Lift.",
                        target_xyz=lift_xyz,
                        yaw_rad=grasp_yaw,
                        grip_cmd=0.0,
                        max_steps=45,
                        smooth_carry=True,
                    ),
                    obs=obs,
                    t=t,
                    alpha_samples=alpha_samples,
                    frames=frames,
                    scene_pt=scene_pt,
                    wrist_pt=wrist_pt,
                    hud_prefix=f"LIFT {item}",
                    on_step=on_step,
                    status_fn=status_fn,
                )
                grasp_attempts += 1
                trace.append({"t": round(t, 1), "event": "grasp_check", "item": item, "attempt": attempt, "servo": st.value})
                if st == GraspState.HOLDING:
                    grasp_passes += 1
                    picked = True
                    break

                # Lift and retract slightly while opening so the gripper clears the view before retry
                cur_ee = self.hal.ee_xyz()
                retract_xyz = np.array(
                    [max(0.10, float(cur_ee[0]) - 0.04), float(cur_ee[1]), max(world.table_z + 0.14, float(cur_ee[2]) + 0.05)],
                    dtype=np.float64,
                )
                _, _, obs, t = self._execute_skill(
                    SkillGoal(
                        kind=SkillKind.RELEASE,
                        instruction=f"Task: {instruction} Step: Open the gripper.",
                        target_xyz=retract_xyz,
                        min_z_floor=world.table_z + 0.09,
                        grip_cmd=80.0,
                        max_steps=24,
                    ),
                    obs=obs,
                    t=t,
                    alpha_samples=alpha_samples,
                    frames=frames,
                    scene_pt=scene_pt,
                    wrist_pt=wrist_pt,
                    hud_prefix=f"RETRY_OPEN {item}",
                    on_step=on_step,
                    status_fn=status_fn,
                )

            if not picked:
                continue

            if not self.steer_cfg.enabled:
                for kind, step_txt, nsteps, carry in (
                    (SkillKind.TRANSFER, "Move over the box.", 80, True),
                    (SkillKind.LOWER_PLACE, "Lower into the box.", 35, True),
                    (SkillKind.RELEASE, "Open the gripper.", 24, True),
                    (SkillKind.RETREAT, "Back off.", 32, False),
                ):
                    _, _, obs, t = self._execute_skill(
                        SkillGoal(
                            kind=kind,
                            instruction=f"Task: {instruction} Step: {step_txt}",
                            max_steps=nsteps,
                            smooth_carry=carry,
                        ),
                        obs=obs,
                        t=t,
                        alpha_samples=alpha_samples,
                        frames=frames,
                        scene_pt=None,
                        wrist_pt=None,
                        hud_prefix=f"VLA_ONLY {kind.value.upper()} {item}",
                        on_step=on_step,
                        status_fn=status_fn,
                    )
                world.mark_packed(item)
                continue

            # 4. Free-space box placement via Molmo2-ER + observed DA3 path clearance Z
            world.update_scene(
                self.depth.predict_world_xyz(
                    obs["scene"], self.hal.camera_model("scene"), table_z=world.table_z
                )
            )
            place_pt2d, raw_p = self.reasoner.point_place(item, obs["scene"])
            drop_pt = (
                lift_point_to_3d(world.xyz_scene, place_pt2d, table_z=world.table_z)
                if place_pt2d is not None and world.xyz_scene is not None
                else world.last_drop_target
            )
            if drop_pt is not None:
                world.last_drop_target = drop_pt
            trace.append(
                {
                    "t": round(t, 1),
                    "event": "point_place",
                    "item": item,
                    "uv": None if place_pt2d is None else [round(place_pt2d.u, 1), round(place_pt2d.v, 1)],
                    "xyz": None if drop_pt is None else [round(float(v), 4) for v in drop_pt.xyz],
                    "raw": raw_p,
                }
            )
            if drop_pt is None or world.xyz_scene is None:
                # Safely release above table instead of carrying held item into next APPROACH
                _, _, obs, t = self._execute_skill(
                    SkillGoal(
                        kind=SkillKind.RELEASE,
                        instruction=f"Task: {instruction} Step: Open the gripper.",
                        target_xyz=self.hal.ee_xyz(),
                        grip_cmd=80.0,
                        max_steps=18,
                    ),
                    obs=obs,
                    t=t,
                    alpha_samples=alpha_samples,
                    frames=frames,
                    scene_pt=None,
                    wrist_pt=None,
                    hud_prefix=f"NO_PLACE_DROP {item}",
                    on_step=on_step,
                    status_fn=status_fn,
                )
                remaining.append(item)
                continue

            z_clear = path_clearance_z(world.xyz_scene, self.hal.ee_xyz()[:2], drop_pt.xyz[:2], table_z=world.table_z)
            transit_xyz = np.array([drop_pt.xyz[0], drop_pt.xyz[1], z_clear], dtype=np.float64)
            # Decouple release height from corridor z_clear so items drop close to the interior floor
            release_z = float(np.clip(drop_pt.xyz[2] + 0.03, world.table_z + 0.025, z_clear))
            release_floor = max(world.table_z + 0.015, float(drop_pt.xyz[2]) + 0.015)
            release_xyz = np.array([drop_pt.xyz[0], drop_pt.xyz[1], release_z], dtype=np.float64)

            ok, _, obs, t = self._execute_skill(
                SkillGoal(
                    kind=SkillKind.TRANSFER,
                    instruction=f"Task: {instruction} Step: Move over the box.",
                    target_xyz=transit_xyz,
                    min_z_floor=z_clear,
                    grip_cmd=0.0,
                    max_steps=85,
                    smooth_carry=True,
                    check_transit=True,
                ),
                obs=obs,
                t=t,
                alpha_samples=alpha_samples,
                frames=frames,
                scene_pt=place_pt2d,
                wrist_pt=None,
                hud_prefix=f"TRANSFER {item}",
                on_step=on_step,
                status_fn=status_fn,
            )
            if not ok:
                transit_aborts += 1
                trace.append({"t": round(t, 1), "event": "transit_abort", "item": item})
                _, _, obs, t = self._execute_skill(
                    SkillGoal(
                        kind=SkillKind.RELEASE,
                        instruction=f"Task: {instruction} Step: Open the gripper.",
                        target_xyz=self.hal.ee_xyz(),
                        grip_cmd=80.0,
                        max_steps=18,
                    ),
                    obs=obs,
                    t=t,
                    alpha_samples=alpha_samples,
                    frames=frames,
                    scene_pt=place_pt2d,
                    wrist_pt=None,
                    hud_prefix="TRANSIT_ABORT",
                    on_step=on_step,
                    status_fn=status_fn,
                )
                remaining.append(item)
                continue

            for kind, step_txt, tgt, z_fl, gcmd, nsteps in (
                (SkillKind.LOWER_PLACE, "Lower into the box.", release_xyz, release_floor, 0.0, 35),
                (SkillKind.RELEASE, "Open the gripper.", release_xyz, release_floor, 80.0, 22),
                (SkillKind.RETREAT, "Back off.", transit_xyz, z_clear, 80.0, 45),
            ):
                _, _, obs, t = self._execute_skill(
                    SkillGoal(
                        kind=kind,
                        instruction=f"Task: {instruction} Step: {step_txt}",
                        target_xyz=tgt,
                        min_z_floor=z_fl,
                        grip_cmd=gcmd,
                        max_steps=nsteps,
                        smooth_carry=(kind != SkillKind.RETREAT),
                    ),
                    obs=obs,
                    t=t,
                    alpha_samples=alpha_samples,
                    frames=frames,
                    scene_pt=place_pt2d,
                    wrist_pt=None,
                    hud_prefix=f"{kind.value.upper()} {item}",
                    on_step=on_step,
                    status_fn=status_fn,
                )
            world.mark_packed(item)

        return EpisodeResult(
            instruction=instruction,
            packed_items=list(world.packed_items),
            grasp_attempts=grasp_attempts,
            grasp_passes=grasp_passes,
            transit_aborts=transit_aborts,
            mean_alpha=round(float(np.mean(alpha_samples)), 3) if alpha_samples else 0.0,
            sim_time_s=round(t, 2),
            trace=trace,
            frames=frames,
        )
