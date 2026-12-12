"""OpenRAL-Lite VLM-supervised dual-system runtime.

Architecture:
- **SmolVLA (System 1)** controls all 6 DOF (5 arm joints + gripper) directly.
- **Molmo2-ER (System 2)** acts as the on-board visual supervisor: observes both
  live cameras (scene + wrist) and hardware servo feedback to dynamically choose
  SmolVLA's next step instruction, target item, assist strength, target height,
  execution window, and 2D spatial target points (zero hardcoded phase script).
- **DA3METRIC-LARGE** grounds Molmo2-ER's 2D points to metric 3D world geometry
  (tabletop-anchored on scene, object-height ray-plane anchored on wrist) and
  measures real obstacle clearance heights along carry corridors.
- **Harness (SafetyKernel + ServoGraspGate)** verifies hardware grasp state and
  assists via gentle VLM-weighted residual IK steering + physical safety limits.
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
from robot_agent.ral.reasoner import (
    Molmo2ERReasoner,
    parse_instruction_items,
    step_instruction_for,
)
from robot_agent.ral.safety import (
    ExecutionBudget,
    SafetyConfig,
    SafetyKernel,
    ServoGraspGate,
    SteerConfig,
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
    """Reactive VLM-supervised runtime: SmolVLA controls, Molmo2-ER + DA3 + SafetyKernel verify & assist."""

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

    def _execute_window(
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
    ) -> tuple[str, GraspState, dict[str, Any], float]:
        """Run SmolVLA directly (arm + gripper) for one VLM-chosen window with verification & assist."""
        self.vla.set_instruction(goal.instruction)
        budget = ExecutionBudget(max(1, int(goal.max_steps)))
        cached_ik: dict[str, float] | None = None
        state_start = self.servo.state
        state = state_start
        lock_yaw = goal.yaw_rad is not None
        stop_reason = "window_end"

        for step_i in range(budget.max_steps):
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
                alpha_ceiling=goal.assist_alpha,
                cached_ik_lr=cached_ik,
                steer_cfg=self.steer_cfg,
                safety_cfg=self.safety_cfg,
            )
            # SmolVLA drives the gripper directly (grip_cmd=None); SafetyKernel enforces hardware safety only.
            verdict = self.kernel.filter(
                proposed,
                cur_lr,
                alpha=alpha,
                smooth_carry=(state == GraspState.HOLDING) or goal.smooth_carry,
                grip_cmd=None,
                model=self.hal.model,
                data_scratch=self._data_scratch,
                site_id=self.hal.site_id,
                gripper_range=self.hal.gripper_range,
                table_z=self.hal.table_z,
                min_z_floor=goal.min_z_floor,
            )
            alpha_samples.append(verdict.alpha)

            self.hal.send_action(verdict.action)
            self.hal.step()
            obs = self.hal.get_observation()
            t += self.dt
            sig = self.hal.gripper_signals()
            prev_state = state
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
                    f"OPENRAL-LITE VLM-SUP | t={t:.1f}s | {extra}",
                    f"{hud_prefix} | alpha={verdict.alpha:.2f} | servo={state.value} (g={sig['actual']:.0f})",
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

            # Hardware verification wakeup: interrupt immediately on grasp/drop/release transitions
            if prev_state != GraspState.HOLDING and state == GraspState.HOLDING:
                stop_reason = "grasp_verified"
                break
            if prev_state == GraspState.HOLDING and state == GraspState.EMPTY:
                stop_reason = "dropped_item"
                break
            if state_start == GraspState.HOLDING and state == GraspState.OPEN:
                stop_reason = "released_item"
                break

            arrive_tol = 0.025 if goal.kind in (SkillKind.APPROACH, SkillKind.TRANSFER) else None
            miss = budget.tick(
                self.hal.ee_xyz(),
                target_xyz=goal.target_xyz if (goal.stop_on_settle or arrive_tol is not None) else None,
                arrive_3d_tol_m=arrive_tol,
            )
            if miss is not None:
                if miss.kind == "arrived":
                    stop_reason = "arrived"
                    break
                if miss.kind == "settled" and goal.stop_on_settle:
                    stop_reason = "settled"
                    break
                if miss.kind == "deadline_exceeded":
                    stop_reason = "window_end"
                    break

        return stop_reason, state, obs, t

    def run_episode(
        self,
        instruction: str,
        *,
        max_turns: int = 45,
        max_sim_time_s: float = 95.0,
        on_step: Any = None,
        status_fn: Any = None,
    ) -> EpisodeResult:
        """Execute a complete multi-object episode supervised dynamically by Molmo2-ER."""
        world = WorldState(table_z=self.hal.table_z)
        items = parse_instruction_items(instruction)
        obs = self.hal.get_observation()
        self._sync_obs_cache(obs)
        t = 0.0
        alpha_samples: list[float] = []
        trace: list[dict[str, Any]] = []
        frames: list[np.ndarray] = []
        history: list[str] = []
        grasp_attempts = grasp_passes = transit_aborts = 0

        self.servo.reset()
        self.vla.reset()

        active_item: str | None = items[0] if items else None
        cached_item_name: str | None = None
        cached_item_pt: Point3D | None = None
        cached_yaw: float | None = None
        cached_width_m: float = 0.040
        scene_pt: Point2D | None = None
        wrist_pt: Point2D | None = None
        z_clear: float | None = None
        last_phase: SkillKind | None = None

        for turn in range(1, max(1, int(max_turns)) + 1):
            if t >= float(max_sim_time_s):
                break

            sig = self.hal.gripper_signals()
            ee = self.hal.ee_xyz()
            state = self.servo.state
            ee_h_cm = max(0.0, (float(ee[2]) - world.table_z) * 100.0)

            decision = self.reasoner.supervise(
                instruction,
                obs["scene"],
                obs["wrist"],
                items=items,
                servo_state=state,
                gripper_actual=sig["actual"],
                gripper_force=sig["force"],
                ee_height_cm=ee_h_cm,
                history=history,
                default_item=active_item,
            )
            trace.append(
                {
                    "t": round(t, 1),
                    "turn": turn,
                    "event": "supervise",
                    "phase": None if decision.phase is None else decision.phase.value,
                    "item": decision.item,
                    "assist_alpha": decision.assist_alpha,
                    "height_cm": decision.height_cm,
                    "duration_s": decision.duration_s,
                    "servo": state.value,
                    "raw": decision.raw,
                }
            )
            if decision.phase is None:
                break

            phase = decision.phase
            if decision.item:
                active_item = decision.item

            # Reset VLA chunk queue when VLM changes phase so SmolVLA reacts immediately
            if phase != last_phase:
                self.vla.reset()
                last_phase = phase

            target_xyz: np.ndarray | None = None
            yaw_rad: float | None = None
            min_z_floor: float | None = None
            wrist_pt = None

            # Ground Molmo2-ER's spatial target via DA3METRIC-LARGE when VLM requests assistance
            if decision.assist_alpha > 0.0:
                if phase in (SkillKind.APPROACH, SkillKind.LOWER, SkillKind.CLOSE) and active_item:
                    need_scene = (
                        phase == SkillKind.APPROACH
                        or cached_item_pt is None
                        or cached_item_name != active_item
                    )
                    if need_scene:
                        world.update_scene(
                            self.depth.predict_world_xyz(
                                obs["scene"], self.hal.camera_model("scene"), table_z=world.table_z
                            )
                        )
                        sp, raw_s = self.reasoner.point_grasp(active_item, obs["scene"], camera="scene")
                        lifted = (
                            lift_point_to_3d(world.xyz_scene, sp, table_z=world.table_z)
                            if sp is not None and world.xyz_scene is not None
                            else None
                        )
                        if (
                            lifted is not None
                            and float(lifted.xyz[0]) >= 0.03
                            and float(np.linalg.norm(lifted.xyz[:2])) <= 0.45
                        ):
                            scene_pt = sp
                            cached_item_pt = lifted
                            cached_item_name = active_item
                            world.active_target = lifted
                            base_yaw = math.atan2(float(lifted.grasp_xyz[1]), float(lifted.grasp_xyz[0]))
                            cached_yaw, cached_width_m = estimate_local_grasp_pose(
                                world.xyz_scene,
                                sp,
                                table_z=world.table_z,
                                fallback_yaw=base_yaw,
                                radius_px=45,
                            )
                            trace.append(
                                {
                                    "t": round(t, 1),
                                    "event": "point_scene",
                                    "item": active_item,
                                    "uv": [round(sp.u, 1), round(sp.v, 1)],
                                    "xyz": [round(float(v), 4) for v in lifted.grasp_xyz],
                                    "yaw_deg": round(math.degrees(cached_yaw), 1),
                                    "width_cm": round(cached_width_m * 100.0, 2),
                                    "raw": raw_s,
                                }
                            )

                    # Close-up wrist ray-plane refinement when lowering near the target
                    if (
                        phase == SkillKind.LOWER
                        and cached_item_pt is not None
                        and float(np.linalg.norm(ee[:2] - cached_item_pt.xyz[:2])) <= 0.08
                    ):
                        cam_w = self.hal.camera_model("wrist")
                        wp, raw_w = self.reasoner.point_grasp(active_item, obs["wrist"], camera="wrist")
                        if wp is not None:
                            hit = ray_plane_intersect_z(wp.u, wp.v, cam_w, float(cached_item_pt.xyz[2]))
                            if hit is not None:
                                w_surf, _ = hit
                                if float(np.linalg.norm(w_surf[:2] - cached_item_pt.xyz[:2])) <= 0.06:
                                    wrist_pt = wp
                                    surf_z = float(cached_item_pt.xyz[2])
                                    g_z = world.table_z + 0.5 * max(0.0, surf_z - world.table_z)
                                    cached_item_pt = Point3D(
                                        xyz=np.array([w_surf[0], w_surf[1], surf_z], dtype=np.float64),
                                        grasp_xyz=np.array([w_surf[0], w_surf[1], g_z], dtype=np.float64),
                                        table_z=world.table_z,
                                        camera="wrist",
                                        label=active_item,
                                    )
                                    dm_w_raw = self.depth.predict_metric(obs["wrist"], cam_w)
                                    dm_w_cal, _ = anchor_depth_at_point(dm_w_raw, cam_w, wp.u, wp.v, surf_z)
                                    world.update_wrist(depth_to_world_xyz(dm_w_cal, cam_w))
                                    fb_yaw = (
                                        cached_yaw
                                        if cached_yaw is not None
                                        else math.atan2(float(w_surf[1]), float(w_surf[0]))
                                    )
                                    cached_yaw, cached_width_m = estimate_local_grasp_pose(
                                        world.xyz_wrist,
                                        wp,
                                        table_z=world.table_z,
                                        fallback_yaw=fb_yaw,
                                        radius_px=120,
                                        default_width_m=cached_width_m,
                                    )
                                    trace.append(
                                        {
                                            "t": round(t, 1),
                                            "event": "point_wrist",
                                            "item": active_item,
                                            "uv": [round(wp.u, 1), round(wp.v, 1)],
                                            "xyz": [round(float(v), 4) for v in cached_item_pt.grasp_xyz],
                                            "yaw_deg": round(math.degrees(cached_yaw), 1),
                                            "width_cm": round(cached_width_m * 100.0, 2),
                                            "raw": raw_w,
                                        }
                                    )

                    if cached_item_pt is not None:
                        yaw_rad = cached_yaw
                        base_xy = cached_item_pt.grasp_xyz[:2]
                        if decision.height_cm <= 3.0 and yaw_rad is not None:
                            base_xy = apply_asymmetric_jaw_offset(base_xy, yaw_rad, cached_width_m)
                        tgt_z = float(cached_item_pt.grasp_xyz[2]) + (decision.height_cm / 100.0)
                        target_xyz = np.array([base_xy[0], base_xy[1], tgt_z], dtype=np.float64)

                elif phase in (SkillKind.TRANSFER, SkillKind.LOWER_PLACE):
                    if phase == SkillKind.TRANSFER or world.last_drop_target is None:
                        world.update_scene(
                            self.depth.predict_world_xyz(
                                obs["scene"], self.hal.camera_model("scene"), table_z=world.table_z
                            )
                        )
                        pp, raw_p = self.reasoner.point_place(active_item or "object", obs["scene"])
                        drop_pt = (
                            lift_point_to_3d(world.xyz_scene, pp, table_z=world.table_z)
                            if pp is not None and world.xyz_scene is not None
                            else world.last_drop_target
                        )
                        if drop_pt is not None:
                            scene_pt = pp or scene_pt
                            world.last_drop_target = drop_pt
                            z_clear = path_clearance_z(
                                world.xyz_scene, ee[:2], drop_pt.xyz[:2], table_z=world.table_z
                            )
                            trace.append(
                                {
                                    "t": round(t, 1),
                                    "event": "point_place",
                                    "item": active_item,
                                    "uv": None if pp is None else [round(pp.u, 1), round(pp.v, 1)],
                                    "xyz": [round(float(v), 4) for v in drop_pt.xyz],
                                    "z_clear_cm": round((z_clear - world.table_z) * 100.0, 1),
                                    "raw": raw_p,
                                }
                            )
                    if world.last_drop_target is not None:
                        dp = world.last_drop_target
                        tgt_z = float(dp.xyz[2]) + (decision.height_cm / 100.0)
                        if phase == SkillKind.TRANSFER and z_clear is not None:
                            tgt_z = max(tgt_z, z_clear)
                            min_z_floor = z_clear
                        target_xyz = np.array([dp.xyz[0], dp.xyz[1], tgt_z], dtype=np.float64)

                elif phase in (SkillKind.LIFT, SkillKind.RELEASE, SkillKind.RETREAT):
                    xy = (
                        world.last_drop_target.xyz[:2]
                        if phase == SkillKind.RELEASE and world.last_drop_target is not None
                        else ee[:2]
                    )
                    tgt_z = world.table_z + (decision.height_cm / 100.0)
                    if phase in (SkillKind.LIFT, SkillKind.RETREAT):
                        tgt_z = max(float(ee[2]), tgt_z)
                    target_xyz = np.array([xy[0], xy[1], tgt_z], dtype=np.float64)

            step_prompt = step_instruction_for(instruction, phase, active_item)
            n_steps = max(12, round(decision.duration_s / self.dt))
            stop_reason, state_after, obs, t = self._execute_window(
                SkillGoal(
                    kind=phase,
                    instruction=step_prompt,
                    target_xyz=target_xyz,
                    yaw_rad=yaw_rad,
                    min_z_floor=min_z_floor,
                    assist_alpha=decision.assist_alpha,
                    max_steps=n_steps,
                    smooth_carry=(state == GraspState.HOLDING or phase in (SkillKind.CLOSE, SkillKind.LIFT, SkillKind.TRANSFER)),
                    stop_on_settle=(phase == SkillKind.LOWER),
                ),
                obs=obs,
                t=t,
                alpha_samples=alpha_samples,
                frames=frames,
                scene_pt=scene_pt,
                wrist_pt=wrist_pt,
                hud_prefix=f"T{turn} {phase.value.upper()} {active_item or ''} h={decision.height_cm:.0f}cm",
                on_step=on_step,
                status_fn=status_fn,
            )

            # Hardware telemetry accounting from verified servo transitions
            if phase == SkillKind.CLOSE:
                grasp_attempts += 1
                if state_after == GraspState.HOLDING:
                    grasp_passes += 1
            elif stop_reason == "grasp_verified":
                grasp_attempts += 1
                grasp_passes += 1
            if stop_reason == "dropped_item":
                transit_aborts += 1
                cached_item_pt = None
            if stop_reason == "released_item" and active_item:
                world.mark_packed(active_item)
                cached_item_pt = None
                cached_item_name = None

            history.append(
                f"t={t:.1f}s {phase.value} {active_item or ''} "
                f"(h={decision.height_cm:.0f}cm, assist={decision.assist_alpha:.2f}) "
                f"-> {stop_reason}, servo={state_after.value}"
            )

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
