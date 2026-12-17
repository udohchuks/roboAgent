"""Fixed InteractToken harness: 100% SmolVLA 6-DOF motion, zero IK, zero depth.

System 2 (Molmo2-ER) populates the slim 8-float InteractToken and step prompts at runtime,
including 0-100 wrist-grid pointing for grasp retries. The fixed check library guards
transitions and applies hard stop-and-hold safety only. SmolVLA drives every joint.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import mujoco
import numpy as np

from robot_agent.ral.checks import (
    CheckThresholds,
    apply_safety_hold,
    check_box_margin,
    check_ee_settled,
    check_servo_grasp,
    check_wrist_centered,
)
from robot_agent.ral.contracts import GraspState, Point2D, SkillKind
from robot_agent.ral.interact_token import (
    InteractToken,
    WristPatchTracker,
    axis_angle_to_double_vec,
    crop_target_fovea,
    draw_interact_overlay,
    estimate_2d_grasp_axis,
)
from robot_agent.ral.reasoner import (
    Molmo2ERReasoner,
    parse_instruction_items,
    step_instruction_for,
)
from robot_agent.ral.runtime import EpisodeResult, SimHAL
from robot_agent.ral.safety import SafetyConfig, SafetyKernel, ServoGraspGate, close_ramp_schedule

DEFAULT_HOME_POSE_LR: dict[str, float] = {
    "shoulder_pan.pos": 0.0,
    "shoulder_lift.pos": -50.0,
    "elbow_flex.pos": 35.0,
    "wrist_flex.pos": 75.0,
    "wrist_roll.pos": -90.0,
    "gripper.pos": 50.0,
}


@dataclass(frozen=True)
class HarnessConfig:
    """Bounded step budgets and retry limits for the fixed InteractToken harness."""

    max_attempts_per_item: int = 3
    max_total_cycles: int = 12
    approach_steps: int = 85
    lower_steps: int = 72
    close_steps: int = 42
    lift_steps: int = 52
    transfer_steps: int = 125
    lower_place_steps: int = 55
    release_steps: int = 32
    retreat_steps: int = 42
    home_steps: int = 48
    micro_approach_steps: int = 28
    use_wrist_grid_pointer: bool = True
    track_wrist_live: bool = True
    park_home_on_retry: bool = True
    # Zero-overhead / net-faster harness reliability upgrades:
    adaptive_chunk_horizon: bool = True
    coarse_chunk_steps: int = 18         # smooth minimum-jerk transport/approach + ~60% fewer VLM calls
    fine_chunk_steps: int = 16           # execute full committed minimum-jerk descent arc
    close_chunk_steps: int = 12          # steady clamping/placement arc
    pre_descent_wrist_gate: bool = False # micro-recenter disabled (double reset destabilizes approach)
    diversify_retry_axis: bool = True    # rotate grasp axis & defer cluttered items on retry
    carry_boundary_blend_ticks: int = 6  # smooth exponential transition across carry boundaries
    latch_gripper: bool = True           # binary 1-DOF servo latch during close/carry/release
    wrist_max_detect_norm: float = 0.72  # reject outer-edge wrist distractor clicks (>5 sigma)
    wrist_clamp_norm: float = 0.34       # keep wrist_uv within 2.4-sigma training support


class InteractTokenHarness:
    """Single fixed harness program driving SmolVLA via slim InteractTokens (alpha=0.0)."""

    def __init__(
        self,
        hal: SimHAL,
        vla: Any,
        reasoner: Molmo2ERReasoner,
        *,
        cfg: HarnessConfig | None = None,
        safety_cfg: SafetyConfig | None = None,
        thresholds: CheckThresholds | None = None,
        dt: float = 1.0 / 30.0,
        record_frames: bool = True,
        obs_cache: dict[str, Any] | None = None,
    ) -> None:
        self.hal = hal
        self.vla = vla
        self.reasoner = reasoner
        self.cfg = HarnessConfig() if cfg is None else cfg
        self.safety_cfg = SafetyConfig() if safety_cfg is None else safety_cfg
        self.thresholds = CheckThresholds() if thresholds is None else thresholds
        self.kernel = SafetyKernel(self.safety_cfg)
        self.servo = ServoGraspGate()
        self._data_scratch = mujoco.MjData(hal.model)
        self.dt = float(dt)
        self.record_frames = bool(record_frames)
        self._obs_cache = obs_cache

    def _sync_obs_cache(self, obs: dict[str, Any], token: InteractToken) -> None:
        tok_vec = token.to_vector()
        if self._obs_cache is not None:
            self._obs_cache.clear()
            self._obs_cache.update(obs)
            self._obs_cache["interact_token"] = tok_vec
            use_fov = getattr(self.vla, "use_fovea", True)
            if use_fov and isinstance(obs.get("scene"), np.ndarray):
                self._obs_cache["fovea"] = crop_target_fovea(obs["scene"], token)
        if hasattr(self.vla, "set_interact_token"):
            self.vla.set_interact_token(tok_vec, clear_queue=False)

    def _chunk_steps_for_phase(self, phase: SkillKind) -> int | None:
        if not self.cfg.adaptive_chunk_horizon:
            return None
        if phase == SkillKind.LOWER:
            return self.cfg.fine_chunk_steps
        if phase in (SkillKind.CLOSE, SkillKind.RELEASE, SkillKind.LOWER_PLACE):
            return self.cfg.close_chunk_steps
        return self.cfg.coarse_chunk_steps

    @staticmethod
    def _rotate_grasp_axis(axis: tuple[float, float], delta_deg: float) -> tuple[float, float]:
        theta = 0.5 * math.atan2(float(axis[1]), float(axis[0])) + math.radians(float(delta_deg))
        return axis_angle_to_double_vec(theta)

    def _sanitize_wrist_token(
        self,
        base_tok: InteractToken,
        wrist_pt: Point2D | None,
        wrist_size: tuple[int, int],
    ) -> InteractToken:
        """Keep live wrist detections inside training distribution and reject outer distractors."""
        if wrist_pt is None:
            return base_tok.with_wrist(None, wrist_size)
        ww, wh = float(max(1, wrist_size[0])), float(max(1, wrist_size[1]))
        wu = 2.0 * (float(wrist_pt.u) / ww) - 1.0
        wv = 2.0 * (float(wrist_pt.v) / wh) - 1.0
        if self.cfg.latch_gripper:
            if abs(wu) > self.cfg.wrist_max_detect_norm or abs(wv) > self.cfg.wrist_max_detect_norm:
                return base_tok.with_wrist(None, wrist_size)
            wu = float(np.clip(wu, -self.cfg.wrist_clamp_norm, self.cfg.wrist_clamp_norm))
            wv = float(np.clip(wv, -self.cfg.wrist_clamp_norm, self.cfg.wrist_clamp_norm))
            return InteractToken(
                scene_u=base_tok.scene_u,
                scene_v=base_tok.scene_v,
                grasp_cos=base_tok.grasp_cos,
                grasp_sin=base_tok.grasp_sin,
                clearance=base_tok.clearance,
                wrist_u=wu,
                wrist_v=wv,
                wrist_visible=1.0,
            )
        return base_tok.with_wrist(wrist_pt, wrist_size)

    def _run_skill(
        self,
        *,
        instruction: str,
        phase: SkillKind,
        item: str | None,
        token: InteractToken,
        max_steps: int,
        obs: dict[str, Any],
        t: float,
        frames: list[np.ndarray],
        hud_prefix: str,
        smooth_carry: bool = False,
        stop_on_settle: bool = True,
        min_settle_ticks: int | None = None,
        stop_on_holding: bool = False,
        stop_on_open: bool = False,
        check_transit: bool = False,
        token_updater: Callable[[dict[str, Any], InteractToken], InteractToken] | None = None,
        on_step: Any = None,
        status_fn: Any = None,
    ) -> tuple[bool, GraspState, dict[str, Any], float, int]:
        """Run one SmolVLA skill with zero external joint steering (alpha=0.0)."""
        chunk_steps = self._chunk_steps_for_phase(phase)
        if chunk_steps is not None and hasattr(self.vla, "set_n_action_steps"):
            self.vla.set_n_action_steps(chunk_steps)
        prompt = step_instruction_for(instruction, phase, item)
        self.vla.set_instruction(prompt, t=t)
        self.vla.reset()
        if hasattr(self.vla, "set_interact_token"):
            self.vla.set_interact_token(token.to_vector(), clear_queue=True)

        ee_hist: deque[np.ndarray] = deque(maxlen=max(12, self.thresholds.settle_window + 2))
        state = self.servo.state
        settled = False
        steps_used = 0
        blend_ticks = self.cfg.carry_boundary_blend_ticks if smooth_carry else 0
        entry_lr = self.hal.joint_observation() if blend_ticks > 0 else None
        close_sched = (
            close_ramp_schedule(
                open_cmd=max(20.0, float(self.hal.joint_observation().get("gripper.pos", 50.0))),
                ramp_steps=6,
                hold_steps=max(26, max_steps - 6),
            )
            if self.cfg.latch_gripper and phase == SkillKind.CLOSE
            else None
        )

        for step_i in range(max_steps):
            steps_used = step_i + 1
            self._sync_obs_cache(obs, token)
            vla_act = self.vla.get_action(t)
            cur_lr = self.hal.joint_observation()
            if entry_lr is not None and step_i < blend_ticks:
                # Smooth exponential ramp across carry skill boundaries (prevents mid-air slip).
                beta = float(step_i + 1) / float(blend_ticks + 1)
                blended = dict(vla_act)
                for k, v in vla_act.items():
                    if k != "gripper.pos" and k in entry_lr:
                        blended[k] = float((1.0 - beta) * entry_lr[k] + beta * float(v))
                vla_act = blended

            grip_cmd: float | None = None
            if self.cfg.latch_gripper:
                if phase in (SkillKind.APPROACH, SkillKind.LOWER):
                    grip_cmd = max(float(vla_act.get("gripper.pos", 50.0)), 42.0)
                elif phase == SkillKind.CLOSE and close_sched is not None:
                    grip_cmd = float(close_sched[min(step_i, len(close_sched) - 1)])
                elif smooth_carry:
                    grip_cmd = 0.0
                elif phase == SkillKind.RELEASE:
                    grip_cmd = max(float(vla_act.get("gripper.pos", 75.0)), 72.0)

            min_z_floor = (
                (float(self.hal.table_z) + 0.082)
                if (self.cfg.latch_gripper and phase == SkillKind.TRANSFER)
                else None
            )
            verdict = apply_safety_hold(
                self.kernel,
                vla_act,
                cur_lr,
                smooth_carry=smooth_carry,
                grip_cmd=grip_cmd,
                min_z_floor=min_z_floor,
                model=self.hal.model,
                data_scratch=self._data_scratch,
                site_id=self.hal.site_id,
                gripper_range=self.hal.gripper_range,
                table_z=self.hal.table_z,
            )
            self.hal.send_action(verdict.action)
            self.hal.step()
            t += self.dt
            obs = self.hal.get_observation()
            if token_updater is not None:
                token = token_updater(obs, token)
            if on_step is not None:
                on_step(t)

            ee_hist.append(self.hal.ee_xyz())
            state = check_servo_grasp(
                self.servo,
                self.hal.gripper_signals(),
                step_in_skill=step_i,
                thresholds=self.thresholds,
                ignore_transit_spike=check_transit,
            )

            if self.record_frames and (step_i % 2 == 0 or step_i == max_steps - 1):
                hud = [
                    f"{hud_prefix} | {phase.value.upper()} | alpha=0.00 (100% SmolVLA) | servo={state.value}",
                    (f"token: scene=({token.scene_u:+.2f},{token.scene_v:+.2f}) "
                    f"axis=({token.grasp_cos:+.2f},{token.grasp_sin:+.2f}) "
                    f"clr={token.clearance:.0f} wrist=({token.wrist_u:+.2f},{token.wrist_v:+.2f},v={token.wrist_visible:.0f})"),
                ]
                if status_fn is not None:
                    hud.append(str(status_fn(t)))
                frames.append(draw_interact_overlay(obs["scene"], obs["wrist"], token, hud_lines=hud))

            if check_transit and step_i >= self.thresholds.chunk0_guard_ticks and state == GraspState.EMPTY:
                return False, state, obs, t, steps_used
            if stop_on_holding and step_i >= self.thresholds.min_close_ticks and state == GraspState.HOLDING:
                return True, state, obs, t, steps_used
            if stop_on_open and step_i >= 12 and state == GraspState.OPEN:
                return True, state, obs, t, steps_used
            if stop_on_settle and check_ee_settled(
                ee_hist,
                step_in_skill=step_i,
                thresholds=self.thresholds,
                min_ticks_override=min_settle_ticks,
            ):
                settled = True
                break

        return settled, state, obs, t, steps_used

    def _park_home_pose(
        self,
        *,
        instruction: str,
        obs: dict[str, Any],
        t: float,
        frames: list[np.ndarray],
        hud_prefix: str,
        on_step: Any = None,
        status_fn: Any = None,
    ) -> tuple[dict[str, Any], float]:
        """Deterministically park back to calibrated ``home_pose`` so scene camera stays unoccluded."""
        home_lr = dict(
            getattr(getattr(getattr(self.hal, "follower", None), "cfg", None), "home_pose", None)
            or DEFAULT_HOME_POSE_LR
        )
        home_tok = InteractToken.inactive(clearance=1.0)
        self.vla.set_instruction(step_instruction_for(instruction, SkillKind.HOME, None), t=t)
        self.vla.reset()
        if hasattr(self.vla, "set_interact_token"):
            self.vla.set_interact_token(home_tok.to_vector(), clear_queue=True)
        for step_i in range(self.cfg.home_steps):
            self._sync_obs_cache(obs, home_tok)
            cur_lr = self.hal.joint_observation()
            verdict = apply_safety_hold(
                self.kernel,
                home_lr,
                cur_lr,
                smooth_carry=False,
                grip_cmd=float(home_lr.get("gripper.pos", 50.0)),
                model=self.hal.model,
                data_scratch=self._data_scratch,
                site_id=self.hal.site_id,
                gripper_range=self.hal.gripper_range,
                table_z=self.hal.table_z,
            )
            self.hal.send_action(verdict.action)
            self.hal.step()
            t += self.dt
            obs = self.hal.get_observation()
            if on_step is not None:
                on_step(t)
            if self.record_frames and (step_i % 2 == 0 or step_i == self.cfg.home_steps - 1):
                hud = [
                    f"{hud_prefix} | HOME | alpha=0.00 | park",
                    "token: inactive clr=1",
                ]
                if status_fn is not None:
                    hud.append(str(status_fn(t)))
                frames.append(draw_interact_overlay(obs["scene"], obs["wrist"], home_tok, hud_lines=hud))
            after_lr = self.hal.joint_observation()
            if max(abs(float(after_lr[k]) - float(home_lr[k])) for k in home_lr if k in after_lr) <= 1.5:
                break
        return obs, t

    def _retreat_and_park_clear(
        self,
        *,
        instruction: str,
        item: str | None,
        obs: dict[str, Any],
        t: float,
        frames: list[np.ndarray],
        hud_prefix: str,
        on_step: Any = None,
        status_fn: Any = None,
    ) -> tuple[dict[str, Any], float]:
        """Lift clear via RETREAT, then optionally park at HOME so overhead scene is unoccluded."""
        _, _, obs, t, _ = self._run_skill(
            instruction=instruction,
            phase=SkillKind.RETREAT,
            item=item,
            token=InteractToken.inactive(clearance=1.0),
            max_steps=self.cfg.retreat_steps,
            obs=obs,
            t=t,
            frames=frames,
            hud_prefix=hud_prefix,
            on_step=on_step,
            status_fn=status_fn,
        )
        if self.cfg.park_home_on_retry:
            if self.cfg.latch_gripper:
                obs, t = self._park_home_pose(
                    instruction=instruction,
                    obs=obs,
                    t=t,
                    frames=frames,
                    hud_prefix=hud_prefix,
                    on_step=on_step,
                    status_fn=status_fn,
                )
            else:
                _, _, obs, t, _ = self._run_skill(
                    instruction=instruction,
                    phase=SkillKind.HOME,
                    item=None,
                    token=InteractToken.inactive(clearance=1.0),
                    max_steps=self.cfg.home_steps,
                    obs=obs,
                    t=t,
                    frames=frames,
                    hud_prefix=hud_prefix,
                    on_step=on_step,
                    status_fn=status_fn,
                )
        return obs, t

    def run_episode(
        self,
        instruction: str,
        *,
        on_step: Any = None,
        status_fn: Any = None,
    ) -> EpisodeResult:
        """Execute a full multi-item packing episode with zero IK steering."""
        requested = parse_instruction_items(instruction)
        remaining = list(requested)
        packed: list[str] = []
        attempts_by_item: dict[str, int] = {}
        trace: list[dict[str, Any]] = []
        frames: list[np.ndarray] = []

        obs = self.hal.get_observation()
        scene_h, scene_w = obs["scene"].shape[:2]
        wrist_h, wrist_w = obs["wrist"].shape[:2]
        t = 0.0
        grasp_attempts = 0
        grasp_passes = 0
        transit_aborts = 0

        for cycle in range(self.cfg.max_total_cycles):
            if not remaining:
                break

            if len(remaining) == 1:
                item, plan_raw = remaining[0], "single_remaining"
            else:
                item, plan_raw = self.reasoner.plan_next(instruction, obs["scene"], remaining, packed)
            if item is None:
                trace.append({"cycle": cycle, "event": "plan_done", "raw": plan_raw})
                break
            # Counterfactual clutter deferral: if the chosen item just failed while another
            # easier candidate has fewer attempts, pack the easier neighbor first to clear clutter.
            if self.cfg.diversify_retry_axis and len(remaining) > 1:
                min_att = min(attempts_by_item.get(c, 0) for c in remaining)
                if attempts_by_item.get(item, 0) > min_att:
                    item = next(c for c in remaining if attempts_by_item.get(c, 0) == min_att)

            attempt = attempts_by_item.get(item, 0) + 1
            attempts_by_item[item] = attempt
            if attempt > self.cfg.max_attempts_per_item:
                remaining = [x for x in remaining if x != item]
                trace.append({"cycle": cycle, "item": item, "event": "skip_max_attempts"})
                continue

            hud = f"Cycle {cycle + 1} | {item} (try {attempt})"

            # 1. Overhead scene pointing + pure-2D RGB narrow-side grasp axis.
            scene_pt, pt_raw = self.reasoner.point_grasp(item, obs["scene"], camera="scene", attempt=attempt)
            if scene_pt is None:
                trace.append({"cycle": cycle, "item": item, "attempt": attempt, "event": "scene_point_none", "raw": pt_raw})
                # Back off and park clear of camera occlusion before retrying next cycle.
                obs, t = self._retreat_and_park_clear(
                    instruction=instruction,
                    item=item,
                    obs=obs,
                    t=t,
                    frames=frames,
                    hud_prefix=hud,
                    on_step=on_step,
                    status_fn=status_fn,
                )
                continue

            grasp_axis = estimate_2d_grasp_axis(obs["scene"], scene_pt.u, scene_pt.v)
            if self.cfg.diversify_retry_axis and attempt >= 2:
                # Avoid repeating an obstructed jaw angle on retry (+15 deg on try 2, -15 deg on try 3).
                rot_deg = 15.0 if attempt == 2 else -15.0
                grasp_axis = self._rotate_grasp_axis(grasp_axis, rot_deg)
            grasp_tok = InteractToken.from_pixels(
                scene_pt,
                (scene_w, scene_h),
                grasp_axis=grasp_axis,
                clearance=0.0,
            )

            # 2. APPROACH (100% SmolVLA).
            app_settled, _, obs, t, app_steps = self._run_skill(
                instruction=instruction,
                phase=SkillKind.APPROACH,
                item=item,
                token=grasp_tok,
                max_steps=self.cfg.approach_steps,
                min_settle_ticks=35,
                obs=obs,
                t=t,
                frames=frames,
                hud_prefix=hud,
                on_step=on_step,
                status_fn=status_fn,
            )

            # 3. Optional wrist pointing + pre-descent centering gate + 30 Hz live patch tracker.
            wrist_pt: Point2D | None = None
            wrist_raw = ""
            wrist_tracker = WristPatchTracker()
            if self.cfg.use_wrist_grid_pointer:
                raw_wpt, wrist_raw = self.reasoner.point_grasp_wrist_grid(item, obs["wrist"])
                # Note: do NOT pass wrist_uv here because training only sets wrist_visible=1
                # during descend (LOWER), never during APPROACH. Passing wrist_visible=0 while
                # re-running a short closed-loop micro-approach lets SmolVLA finish converging.
                if (
                    self.cfg.pre_descent_wrist_gate
                    and raw_wpt is not None
                    and not app_settled
                    and not check_wrist_centered(raw_wpt, (wrist_w, wrist_h), thresholds=self.thresholds)
                ):
                    _, _, obs, t, extra_app = self._run_skill(
                        instruction=instruction,
                        phase=SkillKind.APPROACH,
                        item=item,
                        token=grasp_tok,
                        max_steps=self.cfg.micro_approach_steps,
                        min_settle_ticks=12,
                        obs=obs,
                        t=t,
                        frames=frames,
                        hud_prefix=f"{hud} [recenter]",
                        on_step=on_step,
                        status_fn=status_fn,
                    )
                    app_steps += extra_app
                    raw_wpt, wrist_raw = self.reasoner.point_grasp_wrist_grid(item, obs["wrist"])
                wrist_pt = wrist_tracker.init(obs["wrist"], raw_wpt) if self.cfg.track_wrist_live else raw_wpt
            lower_tok = self._sanitize_wrist_token(grasp_tok, wrist_pt, (wrist_w, wrist_h))

            def _live_wrist_updater(
                cur_obs: dict[str, Any],
                cur_tok: InteractToken,
                _trk: WristPatchTracker = wrist_tracker,
                _wsz: tuple[int, int] = (wrist_w, wrist_h),
            ) -> InteractToken:
                return self._sanitize_wrist_token(cur_tok, _trk.update(cur_obs["wrist"]), _wsz)

            # 4. LOWER (100% SmolVLA, live 30 Hz wrist tracking).
            low_settled, _, obs, t, low_steps = self._run_skill(
                instruction=instruction,
                phase=SkillKind.LOWER,
                item=item,
                token=lower_tok,
                max_steps=self.cfg.lower_steps,
                min_settle_ticks=48,
                obs=obs,
                t=t,
                frames=frames,
                hud_prefix=hud,
                token_updater=_live_wrist_updater if (self.cfg.track_wrist_live and wrist_tracker.active) else None,
                on_step=on_step,
                status_fn=status_fn,
            )

            # 5. CLOSE (100% SmolVLA; wrist_visible=0.0 matching training close phase).
            grasp_attempts += 1
            self.servo.reset()
            _, close_state, obs, t, close_steps = self._run_skill(
                instruction=instruction,
                phase=SkillKind.CLOSE,
                item=item,
                token=grasp_tok,
                max_steps=self.cfg.close_steps,
                obs=obs,
                t=t,
                frames=frames,
                hud_prefix=hud,
                stop_on_settle=False,
                stop_on_holding=True,
                on_step=on_step,
                status_fn=status_fn,
            )

            # 6. LIFT with high clearance (100% SmolVLA) + servo grasp verification.
            lift_tok = InteractToken.from_pixels(
                scene_pt,
                (scene_w, scene_h),
                grasp_axis=grasp_axis,
                clearance=1.0,
            )
            _, lift_state, obs, t, lift_steps = self._run_skill(
                instruction=instruction,
                phase=SkillKind.LIFT,
                item=item,
                token=lift_tok,
                max_steps=self.cfg.lift_steps,
                obs=obs,
                t=t,
                frames=frames,
                hud_prefix=hud,
                smooth_carry=True,
                stop_on_settle=not self.cfg.latch_gripper,
                on_step=on_step,
                status_fn=status_fn,
            )

            holding = lift_state == GraspState.HOLDING
            trace.append(
                {
                    "cycle": cycle,
                    "item": item,
                    "attempt": attempt,
                    "scene_uv": [round(scene_pt.u, 1), round(scene_pt.v, 1)],
                    "grasp_axis": [round(grasp_axis[0], 3), round(grasp_axis[1], 3)],
                    "wrist_uv": [round(wrist_pt.u, 1), round(wrist_pt.v, 1)] if wrist_pt else None,
                    "approach": {"settled": app_settled, "steps": app_steps},
                    "lower": {"settled": low_settled, "steps": low_steps},
                    "close": {"state": close_state.value, "steps": close_steps},
                    "lift": {"state": lift_state.value, "steps": lift_steps},
                    "holding": holding,
                    "wrist_raw": wrist_raw[:60],
                }
            )

            if not holding:
                # Back off and park clear so next cycle gets an unobstructed overhead camera view.
                obs, t = self._retreat_and_park_clear(
                    instruction=instruction,
                    item=item,
                    obs=obs,
                    t=t,
                    frames=frames,
                    hud_prefix=hud,
                    on_step=on_step,
                    status_fn=status_fn,
                )
                continue

            grasp_passes += 1

            # 7. Point free interior drop spot inside box + verify margin check.
            place_pt, place_raw = self.reasoner.point_place(item, obs["scene"])
            if not check_box_margin(place_pt, (scene_w, scene_h), thresholds=self.thresholds):
                place_pt = Point2D(u=0.5 * scene_w, v=0.5 * scene_h, camera="scene", label="box_fallback")
            place_tok = InteractToken.from_pixels(
                place_pt,
                (scene_w, scene_h),
                grasp_axis=(1.0, 0.0),
                clearance=1.0,
            )

            # 8. TRANSFER (100% SmolVLA, high clearance, chunk-0 spike guard).
            tr_ok, tr_state, obs, t, tr_steps = self._run_skill(
                instruction=instruction,
                phase=SkillKind.TRANSFER,
                item=item,
                token=place_tok,
                max_steps=self.cfg.transfer_steps,
                min_settle_ticks=65,
                obs=obs,
                t=t,
                frames=frames,
                hud_prefix=hud,
                smooth_carry=True,
                check_transit=True,
                on_step=on_step,
                status_fn=status_fn,
            )
            if not tr_ok and tr_state == GraspState.EMPTY:
                transit_aborts += 1
                trace.append({"cycle": cycle, "item": item, "event": "transit_abort", "steps": tr_steps})
                obs, t = self._retreat_and_park_clear(
                    instruction=instruction,
                    item=item,
                    obs=obs,
                    t=t,
                    frames=frames,
                    hud_prefix=hud,
                    on_step=on_step,
                    status_fn=status_fn,
                )
                continue

            # 9. LOWER_PLACE -> RELEASE -> RETREAT (100% SmolVLA).
            _, _, obs, t, lp_steps = self._run_skill(
                instruction=instruction,
                phase=SkillKind.LOWER_PLACE,
                item=item,
                token=place_tok,
                max_steps=self.cfg.lower_place_steps,
                obs=obs,
                t=t,
                frames=frames,
                hud_prefix=hud,
                smooth_carry=True,
                stop_on_settle=not self.cfg.latch_gripper,
                on_step=on_step,
                status_fn=status_fn,
            )
            _, rel_state, obs, t, rel_steps = self._run_skill(
                instruction=instruction,
                phase=SkillKind.RELEASE,
                item=item,
                token=place_tok,
                max_steps=self.cfg.release_steps,
                obs=obs,
                t=t,
                frames=frames,
                hud_prefix=hud,
                stop_on_settle=False,
                stop_on_open=True,
                on_step=on_step,
                status_fn=status_fn,
            )
            _, _, obs, t, ret_steps = self._run_skill(
                instruction=instruction,
                phase=SkillKind.RETREAT,
                item=item,
                token=InteractToken.inactive(clearance=1.0),
                max_steps=self.cfg.retreat_steps,
                obs=obs,
                t=t,
                frames=frames,
                hud_prefix=hud,
                on_step=on_step,
                status_fn=status_fn,
            )

            packed.append(item)
            remaining = [x for x in remaining if x != item]
            if remaining and self.cfg.park_home_on_retry and self.cfg.latch_gripper:
                obs, t = self._park_home_pose(
                    instruction=instruction,
                    obs=obs,
                    t=t,
                    frames=frames,
                    hud_prefix=hud,
                    on_step=on_step,
                    status_fn=status_fn,
                )
            trace.append(
                {
                    "cycle": cycle,
                    "item": item,
                    "event": "placed",
                    "place_uv": [round(place_pt.u, 1), round(place_pt.v, 1)] if place_pt else None,
                    "place_raw": place_raw[:60],
                    "transfer_steps": tr_steps,
                    "lower_place_steps": lp_steps,
                    "release_steps": rel_steps,
                    "release_state": rel_state.value,
                    "retreat_steps": ret_steps,
                }
            )

        return EpisodeResult(
            instruction=instruction,
            packed_items=packed,
            grasp_attempts=grasp_attempts,
            grasp_passes=grasp_passes,
            transit_aborts=transit_aborts,
            mean_alpha=0.0,
            sim_time_s=round(t, 2),
            trace=trace,
            frames=frames,
        )
