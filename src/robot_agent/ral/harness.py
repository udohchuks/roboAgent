"""Fixed InteractToken harness: 100% SmolVLA 6-DOF motion, zero IK, zero depth.

System 2 (Molmo2-ER) populates the slim 8-float InteractToken and step prompts at runtime,
including 0-100 wrist-grid pointing for grasp retries. The fixed check library guards
transitions and applies hard stop-and-hold safety only. SmolVLA drives every joint.
"""

from __future__ import annotations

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
)
from robot_agent.ral.contracts import GraspState, Point2D, SkillKind
from robot_agent.ral.interact_token import (
    InteractToken,
    WristPatchTracker,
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
from robot_agent.ral.safety import SafetyConfig, SafetyKernel, ServoGraspGate


@dataclass(frozen=True)
class HarnessConfig:
    """Bounded step budgets and retry limits for the fixed InteractToken harness."""

    max_attempts_per_item: int = 3
    max_total_cycles: int = 12
    approach_steps: int = 85
    lower_steps: int = 65
    close_steps: int = 42
    lift_steps: int = 45
    transfer_steps: int = 125
    lower_place_steps: int = 55
    release_steps: int = 32
    retreat_steps: int = 42
    home_steps: int = 48
    use_wrist_grid_pointer: bool = True
    track_wrist_live: bool = True
    park_home_on_retry: bool = True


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
            if isinstance(obs.get("scene"), np.ndarray):
                self._obs_cache["fovea"] = crop_target_fovea(obs["scene"], token)
        if hasattr(self.vla, "set_interact_token"):
            self.vla.set_interact_token(tok_vec, clear_queue=False)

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
        prompt = step_instruction_for(instruction, phase, item)
        self.vla.set_instruction(prompt, t=t)
        self.vla.reset()
        if hasattr(self.vla, "set_interact_token"):
            self.vla.set_interact_token(token.to_vector(), clear_queue=True)

        ee_hist: deque[np.ndarray] = deque(maxlen=max(12, self.thresholds.settle_window + 2))
        state = self.servo.state
        settled = False
        steps_used = 0

        for step_i in range(max_steps):
            steps_used = step_i + 1
            self._sync_obs_cache(obs, token)
            vla_act = self.vla.get_action(t)
            cur_lr = self.hal.joint_observation()

            verdict = apply_safety_hold(
                self.kernel,
                vla_act,
                cur_lr,
                smooth_carry=smooth_carry,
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

            item, plan_raw = self.reasoner.plan_next(instruction, obs["scene"], remaining, packed)
            if item is None:
                trace.append({"cycle": cycle, "event": "plan_done", "raw": plan_raw})
                break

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

            # 3. Optional wrist pointing + 30 Hz live patch tracker during LOWER.
            wrist_pt: Point2D | None = None
            wrist_raw = ""
            wrist_tracker = WristPatchTracker()
            if self.cfg.use_wrist_grid_pointer:
                raw_wpt, wrist_raw = self.reasoner.point_grasp_wrist_grid(item, obs["wrist"])
                wrist_pt = wrist_tracker.init(obs["wrist"], raw_wpt) if self.cfg.track_wrist_live else raw_wpt
            lower_tok = grasp_tok.with_wrist(wrist_pt, (wrist_w, wrist_h))

            def _live_wrist_updater(
                cur_obs: dict[str, Any],
                cur_tok: InteractToken,
                _trk: WristPatchTracker = wrist_tracker,
                _wsz: tuple[int, int] = (wrist_w, wrist_h),
            ) -> InteractToken:
                return cur_tok.with_wrist(_trk.update(cur_obs["wrist"]), _wsz)

            # 4. LOWER (100% SmolVLA, live 30 Hz wrist tracking).
            low_settled, _, obs, t, low_steps = self._run_skill(
                instruction=instruction,
                phase=SkillKind.LOWER,
                item=item,
                token=lower_tok,
                max_steps=self.cfg.lower_steps,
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
