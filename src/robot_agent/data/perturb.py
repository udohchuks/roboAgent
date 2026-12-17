"""Perturbations for training data: push what the arm does, keep the teacher's clean label.

The idea (DART): the images and joint state show the arm off course, while the recorded
action label stays the teacher's command, which points back on course. So the student
learns "when I am off, come back".

Kinds (one per run, chosen from the seed):

- ``push``  (P1): 1-3 cm sideways offset during the approach, then released (it never
  runs on into the descend).
- ``wrist`` (P2): 5-15 deg wrist-roll offset during the descend, then released (it never
  runs on into the close).
- ``noise`` (P3): small smooth noise on the arm joints during free motion, ramped in and out.
- ``miss``  (P4): 2.5-3.5 cm sideways shift at the descend, held until the grasp is
  decided (the teacher lifts, backs off after an empty grasp, retries, or moves on). These frames are masked out of training
  (``train_mask`` = 0): the student must never learn the mistake, only the recovery.
- ``world`` (P5): the world changes (object moved during the grasp, or dropped).

Example (push on the plum): ticks 60-69 ramp the offset in, ticks 70-84 hold the arm
2 cm off while the label still says "go to the plum", tick 85 on the servos bring the
arm back. All of these frames keep ``train_mask`` = 1.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any

ARM_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
KINDS = ("none", "push", "descend_push", "wrist", "noise", "miss", "world")
FREE_PHASES = frozenset({"approach_via", "approach", "transfer_via", "transfer", "home"})
PUSH_PHASES = frozenset({"approach_via", "approach"})


@dataclass(frozen=True)
class PerturbConfig:
    """Shares and sizes of each perturbation kind."""

    weights: dict[str, float] = field(
        default_factory=lambda: {
            "none": 0.10,
            "push": 0.22,
            "descend_push": 0.18,
            "wrist": 0.12,
            "noise": 0.15,
            "miss": 0.13,
            "world": 0.10,
        }
    )
    push_m: tuple[float, float] = (0.01, 0.03)
    descend_push_m: tuple[float, float] = (0.014, 0.028)
    descend_ramp_s: float = 0.15
    descend_hold_s: float = 0.18
    wrist_deg: tuple[float, float] = (5.0, 15.0)
    noise_deg: float = 1.5
    miss_m: tuple[float, float] = (0.025, 0.035)
    ramp_s: float = 0.3
    hold_s: float = 0.5
    start_delay_s: float = 0.1


def choose_kind(seed: int, cfg: PerturbConfig | None = None) -> str:
    """Pick this run's perturbation kind from its seed (repeatable)."""
    c = cfg or PerturbConfig()
    rng = random.Random(seed * 7919 + 13)
    kinds = list(c.weights)
    return rng.choices(kinds, weights=[c.weights[k] for k in kinds], k=1)[0]


class Perturber:
    """Turns the teacher's clean action into the executed action for one run."""

    def __init__(self, kind: str, seed: int, dt: float, cfg: PerturbConfig | None = None) -> None:
        if kind not in KINDS:
            raise ValueError(f"Unknown perturbation kind {kind!r}; expected one of {KINDS}")
        self.kind = kind
        self.cfg = cfg or PerturbConfig()
        self.dt = dt
        self._rng = random.Random(seed * 104729 + 7)
        self._sign = self._rng.choice((-1.0, 1.0))
        self._size = 0.0
        self._target: str | None = None
        self._start: int | None = None
        self._release: int | None = None
        self._pan_deg = 0.0
        self._masked_ticks = 0
        self._active_ticks = 0
        self._retry_at_start = 0
        self._level = 0.0
        self._decided = False
        self._end: int | None = None
        self._noise = [
            (self._rng.uniform(0.3, 1.0), self._rng.uniform(0.0, 2 * math.pi), self._rng.uniform(0.5, 1.0))
            for _ in ARM_JOINTS
        ]
        self.world_hook: Any = None
        if kind == "push":
            self._size = self._rng.uniform(*self.cfg.push_m)
        elif kind == "descend_push":
            self._size = self._rng.uniform(*self.cfg.descend_push_m)
        elif kind == "wrist":
            self._size = self._rng.uniform(*self.cfg.wrist_deg)
        elif kind == "miss":
            self._size = self._rng.uniform(*self.cfg.miss_m)

    # ------------------------------------------------------------------ helpers
    def _ticks(self, seconds: float) -> int:
        return max(1, round(seconds / self.dt))

    @staticmethod
    def _pan_offset_deg(shift_m: float, reach_m: float) -> float:
        """Sideways shift at the gripper as a shoulder-pan offset (small-angle)."""
        return math.degrees(shift_m / max(reach_m, 0.08))

    def _target_on(self, tick: int, phase: str, obj: str | None, retry: int) -> bool:
        """Whether the perturbation should be fully on at this tick (before ramping)."""
        if self.kind == "noise":
            return phase in FREE_PHASES
        if self._start is None or tick < self._start:
            return False
        since = tick - self._start
        if self.kind == "descend_push":
            d_win = self._ticks(self.cfg.descend_ramp_s) + self._ticks(self.cfg.descend_hold_s)
            return since < d_win and phase == "descend"
        window = self._ticks(self.cfg.ramp_s) + self._ticks(self.cfg.hold_s)
        if self.kind == "push":
            return since < window and phase in PUSH_PHASES
        if self.kind == "wrist":
            return since < window and phase == "descend"
        if self.kind == "miss":
            return not self._decided
        return False

    # ------------------------------------------------------------------ main API
    def apply(
        self,
        tick: int,
        phase: str,
        obj: str | None,
        retry: int,
        action: dict[str, float],
        reach_m: float,
    ) -> tuple[dict[str, float], bool]:
        """Return (executed action, train_mask) for this tick.

        Every kind moves a level between 0 and 1 by one ramp step per tick, so the executed
        command never jumps. Push and wrist offsets switch off as soon as the arm leaves
        their phase, so they never run on into the grasp.
        """
        executed = dict(action)
        mask = True

        if self.kind in ("push", "descend_push", "wrist", "miss") and self._start is None:
            trigger_phase = "approach" if self.kind == "push" else "descend"
            if phase == trigger_phase and retry == 0 and obj is not None:
                self._target = obj
                # A push lands mid-approach; descend_push starts immediately so it clears before close.
                if self.kind == "push":
                    delay = self._rng.uniform(0.3, 0.6)
                elif self.kind == "descend_push":
                    delay = 0.0
                else:
                    delay = self.cfg.start_delay_s
                self._start = tick + (0 if delay <= 0.0 else self._ticks(delay))
                self._retry_at_start = retry
                if self.kind in ("push", "descend_push", "miss"):
                    self._pan_deg = self._sign * self._pan_offset_deg(self._size, reach_m)

        if self.kind == "miss" and self._start is not None and tick >= self._start and not self._decided:
            # The grasp outcome is decided once the teacher lifts (held, maybe off-centre),
            # backs off (empty grasp), retries, or moves on to another object (skipped).
            self._decided = (
                retry > self._retry_at_start or phase in ("lift", "back_off") or obj != self._target
            )
            if self._decided:
                self._release = tick

        on = self._target_on(tick, phase, obj, retry)
        ramp_s = self.cfg.descend_ramp_s if self.kind == "descend_push" else self.cfg.ramp_s
        step = 1.0 / self._ticks(ramp_s)
        self._level = min(1.0, self._level + step) if on else max(0.0, self._level - step)
        if self._level > 0.0:
            self._active_ticks += 1
            self._end = None
        elif self._active_ticks and self._end is None:
            self._end = tick

        if self.kind == "miss" and on:
            mask = False  # the deliberate mistake: never a training target
            self._masked_ticks += 1

        e = self._level
        if self.kind in ("push", "descend_push", "miss"):
            executed["shoulder_pan.pos"] += self._pan_deg * e
        elif self.kind == "wrist":
            executed["wrist_roll.pos"] += self._sign * self._size * e
        elif self.kind == "noise":
            t = tick * self.dt
            for name, (freq, ph, amp) in zip(ARM_JOINTS, self._noise, strict=True):
                executed[f"{name}.pos"] += e * self.cfg.noise_deg * amp * math.sin(2 * math.pi * freq * t + ph)
        return executed, mask

    def summary(self) -> dict[str, Any]:
        """What was applied, for the run's metadata."""
        return {
            "kind": self.kind,
            "target": self._target,
            "size": round(self._size, 4),
            "sign": self._sign,
            "start_tick": self._start,
            "release_tick": self._release,
            "end_tick": self._end,
            "active_ticks": self._active_ticks,
            "masked_ticks": self._masked_ticks,
            "world_hook": type(self.world_hook).__name__ if self.world_hook is not None else None,
        }
