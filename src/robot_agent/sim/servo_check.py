"""Servo-only grasp, drop, and placement checks (no privileged simulator poses)."""
from __future__ import annotations
from dataclasses import dataclass
from enum import Enum

class GraspState(str, Enum):
    OPEN = "OPEN"
    EMPTY_CLOSED = "EMPTY_CLOSED"
    HOLDING = "HOLDING"
    DROPPED = "DROPPED"

@dataclass(frozen=True)
class ServoReading:
    cmd: float
    actual: float
    force: float
    state: GraspState
    gap: float

    def summary(self) -> str:
        return f"state={self.state.value} cmd={self.cmd:.1f} actual={self.actual:.1f} gap={self.gap:.1f} force={self.force:.2f}"

class ServoGraspChecker:
    """Debounced gripper state classifier from command-vs-actual gap and actuator load."""

    def __init__(
        self,
        *,
        open_thresh: float = 40.0,
        close_cmd_thresh: float = 25.0,
        hold_gap_thresh: float = 2.5,
        hold_force_thresh: float = 0.25,
        debounce_ticks: int = 3,
    ) -> None:
        self._open_thresh = open_thresh
        self._close_cmd_thresh = close_cmd_thresh
        self._hold_gap_thresh = hold_gap_thresh
        self._hold_force_thresh = hold_force_thresh
        self._debounce = max(1, debounce_ticks)
        self._was_holding = False
        self._state = GraspState.OPEN
        self._pending: GraspState | None = None
        self._pending_count = 0

    @property
    def state(self) -> GraspState:
        return self._state

    def reset(self) -> None:
        self._was_holding = False
        self._state = GraspState.OPEN
        self._pending = None
        self._pending_count = 0

    def update(self, cmd: float, actual: float, force: float) -> ServoReading:
        gap = float(actual - cmd)
        if actual > self._open_thresh:
            raw = GraspState.OPEN
        elif cmd <= self._close_cmd_thresh:
            has_obj = (gap > self._hold_gap_thresh) or (abs(force) > self._hold_force_thresh)
            if has_obj:
                raw = GraspState.HOLDING
            elif self._was_holding:
                raw = GraspState.DROPPED
            else:
                raw = GraspState.EMPTY_CLOSED
        else:
            raw = self._state

        if raw == self._pending:
            self._pending_count += 1
        else:
            self._pending = raw
            self._pending_count = 1

        if self._pending_count >= self._debounce:
            self._state = raw
            if raw == GraspState.HOLDING:
                self._was_holding = True
            elif raw == GraspState.OPEN:
                self._was_holding = False

        return ServoReading(cmd=float(cmd), actual=float(actual), force=float(force), state=self._state, gap=gap)
