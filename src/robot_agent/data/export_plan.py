"""Plan training episodes from raw teacher records.

Each raw run is cut into training episodes, one prompt per episode:

- Copy A (continuous runs): task only, the whole run.
- Copy B (continuous runs): task + object step, one episode per object step.
- Copy C (stepwise runs): task + action step, one episode per action step, each ending
  in its real 1 s hold.

Masked frames (the deliberate mistakes in "miss" perturbations) are never included: an
episode is split around them. Cutting per step keeps every 50-action training target
inside its own step; LeRobot pads past the end and leaves the padding out of the loss.

Example: a continuous run of "Pack the plum and the strawberry into the box." gives one
copy-A episode (the whole run) and copy-B episodes "Pick up the plum ..." (frames 0-250),
"Pick up the strawberry ..." (251-480) and "Go home." (481-510).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from robot_agent.data.instructions import InstructionMenu
from robot_agent.data.raw_record import RawRun

COPY_LEVEL = {"A": "task", "B": "object", "C": "action", "D": "action"}


@dataclass(frozen=True)
class TrainingEpisode:
    """One training episode: a frame range of a raw run with one prompt."""

    copy: str
    run_dir: Path
    seed: int
    mode: str
    start: int
    end: int  # inclusive
    prompt: str
    step: str | None

    @property
    def length(self) -> int:
        return self.end - self.start + 1


def _segments(keys: list[object | None]) -> list[tuple[int, int, object]]:
    """Contiguous runs of equal, non-None keys as (start, end_inclusive, key)."""
    out: list[tuple[int, int, object]] = []
    start = None
    for i, k in enumerate([*keys, None]):
        if start is not None and (k is None or k != keys[start]):
            out.append((start, i - 1, keys[start]))
            start = None
        if start is None and k is not None and i < len(keys):
            start = i
    return out


def plan_run(
    run: RawRun,
    menu: InstructionMenu,
    min_frames: int = 8,
    *,
    include_continuous_actions: bool = False,
) -> list[TrainingEpisode]:
    """Cut one raw run into training episodes for its copies.

    When ``include_continuous_actions`` is True, continuous runs also emit Copy ``D``:
    per-action-step episodes using the exact same ``action_steps`` prompts as Copy ``C``,
    unlocking perturbed DART recovery runs for action-step training without cross-phase bleed.
    """
    task = str(run.meta["instruction"])
    mode = str(run.meta.get("mode", "continuous"))
    seed = int(run.meta["seed"])
    mask = run.frames["train_mask"].astype(bool)
    n = len(mask)
    if mode == "continuous":
        copies: tuple[str, ...] = ("A", "B", "D") if include_continuous_actions else ("A", "B")
    else:
        copies = ("C",)

    episodes: list[TrainingEpisode] = []
    for copy in copies:
        level = COPY_LEVEL[copy]
        keys: list[object | None] = []
        for i in range(n):
            if not mask[i]:
                keys.append(None)
                continue
            step = menu.step_text(level, run.phase_at(i), run.object_at(i))
            if level == "task":
                keys.append("task")
            else:
                keys.append(step)  # None (no step at this frame) ends the segment
        for start, end, key in _segments(keys):
            if end - start + 1 < min_frames:
                continue
            step = None if copy == "A" else str(key)
            episodes.append(
                TrainingEpisode(
                    copy=copy,
                    run_dir=run.run_dir,
                    seed=seed,
                    mode=mode,
                    start=start,
                    end=end,
                    prompt=menu.prompt(task, step),
                    step=step,
                )
            )
    return episodes
