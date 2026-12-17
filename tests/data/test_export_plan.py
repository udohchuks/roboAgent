"""Episode planning and the data checks, on small made-up raw runs."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from robot_agent.data import checks
from robot_agent.data.export_plan import _segments, plan_run
from robot_agent.data.instructions import load_menu
from robot_agent.data.raw_record import PHASE_ID, RawRun

TASK = "Pack the plum into the box."


def _run(phases: list[str], mode: str = "continuous", mask: list[bool] | None = None, seed: int = 1000) -> RawRun:
    n = len(phases)
    items = ["box", "plum"]
    obj = [1 if p not in ("home", "done", "idle") else -1 for p in phases]
    actions = np.cumsum(np.ones((n, 6), dtype=np.float32), axis=0)
    frames = {
        "t": np.arange(n) / 30.0,
        "phase_id": np.array([PHASE_ID[p] for p in phases]),
        "obj_id": np.array(obj),
        "train_mask": np.array(mask if mask is not None else [True] * n),
        "action_label": actions,
        "action_executed": actions.copy(),
        "state": actions.copy(),
    }
    meta = {"instruction": TASK, "mode": mode, "seed": seed, "items": items, "targets": ["plum"]}
    return RawRun(run_dir=Path(f"run_{mode}_{seed}"), meta=meta, events=[], frames=frames)


def test_segments_have_inclusive_ends() -> None:
    assert _segments(["a", "a", None, "b", "b", "b"]) == [(0, 1, "a"), (3, 5, "b")]
    assert _segments([None, None]) == []


def test_continuous_run_gives_copies_a_and_b() -> None:
    phases = ["approach"] * 20 + ["descend"] * 10 + ["close"] * 10 + ["home"] * 10
    eps = plan_run(_run(phases), load_menu(), min_frames=8)
    a = [e for e in eps if e.copy == "A"]
    b = [e for e in eps if e.copy == "B"]
    assert len(a) == 1 and (a[0].start, a[0].end) == (0, 49)
    assert a[0].prompt == f"Task: {TASK}"
    assert [(e.start, e.end, e.step) for e in b] == [
        (0, 39, "Pick up the plum and place it into the box."),
        (40, 49, "Go home."),
    ]
    assert not [e for e in eps if e.copy == "C"]


def test_stepwise_run_gives_copy_c_per_action_step() -> None:
    phases = ["approach"] * 20 + ["descend"] * 12 + ["close"] * 12
    eps = plan_run(_run(phases, mode="stepwise"), load_menu(), min_frames=8)
    assert [(e.copy, e.start, e.end, e.step) for e in eps] == [
        ("C", 0, 19, "Move above the plum."),
        ("C", 20, 31, "Lower to the plum."),
        ("C", 32, 43, "Close the gripper."),
    ]


def test_masked_frames_split_episodes_and_short_pieces_drop() -> None:
    phases = ["approach"] * 30
    mask = [True] * 10 + [False] * 5 + [True] * 3 + [False] * 2 + [True] * 10
    eps = plan_run(_run(phases, mask=mask), load_menu(), min_frames=8)
    a = [(e.start, e.end) for e in eps if e.copy == "A"]
    assert a == [(0, 9), (20, 29)]  # the 3-frame piece is too short
    assert checks.check_masks([_run(phases, mask=mask)], eps)["passed"]


def test_hold_check_passes_real_holds_and_skips_the_final_step() -> None:
    phases = ["approach"] * 40 + ["descend"] * 40
    run = _run(phases, mode="stepwise")
    run.frames["action_label"][10:40] = run.frames["action_label"][10]  # 30-frame hold
    eps = plan_run(run, load_menu())
    report = checks.check_holds([run], eps)
    assert report["checked"] == 1 and report["passed"] == 1  # the last step is not checked


def test_hold_check_flags_a_step_without_hold() -> None:
    run = _run(["approach"] * 40 + ["descend"] * 40, mode="stepwise")
    report = checks.check_holds([run], plan_run(run, load_menu()))
    assert report["passed"] == 0


def test_split_check() -> None:
    assert checks.check_split([_run(["approach"] * 10, seed=1000)], "train")["passed"]
    assert not checks.check_split([_run(["approach"] * 10, seed=510)], "train")["passed"]


def test_continuous_run_emits_copy_d_action_steps_when_enabled() -> None:
    phases = ["approach"] * 16 + ["descend"] * 12 + ["close"] * 10 + ["home"] * 10
    eps = plan_run(_run(phases, mode="continuous"), load_menu(), min_frames=8, include_continuous_actions=True)
    d_eps = [(e.copy, e.start, e.end, e.step) for e in eps if e.copy == "D"]
    assert d_eps == [
        ("D", 0, 15, "Move above the plum."),
        ("D", 16, 27, "Lower to the plum."),
        ("D", 28, 37, "Close the gripper."),
        ("D", 38, 47, "Go home."),
    ]
