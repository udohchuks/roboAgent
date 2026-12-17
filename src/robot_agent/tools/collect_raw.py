"""Record raw teacher runs for training data (``collect-raw``).

Runs the privileged teacher on a range of seeds in two passes. The physics pass renders
nothing and saves the full sim state at every tick; failed runs are dropped there. Kept
runs are then rendered from the saved states. Labels are built later from the raw records.

Example::

    uv run collect-raw --task order_packing --seed-start 1000 --n 3 --out outputs/raw/local_test
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from robot_agent.sim.units import JOINT_NAMES
from robot_agent.tools.check_render import configure_gl


class _NoRender:
    """Renderer stand-in for the physics pass: the teacher never needs images."""

    def render(self, data: Any, camera: str) -> None:
        raise RuntimeError("The physics pass must not render cameras")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Record raw teacher runs for training data.")
    parser.add_argument("--task", choices=("order_packing",), default="order_packing")
    parser.add_argument("--seed-start", type=int, required=True, help="First seed to run.")
    parser.add_argument("--n", type=int, default=10, help="Number of seeds to run (default: 10).")
    parser.add_argument("--out", type=Path, required=True, help="Output folder for run directories.")
    parser.add_argument(
        "--mode",
        choices=("continuous", "stepwise"),
        default="continuous",
        help="continuous: normal motion. stepwise: the teacher holds 1 s at every step boundary.",
    )
    parser.add_argument(
        "--perturb",
        choices=("auto", "none", "push", "descend_push", "wrist", "noise", "miss", "world"),
        default="auto",
        help="Perturbation kind; 'auto' picks one per seed (stepwise runs are never perturbed).",
    )
    parser.add_argument(
        "--wide-gripper",
        action="store_true",
        help="Prefer wider jaw aperture (~8.5-10.5 cm) when obstacle-free, falling back near neighbors.",
    )
    parser.add_argument("--hold-s", type=float, default=1.0, help="Stepwise hold at each boundary (s).")
    parser.add_argument("--max-seconds", type=float, default=90.0, help="Teacher-time cap per episode (s).")
    parser.add_argument("--no-render", action="store_true", help="Physics pass only (no videos).")
    parser.add_argument("--config", default=None, help="Optional scene YAML config.")
    parser.add_argument("--catalog", default=None, help="Optional object catalog YAML.")
    parser.add_argument("--gl", choices=("auto", "egl", "osmesa", "glfw"), default="auto")
    return parser


def _step_key(menu: Any, phase: str) -> str:
    """Action-step template for a phase (phases sharing a template are one step)."""
    return menu.action_steps.get(phase, phase)


def _record_run(
    *,
    seed: int,
    task: str,
    mode: str,
    perturb: str,
    hold_s: float,
    scene_cfg: Any,
    catalog: Any,
    max_seconds: float,
    run_dir: Path,
    render: bool,
    wide_gripper: bool = False,
) -> dict[str, Any]:
    """Physics pass (headless), then render pass if the teacher succeeded.

    The teacher reads sim state only, so the physics pass renders nothing. Each tick saves
    the full MuJoCo state. Kept runs are then rendered by loading those states back.

    Stepwise mode holds the last command for ``hold_s`` at each action-step boundary while
    the sim keeps running. The teacher gets a clock that pauses during holds
    (teacher time = sim time - total hold time), so its timed moves do not jump.
    """
    import mujoco

    from robot_agent.data.instructions import load_menu
    from robot_agent.data.perturb import Perturber, choose_kind
    from robot_agent.data.raw_record import SIM_STATE_SPEC, RawRunWriter, render_run
    from robot_agent.leaders.teacher import PrivilegedTeacher, load_teacher_config, make_tool_ik
    from robot_agent.sim.follower import SimFollower
    from robot_agent.sim.state import PrivilegedState
    from robot_agent.tasks import packing
    from robot_agent.tasks.disturbances import DropFromGripper, MoveDuringGrasp
    from robot_agent.tasks.rules import in_container

    menu = load_menu()
    episode = packing.generate(seed, catalog=catalog)
    follower = SimFollower(scene_cfg, items=episode.items, catalog=catalog, renderer_override=_NoRender())
    state = PrivilegedState(follower.model, follower.data)
    teacher_cfg = load_teacher_config()
    events: list[tuple[int, str, str]] = []
    tick_now = 0

    def _on_phase(t: float, obj: str, phase: str) -> None:
        events.append((tick_now, obj, phase))

    teacher = PrivilegedTeacher(
        scene_cfg,
        episode,
        catalog,
        state,
        make_tool_ik(follower.model, teacher_cfg),
        teacher_cfg=teacher_cfg,
        gripper_range=follower.gripper_range,
        on_phase=_on_phase,
        wide_open_margin_m=(0.032 if wide_gripper else None),
        wide_min_open_cmd=(38.0 if wide_gripper else None),
    )
    hold_s_score = packing.load_packing_config().hold_s
    scorer = packing.PackingScorer(episode, catalog=catalog, hold_s=hold_s_score)

    dt = 1.0 / scene_cfg.control.rate_hz
    kind = "none" if mode == "stepwise" else (choose_kind(seed) if perturb == "auto" else perturb)
    perturber = Perturber(kind, seed, dt)
    if kind == "world":
        first = next(iter(episode.targets))
        perturber.world_hook = (
            MoveDuringGrasp(target=first, seed=seed)
            if seed % 2 == 0
            else DropFromGripper(target=first, catalog=catalog, seed=seed)
        )

    items = [it.name for it in episode.items]
    objects = [n for n in items if not catalog.is_container(n)]
    containers = [n for n in items if catalog.is_container(n)]
    box = containers[0] if containers else None
    writer = RawRunWriter(run_dir, items)
    sim_state = np.empty(mujoco.mj_stateSize(follower.model, SIM_STATE_SPEC), dtype=np.float64)
    base_xy = state.body_pose("base")[0][:2]

    hold_ticks = max(1, round(hold_s / dt))
    hold_left = 0
    held_s = 0.0
    held_phase: str | None = None
    held_obj: str | None = None
    held_retry = 0
    last_action: dict[str, float] | None = None
    last_phase: str | None = None
    last_obj: str | None = None
    last_retry = 0
    teacher_t = 0.0
    limit_s = min(float(episode.time_limit_s), float(max_seconds))
    max_ticks = int(limit_s / dt) * (3 if mode == "stepwise" else 1) + 1

    result = scorer.score(state, 0.0)
    final_t = 0.0
    try:
        for tick in range(max_ticks):
            tick_now = tick
            sim_t = tick * dt
            final_t = sim_t
            if teacher_t > limit_s:
                break
            mujoco.mj_getState(follower.model, follower.data, sim_state, SIM_STATE_SPEC)
            joints = follower.joint_observation()
            gripper = follower.gripper_signals()

            if hold_left > 0:
                # Stepwise hold: repeat the last command; the teacher's clock is paused.
                action = dict(last_action)  # type: ignore[arg-type]
                phase, obj, retry = held_phase or "idle", held_obj, held_retry
                hold_left -= 1
                held_s += dt
            else:
                teacher_t = sim_t - held_s
                action = teacher.get_action(teacher_t)
                phase, obj, retry = teacher.phase, teacher.current_object, teacher.retry_count
                boundary = (
                    mode == "stepwise"
                    and last_phase is not None
                    and last_action is not None
                    and (_step_key(menu, phase) != _step_key(menu, last_phase) or obj != last_obj)
                )
                if boundary:
                    # Hold before the new step starts; the frames keep the finished step's label.
                    held_phase, held_obj, held_retry = last_phase, last_obj, last_retry
                    action = dict(last_action)  # type: ignore[arg-type]
                    hold_left = hold_ticks - 1
                    held_s += dt
                    # The new step starts after the hold; remember it so it is not held again.
                    last_phase, last_obj, last_retry = phase, obj, retry
                    phase, obj, retry = held_phase, held_obj, held_retry
                else:
                    last_action, last_phase, last_obj, last_retry = dict(action), phase, obj, retry

            grip_xy = state.gripper_pose()[0][:2]
            reach_m = float(np.linalg.norm(grip_xy - base_xy))
            executed, train_mask = perturber.apply(tick, phase, obj, retry, action, reach_m)
            sent = follower.send_action(executed)
            poses = [state.body_pose(n) for n in items]
            writer.add(
                t=sim_t,
                sim_state=sim_state.copy(),
                state=np.array([joints[f"{j}.pos"] for j in JOINT_NAMES]),
                action_label=np.array([action[f"{j}.pos"] for j in JOINT_NAMES]),
                action_executed=np.array([sent[f"{j}.pos"] for j in JOINT_NAMES]),
                phase=phase,
                obj=obj,
                retry=retry,
                gripper=gripper,
                item_pos=np.stack([p for p, _ in poses]),
                item_quat=np.stack([q for _, q in poses]),
                in_box=np.array(
                    [box is not None and n in objects and in_container(state, n, box, catalog) for n in items]
                ),
                in_gripper=np.array([n in objects and state.held_between_jaws(n) for n in items]),
                train_mask=train_mask,
            )
            follower.step()
            if perturber.world_hook is not None and perturber.world_hook.maybe_apply(follower, state, sim_t):
                events.append((tick, obj or "world", f"world change ({type(perturber.world_hook).__name__})"))
            # Score on teacher time, so stepwise holds do not eat the episode time limit.
            result = scorer.score(state, teacher_t)
            if result.done:
                break
    finally:
        follower.close()

    cameras = list(scene_cfg.cameras)
    fps = int(scene_cfg.control.rate_hz)
    summary = {
        "seed": seed,
        "task": task,
        "mode": mode,
        "instruction": episode.instruction,
        "targets": list(episode.targets),
        "objects": objects,
        "success": bool(result.success),
        "duration_s": round(final_t, 2),
        "held_s": round(held_s, 2),
        "frames": writer.frame_count,
        "skipped": dict(teacher.skipped),
        "perturbation": perturber.summary(),
    }
    if not result.success:
        return summary

    writer.close(summary, events)
    if render:
        viewer = SimFollower(scene_cfg, items=episode.items, catalog=catalog)
        try:
            render_run(run_dir, viewer, cameras, fps)
        finally:
            viewer.close()
    return summary


def collect_raw_cli(argv: list[str] | None = None) -> int:
    """CLI implementation for ``collect-raw``."""
    args = _build_parser().parse_args(argv)
    configure_gl(args.gl)

    from robot_agent.sim.config import load_scene_config, repo_root
    from robot_agent.sim.objects import load_catalog
    from robot_agent.viz.figures import _git_info

    scene_cfg = load_scene_config(args.config)
    catalog = load_catalog(args.catalog)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    git_commit, git_dirty = _git_info(repo_root())

    runs: list[dict[str, Any]] = []
    for seed in range(args.seed_start, args.seed_start + args.n):
        run_dir = out / f"{args.task}_{args.mode}_seed{seed:05d}"
        summary = _record_run(
            seed=seed,
            task=args.task,
            mode=args.mode,
            perturb=args.perturb,
            hold_s=args.hold_s,
            scene_cfg=scene_cfg,
            catalog=catalog,
            max_seconds=args.max_seconds,
            run_dir=run_dir,
            render=not args.no_render,
            wide_gripper=bool(args.wide_gripper),
        )
        summary["run_dir"] = run_dir.name if summary["success"] else None
        runs.append(summary)
        status = "kept" if summary["success"] else "dropped (teacher failed)"
        pert = summary["perturbation"]
        print(
            f"seed={seed} {status} frames={summary['frames']} t={summary['duration_s']}s "
            f"held={summary['held_s']}s perturb={pert['kind']} masked={pert['masked_ticks']}",
            flush=True,
        )

    manifest = {
        "created_utc": datetime.now(UTC).isoformat(),
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "task": args.task,
        "mode": args.mode,
        "runs": runs,
        "kept": sum(1 for r in runs if r["success"]),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Kept {manifest['kept']}/{len(runs)} runs in {out}", flush=True)
    return 0 if manifest["kept"] > 0 else 1


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for ``collect-raw``."""
    raise SystemExit(collect_raw_cli(argv))


if __name__ == "__main__":
    sys.exit(collect_raw_cli())
