"""The seven data checks that must pass before training.

1. Label audit by eye: ``audit-labels`` draws labels on sampled frames (not automated here).
2. Counts: frames per copy, per step template and per object.
3. Hold check: copy-C episodes (stepwise runs) end in a real hold (no action change).
4. Perturbation check: labels differ from executed actions inside the window, and the
   arm is back near the teacher's path within 1 s after release.
5. Mask check: no masked frame appears in any planned episode.
6. Split check: every run's seed belongs to the declared split's seed range.
7. Replay check: replaying the clean labels of an unperturbed run from its start state
   still completes the task (all targets in the box). Exact positions are not required:
   labels are stored as float32, and contact physics amplifies 1e-7 differences, so the
   position error is reported for information only.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np

from robot_agent.data.export_plan import TrainingEpisode
from robot_agent.data.instructions import object_label
from robot_agent.data.perturb import PerturbConfig
from robot_agent.data.raw_record import RawRun

SPLITS = {"train": (1000, 1999), "val": (500, 539), "test": (100, 149)}


def _template(step: str | None, objects: list[str]) -> str:
    if step is None:
        return "(task only)"
    out = step
    for name in sorted(objects, key=len, reverse=True):
        out = out.replace(object_label(name), "{obj}")
    return out


def check_counts(runs: list[RawRun], episodes: list[TrainingEpisode]) -> dict[str, Any]:
    by_dir = {r.run_dir: r for r in runs}
    per_copy: Counter[str] = Counter()
    per_template: Counter[str] = Counter()
    per_object: Counter[str] = Counter()
    for ep in episodes:
        run = by_dir[ep.run_dir]
        per_copy[ep.copy] += ep.length
        per_template[f"{ep.copy}: {_template(ep.step, run.items)}"] += ep.length
        for name in run.items:
            if ep.step is not None and object_label(name) in ep.step:
                per_object[name] += ep.length
    total = sum(per_copy.values()) or 1
    return {
        "frames_per_copy": dict(per_copy),
        "share_per_copy": {k: round(v / total, 3) for k, v in per_copy.items()},
        "frames_per_template": dict(sorted(per_template.items())),
        "frames_per_object": dict(sorted(per_object.items())),
        "episodes": len(episodes),
    }


def check_holds(runs: list[RawRun], episodes: list[TrainingEpisode], hold_frames: int = 30) -> dict[str, Any]:
    by_dir = {r.run_dir: r for r in runs}
    bad: list[str] = []
    checked = 0
    last_frame = {r.run_dir: len(r.frames["t"]) - 1 for r in runs}
    for ep in episodes:
        # The final step of a run has nothing after it, so it needs no hold.
        if ep.copy != "C" or ep.end == last_frame[ep.run_dir]:
            continue
        checked += 1
        a = by_dir[ep.run_dir].frames["action_label"][max(ep.start, ep.end - hold_frames + 1) : ep.end + 1]
        if len(a) < 2 or float(np.abs(np.diff(a, axis=0)).max()) > 1e-6:
            bad.append(f"seed {ep.seed} frames {ep.start}-{ep.end} ({ep.step})")
    return {"checked": checked, "passed": checked - len(bad), "failures": bad[:20]}


def check_perturbations(runs: list[RawRun], return_s: float = 1.0, margin_deg: float = 0.5) -> dict[str, Any]:
    """Labels differ inside the window, and 1 s after release the arm's error to the label is
    back within its normal tracking lag (95th percentile of unperturbed frames, plus a margin)."""
    cfg = PerturbConfig()
    out: list[dict[str, Any]] = []
    for run in runs:
        p = run.meta.get("perturbation") or {}
        kind = p.get("kind", "none")
        if kind in ("none", "world"):
            continue
        f = run.frames
        fps = float(run.meta.get("fps", 30))
        ramp, hold = round(cfg.ramp_s * fps), round(cfg.hold_s * fps)
        diff = np.abs(f["action_label"][:, :5] - f["action_executed"][:, :5]).max(axis=1)
        differing = int((diff > 1e-6).sum())
        returned: bool | None = None
        if p.get("end_tick") is not None:
            end = int(p["end_tick"])  # the tick the perturbation level returned to zero
        elif kind in ("push", "descend_push", "wrist") and p.get("start_tick") is not None:
            end = int(p["start_tick"]) + 2 * ramp + hold
        elif kind == "miss" and p.get("release_tick") is not None:
            end = int(p["release_tick"]) + ramp
        else:
            end = None
        lag = np.abs(f["state"][:, :5] - f["action_label"][:, :5]).max(axis=1)
        normal = lag[diff <= 1e-6]
        tol = (float(np.percentile(normal, 95)) if normal.size else 2.0) + margin_deg
        if end is not None:
            t = min(len(diff) - 1, end + round(return_s * fps))
            err = float(lag[t])
            returned = err <= tol
        else:
            err = None
        out.append(
            {"seed": run.meta["seed"], "kind": kind, "frames_label_differs": differing,
             "joint_error_1s_after_deg": None if err is None else round(err, 2),
             "normal_lag_tol_deg": round(tol, 2), "returned": returned}
        )
    ok = all(o["frames_label_differs"] > 0 and o["returned"] is not False for o in out)
    return {"runs": out, "passed": ok}


def check_masks(runs: list[RawRun], episodes: list[TrainingEpisode]) -> dict[str, Any]:
    by_dir = {r.run_dir: r for r in runs}
    leaked = 0
    for ep in episodes:
        m = by_dir[ep.run_dir].frames["train_mask"][ep.start : ep.end + 1]
        leaked += int((~m.astype(bool)).sum())
    masked_total = int(sum((~r.frames["train_mask"].astype(bool)).sum() for r in runs))
    return {"masked_frames_in_runs": masked_total, "masked_frames_in_episodes": leaked, "passed": leaked == 0}


def check_split(runs: list[RawRun], split: str) -> dict[str, Any]:
    lo, hi = SPLITS[split]
    bad = [int(r.meta["seed"]) for r in runs if not lo <= int(r.meta["seed"]) <= hi]
    return {"split": split, "range": [lo, hi], "out_of_range_seeds": bad, "passed": not bad}


def check_replay(runs: list[RawRun], scene_cfg: Any, catalog: Any) -> dict[str, Any]:
    """Replay clean labels of unperturbed continuous runs; the task must still be completed."""
    import mujoco

    from robot_agent.data.raw_record import SIM_STATE_SPEC
    from robot_agent.sim.follower import SimFollower
    from robot_agent.sim.state import PrivilegedState
    from robot_agent.sim.units import JOINT_NAMES
    from robot_agent.tasks import packing
    from robot_agent.tasks.rules import in_container

    class _NoRender:
        def render(self, data: Any, camera: str) -> None:
            raise RuntimeError("replay check must not render")

    results: list[dict[str, Any]] = []
    for run in runs:
        p = run.meta.get("perturbation") or {}
        if run.meta.get("mode") != "continuous" or p.get("kind", "none") != "none":
            continue
        ep = packing.generate(int(run.meta["seed"]), catalog=catalog)
        fol = SimFollower(scene_cfg, items=ep.items, catalog=catalog, renderer_override=_NoRender())
        try:
            f = run.frames
            mujoco.mj_setState(fol.model, fol.data, f["sim_state"][0], SIM_STATE_SPEC)
            mujoco.mj_forward(fol.model, fol.data)
            items = run.items
            ids = [fol.model.body(n).id for n in items]
            worst = 0.0
            for i in range(len(f["t"])):
                if i > 0:
                    pos = np.stack([fol.data.xpos[b] for b in ids])
                    worst = max(worst, float(np.abs(pos - f["item_pos"][i]).max()))
                fol.send_action({f"{j}.pos": float(v) for j, v in zip(JOINT_NAMES, f["action_label"][i], strict=True)})
                fol.step()
            box = next((n for n in items if catalog.is_container(n)), None)
            st = PrivilegedState(fol.model, fol.data)
            packed = box is not None and all(in_container(st, t, box, catalog) for t in run.meta["targets"])
        finally:
            fol.close()
        results.append(
            {"seed": run.meta["seed"], "targets_packed": packed, "max_object_error_m": round(worst, 4), "passed": packed}
        )
    return {"runs": results, "passed": all(r["passed"] for r in results)}
