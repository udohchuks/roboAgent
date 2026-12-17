"""Export raw teacher records to a LeRobot training dataset (``export-dataset``).

Steps:

1. Load every raw run under the given folders.
2. Plan training episodes (copies A, B, C; see ``robot_agent.data.export_plan``).
3. Run the data checks and write ``checks.json``. The export stops if a check fails.
4. Write a LeRobot v3 dataset: ``observation.state`` and ``action`` (the teacher's clean
   label), both camera videos, and the prompt as the per-frame task string.

Example::

    uv run export-dataset outputs/raw/batch1 --split train --out outputs/datasets/batch1
    uv run export-dataset outputs/raw/batch1 --split train --out outputs/datasets/batch1 --plan-only
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np

from robot_agent.data.video_frames import read_frames
from robot_agent.ral.interact_token import STATE_WITH_INTERACT_NAMES
from robot_agent.sim.units import JOINT_NAMES


def _find_runs(folders: list[Path]) -> list[Path]:
    runs: list[Path] = []
    for folder in folders:
        if (folder / "frames.npz").exists():
            runs.append(folder)
        else:
            runs.extend(sorted(p.parent for p in folder.rglob("frames.npz")))
    return runs


class _NoRender:
    """Renderer stand-in for kinematics-only InteractToken projection during export."""

    def render(self, data: Any, camera: str) -> None:
        raise RuntimeError("Export token projection must not render cameras")


def _trim_trailing_hold(
    action: np.ndarray,
    start: int,
    end: int,
    *,
    max_hold_frames: int,
    tol: float = 0.05,
) -> int:
    """Trim redundant static hold tails at the end of a step episode down to ``max_hold_frames``."""
    if max_hold_frames <= 0 or end - start + 1 <= max_hold_frames + 2:
        return end
    hold_count = 0
    for i in range(end, start, -1):
        if float(np.max(np.abs(action[i] - action[i - 1]))) <= tol:
            hold_count += 1
        else:
            break
    if hold_count > max_hold_frames:
        return end - (hold_count - max_hold_frames)
    return end


def _features(size: tuple[int, int], *, interact_token: bool = False) -> dict[str, dict[str, Any]]:
    w, h = size
    state_names = list(STATE_WITH_INTERACT_NAMES) if interact_token else list(JOINT_NAMES)
    action_names = list(JOINT_NAMES)
    return {
        "observation.state": {"dtype": "float32", "shape": (len(state_names),), "names": state_names},
        "action": {"dtype": "float32", "shape": (len(action_names),), "names": action_names},
        "observation.images.scene": {"dtype": "video", "shape": (h, w, 3), "names": ["height", "width", "channels"]},
        "observation.images.wrist": {"dtype": "video", "shape": (h, w, 3), "names": ["height", "width", "channels"]},
    }


def export_cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export raw teacher records to a LeRobot dataset.")
    parser.add_argument("raw", type=Path, nargs="+", help="Raw run folders or folders containing them.")
    parser.add_argument("--out", type=Path, required=True, help="Output folder.")
    parser.add_argument("--split", choices=("train", "val", "test"), default="train")
    parser.add_argument("--repo-id", default="local/so101_order_packing_steps")
    parser.add_argument("--plan-only", action="store_true", help="Plan and check, do not write the dataset.")
    parser.add_argument(
        "--vcodec",
        default="libsvtav1",
        help="Video codec for the dataset (LeRobot default libsvtav1; h264 encodes much faster).",
    )
    parser.add_argument("--preset", default=None, help="Codec speed preset (e.g. 'veryfast' for h264).")
    parser.add_argument(
        "--streaming",
        action="store_true",
        help="Encode while frames are added instead of writing PNGs first (faster).",
    )
    parser.add_argument("--encoder-threads", type=int, default=None)
    parser.add_argument("--chunk-frames", type=int, default=150, help="Frames decoded at once (bounds memory).")
    parser.add_argument("--video-mb", type=int, default=5, help="Target MP4 chunk size in MB (larger = fewer muxes).")
    parser.add_argument("--cache-run-video", action="store_true", help="Decode each run's MP4 once in memory (much faster when a run has many episodes).")
    parser.add_argument("--skip-replay", action="store_true", help="Skip the (slow) replay check.")
    parser.add_argument("--skip-perturb-check", action="store_true", help="Do not fail export on perturbation lag check.")
    parser.add_argument("--min-frames", type=int, default=8)
    parser.add_argument(
        "--interact-token",
        action="store_true",
        help="Append 8-float slim InteractToken (scene_uv, grasp_axis, clearance, wrist_uv) to observation.state.",
    )
    parser.add_argument(
        "--copies",
        default="A,B,C",
        help="Comma-separated copy letters to include (e.g. 'C,D' for action steps across stepwise + continuous runs).",
    )
    parser.add_argument(
        "--max-hold-frames",
        type=int,
        default=0,
        help="Trim static trailing hold frames per episode to at most N frames (0 keeps all).",
    )
    parser.add_argument("--token-seed", type=int, default=42, help="RNG seed for InteractToken noise/dropout.")
    args = parser.parse_args(argv)

    from robot_agent.data import checks
    from robot_agent.data.export_plan import TrainingEpisode, plan_run
    from robot_agent.data.instructions import load_menu
    from robot_agent.data.raw_record import load_raw_run
    from robot_agent.sim.config import load_scene_config
    from robot_agent.sim.objects import load_catalog

    allowed_copies = {c.strip().upper() for c in str(args.copies).split(",") if c.strip()}
    menu = load_menu()
    run_dirs = _find_runs(args.raw)
    runs = [load_raw_run(d) for d in run_dirs]
    if not runs:
        print("No raw runs found.", file=sys.stderr)
        return 1
    inc_cont_act = "D" in allowed_copies
    episodes = [
        ep
        for run in runs
        for ep in plan_run(run, menu, args.min_frames, include_continuous_actions=inc_cont_act)
        if ep.copy in allowed_copies
    ]
    if args.max_hold_frames > 0:
        by_dir_plan = {r.run_dir: r for r in runs}
        trimmed: list[TrainingEpisode] = []
        for ep in episodes:
            act = by_dir_plan[ep.run_dir].frames["action_label"]
            new_end = _trim_trailing_hold(act, ep.start, ep.end, max_hold_frames=args.max_hold_frames)
            if new_end - ep.start + 1 >= args.min_frames:
                trimmed.append(
                    TrainingEpisode(
                        copy=ep.copy,
                        run_dir=ep.run_dir,
                        seed=ep.seed,
                        mode=ep.mode,
                        start=ep.start,
                        end=new_end,
                        prompt=ep.prompt,
                        step=ep.step,
                    )
                )
        episodes = trimmed

    report: dict[str, Any] = {
        "runs": len(runs),
        "counts": checks.check_counts(runs, episodes),
        "holds": checks.check_holds(runs, episodes),
        "perturbations": checks.check_perturbations(runs),
        "masks": checks.check_masks(runs, episodes),
        "split": checks.check_split(runs, args.split),
    }
    if not args.skip_replay:
        report["replay"] = checks.check_replay(runs, load_scene_config(), load_catalog())
    check_names = ("masks", "split", "replay") if args.skip_perturb_check else ("perturbations", "masks", "split", "replay")
    failed = [name for name in check_names if report.get(name, {}).get("passed") is False]
    if report["holds"]["checked"] != report["holds"]["passed"] and args.max_hold_frames <= 0:
        failed.append("holds")
    report["failed_checks"] = failed
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "checks.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    plan = [
        {"copy": e.copy, "seed": e.seed, "mode": e.mode, "start": e.start, "end": e.end, "prompt": e.prompt}
        for e in episodes
    ]
    (args.out / "plan.json").write_text(json.dumps(plan, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("runs", "failed_checks")}), flush=True)
    print(json.dumps(report["counts"]["share_per_copy"]), flush=True)
    if failed:
        print(f"Checks failed: {failed}. See {args.out / 'checks.json'}", file=sys.stderr)
        return 1
    if args.plan_only:
        return 0

    try:
        from lerobot.configs.video import RGBEncoderConfig
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
    except ImportError:
        print("LeRobot is not installed. Install the 'vla' extra.", file=sys.stderr)
        return 1

    # Every run must be rendered, at one fps, with both cameras, before any encoding starts.
    cams = ("scene", "wrist")
    problems: list[str] = []
    for r in runs:
        if not r.meta.get("cameras"):
            problems.append(f"{r.run_dir.name}: not rendered (no cameras in meta)")
        problems += [f"{r.run_dir.name}: missing {c}.mp4" for c in cams if not (r.run_dir / f"{c}.mp4").exists()]
    fps_values = {int(r.meta.get("fps", 0)) for r in runs}
    if len(fps_values) != 1:
        problems.append(f"runs have different fps: {sorted(fps_values)}")
    if problems:
        print("Cannot export:", *problems, sep="\n  ", file=sys.stderr)
        return 1
    fps = fps_values.pop()
    scene_cfg = load_scene_config()
    size = tuple(scene_cfg.cameras["scene"].size)
    if tuple(scene_cfg.cameras["wrist"].size) != size:
        print("Scene and wrist cameras must have the same size for export.", file=sys.stderr)
        return 1
    ds_root = args.out / "dataset"
    if ds_root.exists():
        shutil.rmtree(ds_root)
    dataset = LeRobotDataset.create(
        repo_id=args.repo_id,
        root=ds_root,
        fps=fps,
        robot_type="so101_follower",
        features=_features(size, interact_token=bool(args.interact_token)),
        use_videos=True,
        rgb_encoder=RGBEncoderConfig(vcodec=args.vcodec, preset=args.preset),
        streaming_encoding=args.streaming,
        encoder_threads=args.encoder_threads,
        video_files_size_in_mb=args.video_mb,
        metadata_buffer_size=200,
    )
    by_dir = {r.run_dir: r for r in runs}
    tokens_by_dir: dict[Path, np.ndarray] = {}
    if args.interact_token:
        from robot_agent.ral.interact_token import (
            TokenNoiseConfig,
            compute_training_interact_tokens,
        )
        from robot_agent.sim.follower import SimFollower
        from robot_agent.tasks import packing

        catalog = load_catalog()
        scene_cam_name = scene_cfg.cameras["scene"].name_in_model or "scene"
        wrist_cam_name = scene_cfg.cameras["wrist"].name_in_model or "wrist_cam"
        tok_rng = np.random.default_rng(int(args.token_seed))
        for r in runs:
            ep_spec = packing.generate(int(r.meta["seed"]), catalog=catalog)
            follower = SimFollower(scene_cfg, items=ep_spec.items, catalog=catalog, renderer_override=_NoRender())
            try:
                tokens_by_dir[r.run_dir] = compute_training_interact_tokens(
                    r,
                    follower.model,
                    follower.data,
                    catalog,
                    scene_cam=scene_cam_name,
                    wrist_cam=wrist_cam_name,
                    image_size=size,
                    noise_cfg=TokenNoiseConfig(),
                    rng=tok_rng,
                )
            finally:
                follower.close()
        print(f"Computed slim InteractTokens for {len(tokens_by_dir)} raw runs.", flush=True)
    cached_dir: Path | None = None
    cached_scene: np.ndarray | None = None
    cached_wrist: np.ndarray | None = None

    def _decode_full_mp4(mp4_path: Path) -> np.ndarray:
        import av

        frames_out: list[np.ndarray] = []
        with av.open(str(mp4_path)) as container:
            for fr in container.decode(video=0):
                frames_out.append(fr.to_ndarray(format="rgb24"))
        return np.stack(frames_out, axis=0)

    for k, ep in enumerate(episodes):
        run = by_dir[ep.run_dir]
        raw_state = run.frames["state"]
        if args.interact_token:
            tok_arr = tokens_by_dir[ep.run_dir]
            state = np.concatenate([raw_state.astype(np.float32), tok_arr.astype(np.float32)], axis=1)
        else:
            state = raw_state
        action = run.frames["action_label"]
        if args.cache_run_video:
            if cached_dir != ep.run_dir:
                cached_scene = _decode_full_mp4(run.run_dir / "scene.mp4")
                cached_wrist = _decode_full_mp4(run.run_dir / "wrist.mp4")
                cached_dir = ep.run_dir
            assert cached_scene is not None and cached_wrist is not None
            for i in range(ep.start, ep.end + 1):
                dataset.add_frame(
                    {
                        "observation.state": state[i].astype(np.float32),
                        "action": action[i].astype(np.float32),
                        "observation.images.scene": cached_scene[i],
                        "observation.images.wrist": cached_wrist[i],
                        "task": ep.prompt,
                    }
                )
        else:
            # Decode in chunks so a long episode never holds all its frames in memory at once.
            for c0 in range(ep.start, ep.end + 1, args.chunk_frames):
                n = min(args.chunk_frames, ep.end + 1 - c0)
                scene = read_frames(run.run_dir / "scene.mp4", c0, n, size, fps)
                wrist = read_frames(run.run_dir / "wrist.mp4", c0, n, size, fps)
                for j in range(n):
                    i = c0 + j
                    dataset.add_frame(
                        {
                            "observation.state": state[i].astype(np.float32),
                            "action": action[i].astype(np.float32),
                            "observation.images.scene": scene[j],
                            "observation.images.wrist": wrist[j],
                            "task": ep.prompt,
                        }
                    )
                del scene, wrist
        dataset.save_episode()
        if (k + 1) % 50 == 0 or k == 0 or (k + 1) == len(episodes):
            print(f"[{k + 1}/{len(episodes)}] copy {ep.copy} seed {ep.seed} {ep.length} frames: {ep.prompt}", flush=True)
    if hasattr(dataset, "finalize"):
        dataset.finalize()
    print(f"Wrote {len(episodes)} episodes to {ds_root}", flush=True)
    return 0


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for ``export-dataset``."""
    raise SystemExit(export_cli(argv))


if __name__ == "__main__":
    sys.exit(export_cli())
