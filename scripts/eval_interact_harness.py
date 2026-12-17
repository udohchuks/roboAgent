"""Zero-privilege fixed-harness evaluation for InteractToken SmolVLA (alpha=0.0, zero IK/DA3)."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from robot_agent.leaders.smolvla import SmolVLAConfig, SmolVLALeader
from robot_agent.ral import (
    HarnessConfig,
    InteractTokenHarness,
    Molmo2ERReasoner,
    SimHAL,
)
from robot_agent.sim.config import load_scene_config
from robot_agent.sim.follower import SimFollower
from robot_agent.sim.objects import load_catalog
from robot_agent.sim.state import PrivilegedState
from robot_agent.tasks.packing import PackingScorer, generate, load_packing_config


def _save_mp4(frames: list[np.ndarray], out_mp4: Path, fps: float = 30.0) -> None:
    if not frames:
        return
    h, w = frames[0].shape[:2]
    raw_mp4 = out_mp4.with_name(out_mp4.stem + "_raw.mp4")
    vw = cv2.VideoWriter(str(raw_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for fr in frames:
        vw.write(fr)
    vw.release()
    res = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(raw_mp4),
            "-vcodec",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "23",
            str(out_mp4),
        ],
        check=False,
    )
    if res.returncode == 0 and out_mp4.exists() and out_mp4.stat().st_size > 0 and raw_mp4.exists():
        raw_mp4.unlink()


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate fixed InteractToken harness (100% SmolVLA motion).")
    ap.add_argument("--seeds", type=str, default="10000,10001,10002")
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--smolvla", type=str, required=True, help="Path or HF ID for InteractToken SmolVLA.")
    ap.add_argument("--molmo", type=str, default="allenai/Molmo2-ER")
    ap.add_argument("--n-action-steps", type=int, default=10)
    ap.add_argument("--no-wrist-grid", action="store_true", help="Disable wrist camera pointing refinement.")
    ap.add_argument("--no-fovea", action="store_true", help="Ablation: disable camera3 fovea (run 2-cam scene+wrist only).")
    ap.add_argument("--no-adaptive-harness", action="store_true", help="Ablation: disable AAC, pre-descent gate, retry deferral, and carry blend.")
    ap.add_argument("--video-seeds", type=str, default="", help="Comma-separated seeds to save MP4s for (empty = all unless --no-video).")
    ap.add_argument("--no-video", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    scene_cfg, catalog, pack_cfg = load_scene_config(), load_catalog(), load_packing_config()
    dt = 1.0 / float(scene_cfg.control.rate_hz)
    reasoner = Molmo2ERReasoner(model_id=args.molmo)
    smart = not bool(args.no_adaptive_harness)
    harness_cfg = HarnessConfig(
        use_wrist_grid_pointer=not args.no_wrist_grid,
        adaptive_chunk_horizon=smart,
        pre_descent_wrist_gate=smart,
        diversify_retry_axis=smart,
        carry_boundary_blend_ticks=(4 if smart else 0),
    )

    obs_cache: dict[str, Any] = {}
    vla = SmolVLALeader(
        lambda: obs_cache,
        "",
        cfg=SmolVLAConfig(
            model_id=args.smolvla,
            n_action_steps=args.n_action_steps,
            max_joint_step_deg=0.0,
            use_fovea=(False if args.no_fovea else None),
        ),
    )

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    video_set = {int(s.strip()) for s in args.video_seeds.split(",") if s.strip()} if args.video_seeds.strip() else None
    reports: list[dict[str, Any]] = []

    for sd in seeds:
        ep = generate(sd, catalog=catalog, task_cfg=pack_cfg)
        follower = SimFollower(scene_cfg, items=ep.items, catalog=catalog)
        follower.reset()
        # PrivilegedState is strictly for offline scoring, never read by the harness.
        pstate = PrivilegedState(follower.model, follower.data)
        scorer = PackingScorer(ep, catalog=catalog, hold_s=pack_cfg.hold_s)
        hal = SimHAL(
            follower,
            scene_cam=scene_cfg.cameras["scene"].name_in_model or "scene",
            wrist_cam=scene_cfg.cameras["wrist"].name_in_model or "wrist_cam",
        )
        rec_video = (not args.no_video) and (video_set is None or sd in video_set)
        harness = InteractTokenHarness(
            hal,
            vla,
            reasoner,
            cfg=harness_cfg,
            dt=dt,
            record_frames=rec_video,
            obs_cache=obs_cache,
        )
        n_targets = len(ep.targets)
        latest_score: list[Any] = [scorer.score(pstate, 0.0)]

        def _tick_score(t_now: float, _scorer=scorer, _pstate=pstate, _box=latest_score) -> None:
            _box[0] = _scorer.score(_pstate, t_now)

        def _hud(t_now: float, _box=latest_score, _n=n_targets) -> str:
            del t_now
            sc_cur = _box[0]
            return f"OK={sc_cur.items_correct}/{_n} WRONG={sc_cur.wrong_items} BOX_MOVED={sc_cur.box_moved}"

        res = harness.run_episode(ep.instruction, on_step=_tick_score, status_fn=_hud)
        sc = scorer.score(pstate, res.sim_time_s)
        if rec_video and res.frames:
            _save_mp4(res.frames, out_dir / f"seed_{sd}.mp4", fps=float(scene_cfg.control.rate_hz))

        rep = {
            "seed": sd,
            "instruction": ep.instruction,
            "success": sc.success,
            "correct": sc.items_correct,
            "total": n_targets,
            "wrong": sc.wrong_items,
            "box_moved": sc.box_moved,
            "grasp_passes": res.grasp_passes,
            "grasp_attempts": res.grasp_attempts,
            "transit_aborts": res.transit_aborts,
            "mean_alpha": 0.0,
            "sim_time_s": res.sim_time_s,
            "trace": res.trace,
        }
        (out_dir / f"seed_{sd}.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(
            f"INTERACT SEED={sd} | alpha=0.00 | correct={sc.items_correct}/{n_targets} "
            f"wrong={sc.wrong_items} box_moved={sc.box_moved} | grasps={res.grasp_passes}/{res.grasp_attempts}",
            flush=True,
        )
        reports.append(rep)
        follower.close()

    tot_ok = sum(r["correct"] for r in reports)
    tot_n = sum(r["total"] for r in reports)
    tot_gp = sum(r["grasp_passes"] for r in reports)
    tot_ga = sum(r["grasp_attempts"] for r in reports)
    summary = {
        "n_seeds": len(reports),
        "mode": "interact_token_fixed_harness",
        "mean_alpha": 0.0,
        "correct": tot_ok,
        "total": tot_n,
        "wrong": sum(r["wrong"] for r in reports),
        "box_moved_seeds": sum(1 for r in reports if r["box_moved"]),
        "grasp_passes": tot_gp,
        "grasp_attempts": tot_ga,
        "grasp_rate": round(tot_gp / max(1, tot_ga), 3),
        "pack_rate": round(tot_ok / max(1, tot_n), 3),
        "per_seed": [{k: v for k, v in r.items() if k != "trace"} for r in reports],
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("INTERACT_SUMMARY:", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
