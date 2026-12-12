"""Zero-privilege OpenRAL-Lite evaluation runner (Molmo2-ER + DA3METRIC-LARGE + SmolVLA)."""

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
    DA3MetricDepth,
    Molmo2ERReasoner,
    OpenRALLiteRuntime,
    SimHAL,
    SteerConfig,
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
    ap = argparse.ArgumentParser(description="OpenRAL-Lite zero-privilege SO-101 benchmark.")
    ap.add_argument("--seeds", type=str, default="10000,10001,10002")
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--smolvla", type=str, required=True, help="Path or HF ID for SmolVLA policy.")
    ap.add_argument("--molmo", type=str, default="allenai/Molmo2-ER")
    ap.add_argument("--da3", type=str, default="depth-anything/DA3METRIC-LARGE")
    ap.add_argument("--no-steer", action="store_true", help="Disable residual IK steering (pure SmolVLA).")
    ap.add_argument("--far-alpha", type=float, default=0.72)
    ap.add_argument("--near-alpha", type=float, default=0.35)
    ap.add_argument("--max-residual-deg", type=float, default=10.0)
    ap.add_argument("--n-action-steps", type=int, default=10)
    ap.add_argument("--no-video", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    scene_cfg, catalog, pack_cfg = load_scene_config(), load_catalog(), load_packing_config()
    dt = 1.0 / float(scene_cfg.control.rate_hz)
    reasoner = Molmo2ERReasoner(model_id=args.molmo)
    depth = DA3MetricDepth(model_id=args.da3)
    steer_cfg = SteerConfig(
        enabled=not args.no_steer,
        far_alpha=args.far_alpha,
        near_alpha=args.near_alpha,
        max_residual_deg=args.max_residual_deg,
    )

    # Load SmolVLA once across all seeds; cached obs avoids double rendering every tick.
    obs_cache: dict[str, Any] = {}
    vla = SmolVLALeader(
        lambda: obs_cache,
        "",
        cfg=SmolVLAConfig(
            model_id=args.smolvla,
            n_action_steps=args.n_action_steps,
            max_joint_step_deg=0.0,  # SafetyKernel is the single clamp authority
        ),
    )

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    reports: list[dict] = []
    for sd in seeds:
        ep = generate(sd, catalog=catalog, task_cfg=pack_cfg)
        follower = SimFollower(scene_cfg, items=ep.items, catalog=catalog)
        follower.reset()
        # PrivilegedState is strictly used by PackingScorer for offline grading, never control.
        pstate = PrivilegedState(follower.model, follower.data)
        scorer = PackingScorer(ep, catalog=catalog, hold_s=pack_cfg.hold_s)
        hal = SimHAL(
            follower,
            scene_cam=scene_cfg.cameras["scene"].name_in_model or "scene",
            wrist_cam=scene_cfg.cameras["wrist"].name_in_model or "wrist_cam",
        )
        runtime = OpenRALLiteRuntime(
            hal,
            vla,
            reasoner,
            depth,
            steer_cfg=steer_cfg,
            dt=dt,
            record_frames=not args.no_video,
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

        res = runtime.run_episode(ep.instruction, on_step=_tick_score, status_fn=_hud)
        sc = scorer.score(pstate, res.sim_time_s)
        if not args.no_video and res.frames:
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
            "mean_alpha": res.mean_alpha,
            "sim_time_s": res.sim_time_s,
            "trace": res.trace,
        }
        (out_dir / f"seed_{sd}.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(
            f"RAL SEED={sd} | mean_alpha={rep['mean_alpha']} | correct={sc.items_correct}/{n_targets} "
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
        "steer_enabled": steer_cfg.enabled,
        "mean_alpha": round(float(np.mean([r["mean_alpha"] for r in reports])), 3) if reports else 0.0,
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
    print("RAL_SUMMARY:", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
