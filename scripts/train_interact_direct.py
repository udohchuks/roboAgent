"""Fast zero-re-encode trainer for slim InteractToken SmolVLA directly from raw teacher runs.

Eliminates multi-hour LeRobot MP4 re-encoding by:
1. Precomputing clean 8-float InteractToken coordinates across all raw runs in parallel
   (kinematics-only MuJoCo forward passes, ~15s for 319 runs).
2. Streaming shuffled pools of already-encoded raw ``scene.mp4`` / ``wrist.mp4`` runs into
   host RAM (parallel PyAV decode at ~900 fps) so GPU utilization stays near 100%.
3. Injecting fresh realistic perception noise and 40% wrist dropout dynamically on every
   training batch, and saving a 100% standard HuggingFace/LeRobot ``SmolVLAPolicy``
   checkpoint + preprocessor/postprocessor loadable directly by ``SmolVLALeader``.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import pickle
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import av
import cv2
import numpy as np
import torch
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

from robot_agent.data.export_plan import plan_run
from robot_agent.data.instructions import load_menu
from robot_agent.data.raw_record import load_raw_run
from robot_agent.ral.interact_token import (
    INTERACT_DIM,
    TokenNoiseConfig,
    compute_training_interact_tokens,
)
from robot_agent.sim.config import load_scene_config
from robot_agent.sim.follower import SimFollower
from robot_agent.sim.objects import load_catalog
from robot_agent.tasks import packing
from robot_agent.tools.export_dataset import _NoRender, _trim_trailing_hold


def _find_valid_runs(raw_root: Path) -> list[Path]:
    valid: list[Path] = []
    for p in sorted(raw_root.rglob("frames.npz")):
        d = p.parent
        meta_p = d / "meta.json"
        if not meta_p.exists():
            continue
        m = json.loads(meta_p.read_text(encoding="utf-8"))
        if (
            m.get("cameras")
            and int(m.get("fps", 0)) == 30
            and (d / "scene.mp4").exists()
            and (d / "wrist.mp4").exists()
        ):
            valid.append(d)
    return valid


def _precompute_one_run(args_tuple: tuple[str, list[str], int]) -> dict[str, Any]:
    """Worker function: compute clean (noise-free) InteractTokens and episode slices for one run."""
    run_dir_str, allowed_copies, max_hold_frames = args_tuple
    run_dir = Path(run_dir_str)
    run = load_raw_run(run_dir)
    menu = load_menu()
    scene_cfg = load_scene_config()
    catalog = load_catalog()
    size = tuple(scene_cfg.cameras["scene"].size)

    ep_spec = packing.generate(int(run.meta["seed"]), catalog=catalog)
    follower = SimFollower(scene_cfg, items=ep_spec.items, catalog=catalog, renderer_override=_NoRender())
    try:
        clean_tokens = compute_training_interact_tokens(
            run,
            follower.model,
            follower.data,
            catalog,
            scene_cam=scene_cfg.cameras["scene"].name_in_model or "scene",
            wrist_cam=scene_cfg.cameras["wrist"].name_in_model or "wrist_cam",
            image_size=size,
            noise_cfg=TokenNoiseConfig(
                scene_bias_px=0.0,
                scene_outlier_prob=0.0,
                scene_outlier_px=0.0,
                scene_frame_jitter_px=0.0,
                axis_bias_deg=0.0,
                wrist_noise_px=0.0,
                wrist_dropout_prob=0.0,
            ),
        )
    finally:
        follower.close()

    action = run.frames["action_label"].astype(np.float32)
    state = run.frames["state"].astype(np.float32)
    episodes_out: list[dict[str, Any]] = []
    for ep in plan_run(run, menu, min_frames=8):
        if ep.copy not in allowed_copies:
            continue
        new_end = _trim_trailing_hold(action, ep.start, ep.end, max_hold_frames=max_hold_frames)
        if new_end - ep.start + 1 >= 8:
            episodes_out.append(
                {
                    "start": int(ep.start),
                    "end": int(new_end),
                    "prompt": str(ep.prompt),
                    "copy": str(ep.copy),
                }
            )
    return {
        "run_dir": str(run_dir),
        "seed": int(run.meta["seed"]),
        "state": state,
        "action": action,
        "tokens": clean_tokens.astype(np.float32),
        "episodes": episodes_out,
    }


def _decode_mp4_rgb(mp4_path: str, *, resize_wh: tuple[int, int] | None = (320, 240)) -> np.ndarray:
    frames: list[np.ndarray] = []
    with av.open(mp4_path) as container:
        for fr in container.decode(video=0):
            arr = fr.to_ndarray(format="rgb24")
            if resize_wh is not None and (arr.shape[1], arr.shape[0]) != resize_wh:
                arr = cv2.resize(arr, resize_wh, interpolation=cv2.INTER_AREA)
            frames.append(arr)
    return np.stack(frames, axis=0)


def _load_run_videos(rec: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    d = Path(rec["run_dir"])
    return _decode_mp4_rgb(str(d / "scene.mp4")), _decode_mp4_rgb(str(d / "wrist.mp4"))


def _apply_dynamic_token_noise(
    clean_tok: np.ndarray,
    rng: np.random.Generator,
    ncfg: TokenNoiseConfig,
    width: float = 640.0,
    height: float = 480.0,
) -> np.ndarray:
    """Apply realistic Molmo2-ER perception noise and 40% wrist dropout on the fly."""
    tok = clean_tok.copy()
    active_scene = (abs(float(tok[0])) > 1e-4) or (abs(float(tok[1])) > 1e-4)
    if active_scene:
        sigma = ncfg.scene_outlier_px if rng.random() < ncfg.scene_outlier_prob else ncfg.scene_bias_px
        if sigma > 0.0:
            du = float(rng.normal(0.0, sigma)) * (2.0 / width)
            dv = float(rng.normal(0.0, sigma)) * (2.0 / height)
            tok[0] = float(np.clip(tok[0] + du, -1.0, 1.0))
            tok[1] = float(np.clip(tok[1] + dv, -1.0, 1.0))
        if ncfg.axis_bias_deg > 0.0 and (abs(float(tok[2])) > 1e-3 or abs(float(tok[3])) > 1e-3):
            theta = 0.5 * math.atan2(float(tok[3]), float(tok[2]))
            theta += math.radians(float(rng.normal(0.0, ncfg.axis_bias_deg)))
            tok[2] = math.cos(2.0 * theta)
            tok[3] = math.sin(2.0 * theta)

    if tok[7] >= 0.5:
        if rng.random() < ncfg.wrist_dropout_prob:
            tok[5] = 0.0
            tok[6] = 0.0
            tok[7] = 0.0
        elif ncfg.wrist_noise_px > 0.0:
            du = float(rng.normal(0.0, ncfg.wrist_noise_px)) * (2.0 / width)
            dv = float(rng.normal(0.0, ncfg.wrist_noise_px)) * (2.0 / height)
            tok[5] = float(np.clip(tok[5] + du, -1.0, 1.0))
            tok[6] = float(np.clip(tok[6] + dv, -1.0, 1.0))
    else:
        tok[5] = 0.0
        tok[6] = 0.0
        tok[7] = 0.0
    return tok


def _compute_dataset_stats(records: list[dict[str, Any]]) -> dict[str, dict[str, torch.Tensor]]:
    """Compute exact joint/action stats + clean unit-scale stats for the 8 InteractToken slots."""
    states = np.concatenate([r["state"] for r in records], axis=0)
    actions = np.concatenate([r["action"] for r in records], axis=0)

    s_mean_6 = states.mean(axis=0).astype(np.float32)
    s_std_6 = np.maximum(states.std(axis=0), 1e-3).astype(np.float32)
    s_min_6 = states.min(axis=0).astype(np.float32)
    s_max_6 = states.max(axis=0).astype(np.float32)

    # Match real dataset std so scene_u (std~0.30), scene_v (std~0.13), and wrist_uv enter
    # state_proj at full unit variance alongside the 6 normalized joints, while keeping 0.0 centered.
    all_tok = np.concatenate([r["tokens"] for r in records], axis=0)
    real_std = np.maximum(all_tok.std(axis=0), 0.10).astype(np.float32)
    tok_mean = np.array([0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.5], dtype=np.float32)
    tok_std = np.array(
        [
            float(real_std[0]),
            float(real_std[1]),
            float(real_std[2]),
            float(real_std[3]),
            0.5,
            float(real_std[5]),
            float(real_std[6]),
            0.5,
        ],
        dtype=np.float32,
    )
    tok_min = np.array([-1.0, -1.0, -1.0, -1.0, 0.0, -1.0, -1.0, 0.0], dtype=np.float32)
    tok_max = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32)

    a_mean = actions.mean(axis=0).astype(np.float32)
    a_std = np.maximum(actions.std(axis=0), 1e-3).astype(np.float32)
    a_min = actions.min(axis=0).astype(np.float32)
    a_max = actions.max(axis=0).astype(np.float32)

    return {
        "observation.state": {
            "mean": torch.from_numpy(np.concatenate([s_mean_6, tok_mean])),
            "std": torch.from_numpy(np.concatenate([s_std_6, tok_std])),
            "min": torch.from_numpy(np.concatenate([s_min_6, tok_min])),
            "max": torch.from_numpy(np.concatenate([s_max_6, tok_max])),
        },
        "action": {
            "mean": torch.from_numpy(a_mean),
            "std": torch.from_numpy(a_std),
            "min": torch.from_numpy(a_min),
            "max": torch.from_numpy(a_max),
        },
    }


def _save_checkpoint(
    policy: SmolVLAPolicy,
    preprocessor: Any,
    postprocessor: Any,
    out_dir: Path,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    policy.save_pretrained(out_dir)
    preprocessor.save_pretrained(out_dir, config_filename="policy_preprocessor.json")
    postprocessor.save_pretrained(out_dir, config_filename="policy_postprocessor.json")


def main() -> None:
    ap = argparse.ArgumentParser(description="Direct zero-re-encode InteractToken SmolVLA trainer.")
    ap.add_argument("--raw-root", type=Path, required=True)
    ap.add_argument("--base-model", type=str, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--copies", type=str, default="B,C")
    ap.add_argument("--max-hold-frames", type=int, default=6)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2, help="Microbatches per optimizer step.")
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--state-proj-lr-mult", type=float, default=20.0, help="LR multiplier for state_proj.")
    ap.add_argument("--scene-dropout-prob", type=float, default=0.20, help="Randomly blank scene RGB to force token obedience.")
    ap.add_argument("--warmup-steps", type=int, default=150)
    ap.add_argument("--pool-runs", type=int, default=20, help="Number of decoded 256x256 raw runs resident in RAM per pool.")
    ap.add_argument("--steps-per-pool", type=int, default=120, help="Gradient steps drawn from each RAM pool.")
    ap.add_argument("--save-freq", type=int, default=2000)
    ap.add_argument("--log-freq", type=int, default=100)
    ap.add_argument("--precompute-workers", type=int, default=8)
    ap.add_argument("--precompute-cache", type=Path, default=None, help="Optional pickle cache for precomputed tokens.")
    ap.add_argument("--freeze-vision", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t_start = time.perf_counter()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    allowed_copies = [c.strip().upper() for c in args.copies.split(",") if c.strip()]

    valid_runs = _find_valid_runs(args.raw_root)
    print(f"Found {len(valid_runs)} valid rendered raw runs under {args.raw_root}", flush=True)
    if not valid_runs:
        raise RuntimeError(f"No valid rendered runs found in {args.raw_root}")

    t0 = time.perf_counter()
    if args.precompute_cache is not None and args.precompute_cache.exists():
        with args.precompute_cache.open("rb") as f:
            records = pickle.load(f)
        print(f"Loaded cached precomputed InteractTokens ({len(records)} runs) from {args.precompute_cache}", flush=True)
    else:
        work = [(str(d), allowed_copies, int(args.max_hold_frames)) for d in valid_runs]
        with ProcessPoolExecutor(max_workers=int(args.precompute_workers)) as pool:
            records = list(pool.map(_precompute_one_run, work))
        records = [r for r in records if r["episodes"]]
        if args.precompute_cache is not None:
            args.precompute_cache.parent.mkdir(parents=True, exist_ok=True)
            with args.precompute_cache.open("wb") as f:
                pickle.dump(records, f, protocol=pickle.HIGHEST_PROTOCOL)
    n_eps = sum(len(r["episodes"]) for r in records)
    n_frames = sum(sum(e["end"] - e["start"] + 1 for e in r["episodes"]) for r in records)
    print(
        f"Ready: {len(records)} runs ({n_eps} episodes, {n_frames} frames) in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )

    # Load pretrained SmolVLA checkpoint and expand observation.state feature to 14 dims (within max_state_dim=32).
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    policy = SmolVLAPolicy.from_pretrained(args.base_model)
    policy.config.input_features["observation.state"].shape = (6 + INTERACT_DIM,)
    policy.config.freeze_vision_encoder = bool(args.freeze_vision)
    policy.config.train_expert_only = False
    policy.config.train_state_proj = True
    # Explicitly unlock trainable parameters according to updated flags.
    for p in policy.parameters():
        p.requires_grad = True
    if args.freeze_vision:
        for p in policy.model.vlm_with_expert.get_vlm_model().vision_model.parameters():
            p.requires_grad = False
    # Clean near-zero init on the previously unused InteractToken columns [6:14] so random
    # stale weights do not inject wrong-sign perturbations at step 0.
    with torch.no_grad():
        torch.nn.init.normal_(policy.model.state_proj.weight[:, 6 : 6 + INTERACT_DIM], mean=0.0, std=0.02)
    policy = policy.to(device).train()

    n_trainable = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in policy.parameters())
    print(
        f"Loaded {args.base_model} on {device} | state_dim={policy.config.input_features['observation.state'].shape} | "
        f"trainable={n_trainable / 1e6:.1f}M / {n_total / 1e6:.1f}M (freeze_vision={args.freeze_vision})",
        flush=True,
    )

    stats = _compute_dataset_stats(records)
    print(
        f"InteractToken norm stds: {[round(float(x), 3) for x in stats['observation.state']['std'][6:].tolist()]}",
        flush=True,
    )
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=policy.config,
        pretrained_path=None,
        dataset_stats=stats,
    )

    state_proj_ids = {id(p) for p in policy.model.state_proj.parameters()}
    state_proj_params = [p for p in policy.parameters() if p.requires_grad and id(p) in state_proj_ids]
    other_params = [p for p in policy.parameters() if p.requires_grad and id(p) not in state_proj_ids]
    optimizer = torch.optim.AdamW(
        [
            {"params": other_params, "lr": float(args.lr)},
            {"params": state_proj_params, "lr": float(args.lr) * float(args.state_proj_lr_mult)},
        ],
        betas=(0.9, 0.95),
        weight_decay=1e-10,
    )

    def _lr_lambda(step_idx: int) -> float:
        if step_idx < args.warmup_steps:
            return float(step_idx + 1) / float(max(1, args.warmup_steps))
        prog = float(step_idx - args.warmup_steps) / float(max(1, args.steps - args.warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)
    chunk_size = int(policy.config.chunk_size)
    ncfg = TokenNoiseConfig()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_order = list(range(len(records)))
    rng.shuffle(run_order)
    cursor = 0
    step = 0
    loss_accum = 0.0
    loss_count = 0
    t_log = time.perf_counter()

    while step < args.steps:
        # Select next shuffled pool of raw runs and decode their MP4s in parallel into RAM.
        pool_indices: list[int] = []
        while len(pool_indices) < min(args.pool_runs, len(records)):
            if cursor >= len(run_order):
                rng.shuffle(run_order)
                cursor = 0
            pool_indices.append(run_order[cursor])
            cursor += 1

        t_dec = time.perf_counter()
        pool_recs = [records[idx] for idx in pool_indices]
        with ThreadPoolExecutor(max_workers=4) as tpool:
            decoded_vids = list(tpool.map(_load_run_videos, pool_recs))

        # Build flat sample index table (local_run_idx, ep_idx, frame_idx) for uniform sampling.
        samples: list[tuple[int, int, int]] = []
        for r_i, rec in enumerate(pool_recs):
            n_vid = min(len(decoded_vids[r_i][0]), len(decoded_vids[r_i][1]), len(rec["state"]))
            for e_i, ep in enumerate(rec["episodes"]):
                hi = min(ep["end"], n_vid - 1)
                for f_i in range(ep["start"], hi + 1):
                    samples.append((r_i, e_i, f_i))
        n_samples = len(samples)
        print(
            f"[Pool step={step}] decoded {len(pool_recs)} runs ({n_samples} frames) in {time.perf_counter() - t_dec:.1f}s",
            flush=True,
        )

        steps_this_pool = min(args.steps_per_pool, args.steps - step)
        grad_accum = max(1, int(args.grad_accum))
        for _ in range(steps_this_pool):
            optimizer.zero_grad(set_to_none=True)
            step_loss_val = 0.0
            for _acc in range(grad_accum):
                chosen = rng.integers(0, n_samples, size=args.batch_size)
                b_state = np.empty((args.batch_size, 6 + INTERACT_DIM), dtype=np.float32)
                b_act = np.empty((args.batch_size, chunk_size, 6), dtype=np.float32)
                b_pad = np.zeros((args.batch_size, chunk_size), dtype=bool)
                b_scene = np.empty((args.batch_size, 240, 320, 3), dtype=np.uint8)
                b_wrist = np.empty((args.batch_size, 240, 320, 3), dtype=np.uint8)
                b_tasks: list[str] = []

                for b_i, s_idx in enumerate(chosen):
                    r_i, e_i, f_i = samples[int(s_idx)]
                    rec = pool_recs[r_i]
                    ep = rec["episodes"][e_i]
                    ep_end = min(ep["end"], len(rec["action"]) - 1)

                    tok = _apply_dynamic_token_noise(rec["tokens"][f_i], rng, ncfg)
                    b_state[b_i, :6] = rec["state"][f_i]
                    b_state[b_i, 6:] = tok

                    avail = ep_end - f_i + 1
                    if avail >= chunk_size:
                        b_act[b_i] = rec["action"][f_i : f_i + chunk_size]
                    else:
                        b_act[b_i, :avail] = rec["action"][f_i : ep_end + 1]
                        b_act[b_i, avail:] = rec["action"][ep_end]
                        b_pad[b_i, avail:] = True

                    if args.scene_dropout_prob > 0.0 and rng.random() < args.scene_dropout_prob:
                        b_scene[b_i] = 0
                    else:
                        b_scene[b_i] = decoded_vids[r_i][0][f_i]
                    b_wrist[b_i] = decoded_vids[r_i][1][f_i]
                    b_tasks.append(ep["prompt"])

                raw_batch = {
                    "observation.state": torch.from_numpy(b_state),
                    "action": torch.from_numpy(b_act),
                    "action_is_pad": torch.from_numpy(b_pad),
                    "observation.images.camera1": torch.from_numpy(b_scene).permute(0, 3, 1, 2).float().div_(255.0),
                    "observation.images.camera2": torch.from_numpy(b_wrist).permute(0, 3, 1, 2).float().div_(255.0),
                    "task": b_tasks,
                }
                batch = preprocessor(raw_batch)
                batch["action_is_pad"] = raw_batch["action_is_pad"].to(device)

                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    loss, _ = policy.forward(batch)
                    scaled_loss = loss / float(grad_accum)
                scaled_loss.backward()
                step_loss_val += float(loss.item()) / float(grad_accum)

            torch.nn.utils.clip_grad_norm_(policy.parameters(), 10.0)
            optimizer.step()
            scheduler.step()

            step += 1
            loss_accum += step_loss_val
            loss_count += 1

            if step % args.log_freq == 0 or step == 1 or step == args.steps:
                dt_log = max(1e-6, time.perf_counter() - t_log)
                avg_loss = loss_accum / max(1, loss_count)
                lr_now = float(scheduler.get_last_lr()[0])
                print(
                    f"step={step}/{args.steps} | loss={avg_loss:.4f} | lr={lr_now:.2e} | "
                    f"sps={loss_count / dt_log:.2f} | elapsed={(time.perf_counter() - t_start) / 60:.1f}m",
                    flush=True,
                )
                loss_accum = 0.0
                loss_count = 0
                t_log = time.perf_counter()

            if step % args.save_freq == 0 or step == args.steps:
                ckpt_dir = args.output_dir / "checkpoints" / f"{step:06d}" / "pretrained_model"
                _save_checkpoint(policy, preprocessor, postprocessor, ckpt_dir)
                print(f"Saved standard SmolVLA InteractToken checkpoint -> {ckpt_dir}", flush=True)

        del decoded_vids, samples
        gc.collect()

    print(f"TRAINING_COMPLETE in {(time.perf_counter() - t_start) / 60:.1f}m", flush=True)


if __name__ == "__main__":
    main()
