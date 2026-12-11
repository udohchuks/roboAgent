"""Modal GPU runner for SO-101 zero-privilege evaluation and Stage 2 SmolVLA training."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import modal

APP_NAME = "robot-agent-eval"
VOL_NAME = "so101-data"
REPO_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_GROUNDER = "Qwen/Qwen3-VL-4B-Instruct"
DEFAULT_DEPTH = "depth-anything/Depth-Anything-V2-Metric-Indoor-Base-hf"
DEFAULT_SMOLVLA = "/data/checkpoints/smolvla_stage2_full/checkpoints/008500/pretrained_model"

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

_base_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install(
        "git",
        "ffmpeg",
        "libegl1",
        "libgl1",
        "libgles2",
        "libglvnd0",
        "libosmesa6",
        "libglib2.0-0",
    )
    .uv_pip_install("torch==2.15.0", "torchvision==0.29.2")
    .uv_pip_install(
        "mujoco==4.0.1",
        "pyyaml>=6.0",
        "pillow>=10.0",
        "mink==1.4.0",
        "opencv-python-headless>=4.10",
        "lerobot[smolvla]>=0.7.0",
        "pytest>=8",
    )
    .env(
        {
            "MUJOCO_GL": "egl",
            "HF_HOME": "/data/hf",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "PYTHONPATH": "/app/src",
        }
    )
)

_LOCAL_IGNORE = [
    ".git",
    ".venv",
    "__pycache__",
    "outputs",
    "models",
    "docs",
    ".agents",
    ".pytest_cache",
    ".ruff_cache",
    "*.pyc",
    "MUJOCO_LOG.TXT",
]

image = _base_image.add_local_dir(str(REPO_ROOT), remote_path="/app", ignore=_LOCAL_IGNORE)
train_image = _base_image.uv_pip_install(
    "lerobot[smolvla,training,dataset]>=0.7.0",
    "accelerate>=1.0",
    "av>=13.0",
).add_local_dir(str(REPO_ROOT), remote_path="/app", ignore=_LOCAL_IGNORE)

SECRETS = [
    modal.Secret.from_name("huggingface"),
    modal.Secret.from_name("deepseek-secret"),
]


def _ensure_models_link() -> None:
    models_link = Path("/app/models")
    if not models_link.exists():
        os.symlink("/data/models", str(models_link))


@app.function(
    image=image,
    gpu="L4",
    volumes={"/data": vol},
    secrets=SECRETS,
    timeout=1800,
)
def check_env() -> dict:
    """Verify CUDA, MuJoCo EGL rendering, and checkpoints on Modal GPU."""
    import mujoco
    import torch

    from robot_agent.sim.config import load_scene_config
    from robot_agent.sim.follower import SimFollower
    from robot_agent.sim.objects import load_catalog
    from robot_agent.tasks.packing import generate, load_packing_config

    os.chdir("/app")
    _ensure_models_link()
    cuda_ok = torch.cuda.is_available()
    scene_cfg, catalog, pack_cfg = load_scene_config(), load_catalog(), load_packing_config()
    ep = generate(10000, catalog=catalog, task_cfg=pack_cfg)
    follower = SimFollower(scene_cfg, items=ep.items, catalog=catalog)
    follower.reset()
    obs = follower.get_observation()
    ckpts = sorted(os.listdir("/data/checkpoints")) if os.path.isdir("/data/checkpoints") else []
    info = {
        "torch": torch.__version__,
        "cuda_ok": cuda_ok,
        "gpu": torch.cuda.get_device_name(0) if cuda_ok else "none",
        "mujoco": mujoco.__version__,
        "scene_shape": list(obs["scene"].shape),
        "wrist_shape": list(obs["wrist"].shape),
        "checkpoints": ckpts,
        "has_deepseek_key": bool(os.environ.get("DEEPSEEK_API_KEY")),
    }
    print("CHECK_ENV:", json.dumps(info, indent=2), flush=True)
    return info


@app.function(
    image=image,
    gpu="L4",
    cpu=4.0,
    memory=16384,
    volumes={"/data": vol},
    secrets=SECRETS,
    timeout=3600,
)
def run_zero_priv_remote(
    tag: str,
    seeds: str = "10000,10001,10002",
    steer: bool = True,
    use_depth: bool = True,
    depth_model: str = DEFAULT_DEPTH,
    vlm_retry: bool = True,
    gdino_model: str = DEFAULT_GROUNDER,
    far_alpha: float = 0.35,
    near_alpha: float = 0.60,
    max_residual_deg: float = 9.0,
    n_action_steps: int = 10,
    use_deepseek: bool = True,
    save_video: bool = True,
    smolvla_path: str = DEFAULT_SMOLVLA,
) -> dict:
    """Run eval_zero_priv.py on Modal L4 GPU and commit results to /data/eval/<tag>."""
    os.chdir("/app")
    _ensure_models_link()
    out_dir = f"/data/eval/{tag}"
    cmd = [
        "python",
        "-u",
        "/app/scripts/eval_zero_priv.py",
        "--seeds",
        seeds,
        "--out-dir",
        out_dir,
        "--gdino",
        gdino_model,
        "--smolvla",
        smolvla_path,
        "--far-alpha",
        str(far_alpha),
        "--near-alpha",
        str(near_alpha),
        "--max-residual-deg",
        str(max_residual_deg),
        "--n-action-steps",
        str(n_action_steps),
    ]
    if steer:
        cmd.append("--steer")
    if use_depth:
        cmd.extend(["--use-depth", "--depth-model", depth_model])
    if vlm_retry:
        cmd.append("--vlm-retry")
    if not use_deepseek:
        cmd.append("--no-deepseek")
    if not save_video:
        cmd.append("--no-video")

    print("RUNNING:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    vol.commit()
    summary_path = Path(out_dir) / "summary.json"
    return json.loads(summary_path.read_text(encoding="utf-8"))


@app.function(
    image=train_image,
    cpu=16.0,
    memory=32768,
    volumes={"/data": vol},
    secrets=SECRETS,
    timeout=7200,
)
def export_stage2_full_remote(dataset_name: str = "stage2_full") -> dict:
    """Export a balanced ~33/33/33 Copy A/B/C LeRobot dataset from all clean batch1 runs on CPU."""
    from robot_agent.data import checks
    from robot_agent.data.raw_record import load_raw_run

    os.chdir("/app")
    _ensure_models_link()

    out_ds = Path("/data/datasets") / dataset_name
    ds_root = out_ds / "dataset"
    done_marker = out_ds / "EXPORT_COMPLETE"
    if done_marker.exists() and (ds_root / "meta" / "info.json").exists():
        info = json.loads((ds_root / "meta" / "info.json").read_text(encoding="utf-8"))
        print(f"[EXPORT] Already complete at {ds_root}: {info.get('total_episodes')} eps", flush=True)
        return {"dataset_root": str(ds_root), "info": info}

    cont_root = Path("/data/raw/batch1/continuous")
    step_root = Path("/data/raw/batch1/stepwise")
    all_cont = sorted(p.parent for p in cont_root.rglob("frames.npz"))
    all_step = sorted(p.parent for p in step_root.rglob("frames.npz"))

    def _is_clean_rendered(d: Path) -> tuple[bool, int]:
        if not ((d / "scene.mp4").exists() and (d / "wrist.mp4").exists()):
            return False, 0
        run = load_raw_run(d)
        if not run.meta.get("cameras") or int(run.meta.get("fps", 0)) <= 0:
            return False, 0
        if not checks.check_perturbations([run])["passed"]:
            return False, 0
        return True, int(run.frames["train_mask"].astype(bool).sum())

    cont_dirs: list[Path] = []
    cont_frames = 0
    for d in all_cont:
        ok, n_fr = _is_clean_rendered(d)
        if ok:
            cont_dirs.append(d)
            cont_frames += n_fr

    selected_steps: list[Path] = []
    step_frames = 0
    for d in all_step:
        if step_frames >= cont_frames:
            break
        ok, n_fr = _is_clean_rendered(d)
        if ok:
            step_frames += n_fr
            selected_steps.append(d)

    local_out = Path("/tmp") / dataset_name
    if local_out.exists():
        shutil.rmtree(local_out)
    export_cmd = [
        "python",
        "-u",
        "-m",
        "robot_agent.tools.export_dataset",
        *[str(p) for p in cont_dirs],
        *[str(p) for p in selected_steps],
        "--split",
        "train",
        "--repo-id",
        f"local/so101_{dataset_name}",
        "--out",
        str(local_out),
        "--vcodec",
        "h264",
        "--preset",
        "ultrafast",
        "--streaming",
        "--cache-run-video",
        "--video-mb",
        "8",
        "--skip-replay",
        "--encoder-threads",
        "12",
    ]
    subprocess.run(export_cmd, check=True)
    if out_ds.exists():
        shutil.rmtree(out_ds)
    shutil.copytree(local_out, out_ds)
    done_marker.write_text("ok\n", encoding="utf-8")
    vol.commit()
    info = json.loads((ds_root / "meta" / "info.json").read_text(encoding="utf-8"))
    return {"dataset_root": str(ds_root), "info": info}


@app.function(
    image=train_image,
    gpu="H100",
    cpu=12.0,
    memory=49152,
    volumes={"/data": vol},
    secrets=SECRETS,
    timeout=14400,
)
def train_stage2_full_remote(
    dataset_name: str = "stage2_full",
    output_name: str = "smolvla_stage2_full",
    steps: int = 8500,
    batch_size: int = 128,
    save_freq: int = 2500,
    peak_lr: float = 7.5e-5,
) -> dict:
    """Train Stage 2 SmolVLA (VLM unfrozen) on the full balanced batch1 dataset."""
    import threading

    os.chdir("/app")
    vol.reload()
    _ensure_models_link()

    ds_root = Path("/data/datasets") / dataset_name / "dataset"
    if not (ds_root / "meta" / "info.json").exists():
        raise FileNotFoundError(f"Export dataset first: missing {ds_root / 'meta' / 'info.json'}")

    local_ds = Path("/tmp") / f"{dataset_name}_ds"
    if local_ds.exists():
        shutil.rmtree(local_ds)
    shutil.copytree(ds_root, local_ds)

    out_ckpt = Path("/data/checkpoints") / output_name
    if out_ckpt.exists():
        shutil.rmtree(out_ckpt)

    base_policy = "/data/checkpoints/smolvla_stage2_best/pretrained_model"
    train_cmd = [
        "lerobot-train",
        f"--policy.path={base_policy}",
        f"--dataset.repo_id=local/so101_{dataset_name}",
        f"--dataset.root={local_ds}",
        '--rename_map={"observation.images.scene": "observation.images.camera1", "observation.images.wrist": "observation.images.camera2"}',
        "--policy.empty_cameras=1",
        "--policy.freeze_vision_encoder=true",
        "--policy.train_expert_only=false",
        "--policy.push_to_hub=false",
        "--accelerator.mixed_precision=bf16",
        f"--optimizer.lr={peak_lr}",
        f"--batch_size={batch_size}",
        "--num_workers=8",
        f"--steps={steps}",
        f"--save_freq={save_freq}",
        "--log_freq=200",
        "--trackio.enable=false",
        f"--output_dir={out_ckpt}",
    ]
    stop_commit = threading.Event()

    def _periodic_commit() -> None:
        while not stop_commit.wait(300.0):
            try:
                vol.commit()
            except (OSError, RuntimeError) as exc:
                print(f"[TRAIN] periodic commit warning: {exc}", flush=True)

    committer = threading.Thread(target=_periodic_commit, daemon=True)
    committer.start()
    try:
        subprocess.run(train_cmd, check=True)
    finally:
        stop_commit.set()
        vol.commit()

    ckpts = (
        sorted(str(p) for p in (out_ckpt / "checkpoints").glob("*"))
        if (out_ckpt / "checkpoints").exists()
        else []
    )
    return {"dataset_root": str(ds_root), "output_dir": str(out_ckpt), "checkpoints": ckpts}


def _aggregate_summaries(shard_summaries: list[dict]) -> dict:
    per_seed: list[dict] = []
    for s in shard_summaries:
        per_seed.extend(s.get("per_seed", []))
    per_seed.sort(key=lambda r: r["seed"])
    tot_correct = sum(r["correct"] for r in per_seed)
    tot_items = sum(r["total"] for r in per_seed)
    tot_wrong = sum(r["wrong"] for r in per_seed)
    tot_gpass = sum(r["grasp_passes"] for r in per_seed)
    tot_gatt = sum(r["grasp_attempts"] for r in per_seed)
    alphas = [r["mean_alpha"] for r in per_seed]
    return {
        "n_seeds": len(per_seed),
        "steer_enabled": shard_summaries[0]["steer_enabled"] if shard_summaries else True,
        "mean_alpha": round(sum(alphas) / len(alphas), 3) if alphas else 0.0,
        "correct": tot_correct,
        "total": tot_items,
        "wrong": tot_wrong,
        "box_moved_seeds": sum(1 for r in per_seed if r["box_moved"]),
        "grasp_passes": tot_gpass,
        "grasp_attempts": tot_gatt,
        "grasp_rate": round(tot_gpass / max(1, tot_gatt), 3),
        "pack_rate": round(tot_correct / max(1, tot_items), 3),
        "per_seed": per_seed,
    }


@app.local_entrypoint()
def main(
    mode: str = "zero_priv",
    tag: str = "zp_qwen4b",
    seeds: str = "10000,10001,10002",
    shard_size: int = 3,
    steer: bool = True,
    use_depth: bool = True,
    depth_model: str = DEFAULT_DEPTH,
    vlm_retry: bool = True,
    gdino_model: str = DEFAULT_GROUNDER,
    far_alpha: float = 0.35,
    near_alpha: float = 0.60,
    max_residual_deg: float = 9.0,
    n_action_steps: int = 10,
    use_deepseek: bool = True,
    save_video: bool = True,
    steps: int = 8500,
    batch_size: int = 128,
    save_freq: int = 2500,
    smolvla_path: str = DEFAULT_SMOLVLA,
):
    if mode == "check":
        print(json.dumps(check_env.remote(), indent=2))
    elif mode == "zero_priv":
        seed_list = [s.strip() for s in seeds.split(",") if s.strip()]
        if len(seed_list) <= shard_size:
            res = run_zero_priv_remote.remote(
                tag=tag,
                seeds=",".join(seed_list),
                steer=steer,
                use_depth=use_depth,
                depth_model=depth_model,
                vlm_retry=vlm_retry,
                gdino_model=gdino_model,
                far_alpha=far_alpha,
                near_alpha=near_alpha,
                max_residual_deg=max_residual_deg,
                n_action_steps=n_action_steps,
                use_deepseek=use_deepseek,
                save_video=save_video,
                smolvla_path=smolvla_path,
            )
            print("ZERO_PRIV_MODAL_SUMMARY:", json.dumps(res, indent=2))
        else:
            chunks = [
                seed_list[i : i + shard_size] for i in range(0, len(seed_list), shard_size)
            ]
            call_args = [
                (
                    f"{tag}/shard_{idx}",
                    ",".join(chunk),
                    steer,
                    use_depth,
                    depth_model,
                    vlm_retry,
                    gdino_model,
                    far_alpha,
                    near_alpha,
                    max_residual_deg,
                    n_action_steps,
                    use_deepseek,
                    save_video,
                    smolvla_path,
                )
                for idx, chunk in enumerate(chunks)
            ]
            shard_results = list(run_zero_priv_remote.starmap(call_args))
            combined = _aggregate_summaries(shard_results)
            print("ZERO_PRIV_MODAL_SUMMARY:", json.dumps(combined, indent=2))
    elif mode == "export_stage2":
        print("EXPORT_STAGE2_SUMMARY:", json.dumps(export_stage2_full_remote.remote(), indent=2))
    elif mode == "train_stage2":
        export_stage2_full_remote.remote()
        res = train_stage2_full_remote.remote(
            steps=steps, batch_size=batch_size, save_freq=save_freq
        )
        print("TRAIN_STAGE2_SUMMARY:", json.dumps(res, indent=2))
    else:
        raise ValueError(f"Unknown mode: {mode}")
