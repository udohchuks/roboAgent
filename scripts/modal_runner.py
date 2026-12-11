"""Modal GPU runner for SO-101 environment checks, dataset export, and Stage 2 SmolVLA training."""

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
    }
    print("CHECK_ENV:", json.dumps(info, indent=2), flush=True)
    return info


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


@app.local_entrypoint()
def main(
    mode: str = "check",
    steps: int = 8500,
    batch_size: int = 128,
    save_freq: int = 2500,
):
    if mode == "check":
        print(json.dumps(check_env.remote(), indent=2))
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
