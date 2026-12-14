"""Prepare a 14-dim InteractToken init checkpoint from a pretrained 6-dim SmolVLA and train.

Safely transfers all weights (including state_proj[:, :32]) from a pretrained checkpoint
while updating observation.state shape to 14 (6 joints + 8 slim InteractToken floats),
unfreezing the vision encoder, and rebuilding fresh 14-dim dataset normalization statistics.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


def prepare_init_checkpoint(
    src_dir: Path,
    dst_dir: Path,
    *,
    dataset_stats: dict[str, Any] | None = None,
    rename_map: dict[str, str] | None = None,
    state_dim: int = 14,
    unfreeze_vision: bool = True,
    train_expert_only: bool = False,
) -> Path:
    """Copy a pretrained SmolVLA directory and update config + processors for 14-dim state."""
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)

    # Copy model weights & config, skipping old 6-dim processor files so we save fresh 14-dim ones.
    for item in src_dir.iterdir():
        if item.name.startswith("policy_preprocessor") or item.name.startswith("policy_postprocessor"):
            continue
        target = dst_dir / item.name
        if item.is_dir():
            shutil.copytree(item, target)
        else:
            shutil.copy2(item, target)

    cfg_path = dst_dir / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if "input_features" in cfg and "observation.state" in cfg["input_features"]:
        cfg["input_features"]["observation.state"]["shape"] = [int(state_dim)]
    cfg["freeze_vision_encoder"] = not bool(unfreeze_vision)
    cfg["train_expert_only"] = bool(train_expert_only)
    cfg["train_state_proj"] = True
    cfg["pretrained_path"] = None
    cfg_path.write_text(json.dumps(cfg, indent=4) + "\n", encoding="utf-8")

    # Build fresh 14-dim preprocessor/postprocessor from the new dataset stats so
    # load_pretrained_policy_processors inside lerobot-train matches shape [14] cleanly.
    if dataset_stats is not None:
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.smolvla.configuration_smolvla import (
            SmolVLAConfig as LeRobotSmolVLAConfig,
        )
        from lerobot.processor.rename_processor import rename_stats

        policy_cfg = LeRobotSmolVLAConfig.from_pretrained(dst_dir)
        renamed = rename_stats(dataset_stats, rename_map or {})
        pre, post = make_pre_post_processors(
            policy_cfg=policy_cfg,
            pretrained_path=None,
            dataset_stats=renamed,
        )
        pre.save_pretrained(dst_dir, config_filename="policy_preprocessor.json")
        post.save_pretrained(dst_dir, config_filename="policy_postprocessor.json")

    return dst_dir


def main() -> None:
    ap = argparse.ArgumentParser(description="Fine-tune SmolVLA with slim 8-float InteractToken.")
    ap.add_argument("--base-model", type=str, required=True, help="Local path or HF repo ID of pretrained SmolVLA.")
    ap.add_argument("--dataset-root", type=Path, required=True, help="Local LeRobot dataset root directory.")
    ap.add_argument("--dataset-repo-id", type=str, default="local/so101_interact_token_poc")
    ap.add_argument("--output-dir", type=Path, required=True, help="Training output directory.")
    ap.add_argument("--init-dir", type=Path, default=Path("/tmp/smolvla_interact_init"))
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--save-freq", type=int, default=2000)
    ap.add_argument("--log-freq", type=int, default=100)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--freeze-vision", action="store_true", help="Keep vision encoder frozen (default: unfrozen).")
    ap.add_argument("--prepare-only", action="store_true", help="Only prepare init checkpoint and print command.")
    args = ap.parse_args()

    src_path = Path(args.base_model)
    if not src_path.exists():
        from huggingface_hub import snapshot_download

        src_path = Path(snapshot_download(repo_id=args.base_model))

    rename_dict = {
        "observation.images.scene": "observation.images.camera1",
        "observation.images.wrist": "observation.images.camera2",
    }

    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata

    ds_meta = LeRobotDatasetMetadata(repo_id=args.dataset_repo_id, root=args.dataset_root)
    state_shape = ds_meta.features["observation.state"]["shape"]
    state_dim = int(state_shape[0])

    init_dir = prepare_init_checkpoint(
        src_path,
        args.init_dir,
        dataset_stats=ds_meta.stats,
        rename_map=rename_dict,
        state_dim=state_dim,
        unfreeze_vision=not args.freeze_vision,
        train_expert_only=False,
    )
    print(f"Prepared {state_dim}-dim init checkpoint with fresh stats at {init_dir}", flush=True)

    cmd = [
        sys.executable,
        "-m",
        "lerobot.scripts.lerobot_train",
        f"--policy.path={init_dir}",
        f"--dataset.repo_id={args.dataset_repo_id}",
        f"--dataset.root={args.dataset_root}",
        "--dataset.video_backend=pyav",
        f"--output_dir={args.output_dir}",
        f"--rename_map={json.dumps(rename_dict)}",
        f"--steps={args.steps}",
        f"--batch_size={args.batch_size}",
        f"--num_workers={args.num_workers}",
        f"--save_freq={args.save_freq}",
        f"--log_freq={args.log_freq}",
        "--policy.device=cuda",
        "--policy.push_to_hub=false",
        "--policy.train_state_proj=true",
        "--policy.train_expert_only=false",
        f"--policy.freeze_vision_encoder={'true' if args.freeze_vision else 'false'}",
        f"--optimizer.lr={args.lr}",
        "--wandb.enable=false",
    ]
    print("TRAIN_CMD:", " ".join(cmd), flush=True)
    if args.prepare_only:
        return
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
