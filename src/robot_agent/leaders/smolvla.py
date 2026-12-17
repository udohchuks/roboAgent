"""Memory-optimized SmolVLA (System 1) leader implementing the Leader protocol."""

from __future__ import annotations

import importlib.util
import json
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from robot_agent.sim.config import resolve_path
from robot_agent.sim.units import JOINT_NAMES

DEFAULT_SMOLVLA_CONFIG = Path("configs/vla/smolvla.yaml")


@dataclass(frozen=True)
class SmolVLAConfig:
    """Inference settings for ``SmolVLALeader``."""

    model_id: str = "lerobot/smolvla_base"
    device: str = "auto"
    precision: str = "auto"
    camera_order: tuple[str, ...] = ("scene", "wrist")
    max_joint_step_deg: float = 12.0
    compile_model: bool = False
    n_action_steps: int | None = None
    use_fovea: bool | None = None
    fovea_crop_px: int = 160


def load_smolvla_config(path: str | Path | None = None) -> SmolVLAConfig:
    """Load ``SmolVLAConfig`` from YAML."""
    cfg_path = resolve_path(DEFAULT_SMOLVLA_CONFIG if path is None else path)
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise TypeError("SmolVLA config root must be a mapping")
    cam_order = raw.get("camera_order", ["scene", "wrist"])
    return SmolVLAConfig(
        model_id=str(raw.get("model_id", "lerobot/smolvla_base")),
        device=str(raw.get("device", "auto")),
        precision=str(raw.get("precision", "auto")),
        camera_order=tuple(str(c) for c in cam_order),
        max_joint_step_deg=float(raw.get("max_joint_step_deg", 12.0)),
        compile_model=bool(raw.get("compile_model", False)),
        n_action_steps=(None if raw.get("n_action_steps") is None else int(raw["n_action_steps"])),
        use_fovea=(None if raw.get("use_fovea") is None else bool(raw["use_fovea"])),
        fovea_crop_px=int(raw.get("fovea_crop_px", 160)),
    )


def _load_interact_meta(model_id: str) -> dict[str, Any]:
    """Load optional ``interact_meta.json`` sidecar from a local path or HF Hub repo."""
    local_meta = Path(model_id) / "interact_meta.json"
    if local_meta.is_file():
        try:
            data = json.loads(local_meta.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}
    if Path(model_id).exists():
        return {}
    try:
        from huggingface_hub import hf_hub_download
        from huggingface_hub.utils import HfHubHTTPError, HFValidationError

        try:
            cached = Path(hf_hub_download(repo_id=model_id, filename="interact_meta.json"))
        except (HfHubHTTPError, HFValidationError, OSError):
            return {}
        data = json.loads(cached.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (ImportError, OSError, ValueError):
        return {}


def smolvla_available() -> bool:
    """Return True if ``torch`` and ``lerobot`` are installed."""
    return (
        importlib.util.find_spec("torch") is not None
        and importlib.util.find_spec("lerobot") is not None
    )


def resolve_device_and_dtype(device_pref: str, precision_pref: str) -> tuple[str, str]:
    """Choose the best runtime device and autocast precision label (bf16/fp16/fp32)."""
    import torch

    if device_pref == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = device_pref

    if precision_pref != "auto":
        return device, precision_pref

    if device.startswith("cuda") and torch.cuda.is_available():
        if torch.cuda.is_bf16_supported():
            return device, "bf16"
        return device, "fp16"
    return device, "fp32"


def map_cameras_to_policy_keys(
    obs: dict[str, Any],
    policy_image_keys: list[str],
    camera_order: tuple[str, ...],
) -> dict[str, np.ndarray]:
    """Map simulator camera names (scene, wrist) to whatever image keys the checkpoint expects."""
    available_cams = [
        name
        for name in camera_order
        if isinstance(obs.get(name), np.ndarray) and obs[name].ndim == 3
    ]
    if not available_cams:
        raise ValueError("Observation contains no RGB camera arrays")

    mapped: dict[str, np.ndarray] = {}
    for idx, pkey in enumerate(policy_image_keys):
        suffix = pkey.split(".")[-1]
        if suffix in obs and isinstance(obs[suffix], np.ndarray):
            mapped[pkey] = obs[suffix]
        elif idx < len(available_cams):
            mapped[pkey] = obs[available_cams[idx]]
        # Leave extra/missing camera slots absent so SmolVLAPolicy.prepare_images()
        # applies its native empty_cameras mask=0 identically to training.
    return mapped


def _clamp_action(
    raw_vec: np.ndarray,
    prev_action: dict[str, float] | None,
    max_step: float,
) -> dict[str, float]:
    """Convert a 6-element vector into a clamped LeRobot action dict."""
    if raw_vec.size < len(JOINT_NAMES):
        raise ValueError(f"Expected at least {len(JOINT_NAMES)} action values, got {raw_vec.size}")

    out: dict[str, float] = {}
    for idx, joint in enumerate(JOINT_NAMES):
        key = f"{joint}.pos"
        val = float(raw_vec[idx])
        if prev_action is not None and max_step > 0.0:
            prev = float(prev_action[key])
            val = prev + float(np.clip(val - prev, -max_step, max_step))
        lo, hi = (0.0, 100.0) if joint == "gripper" else (-100.0, 100.0)
        out[key] = float(np.clip(val, lo, hi))
    return out


class SmolVLALeader:
    """Runs a pretrained or fine-tuned LeRobot SmolVLA policy from observations only.

    Memory/compute optimizations:
    - Uses ``torch.inference_mode()`` and automatic bf16/fp16 autocast on CUDA.
    - Reuses SmolVLA's internal action chunk queue so VLM+diffusion runs once per chunk.
    - Clamps per-tick joint deltas to protect the arm during zero-shot evaluation.
    """

    def __init__(
        self,
        obs_provider: Callable[[], dict[str, Any]],
        instruction: str,
        *,
        cfg: SmolVLAConfig | None = None,
        policy_override: Any = None,
        preprocess_override: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        postprocess_override: Callable[[Any], Any] | None = None,
        image_keys_override: list[str] | None = None,
        on_phase: Callable[[float, str, str], None] | None = None,
    ) -> None:
        self._obs_provider = obs_provider
        self._instruction = instruction
        self.cfg = load_smolvla_config() if cfg is None else cfg
        self._on_phase = on_phase
        self._prev_action: dict[str, float] | None = None
        self._last_t: float = 0.0
        self._announced = False
        self._chunk_queue: deque[np.ndarray] = deque()
        self._last_chunk: np.ndarray | None = None
        self._chunk_index: int = 0
        self._chunk_step: int = 0
        self._last_inference_ms: float = 0.0
        self._interact_token: np.ndarray | None = None
        self._expected_state_dim: int = len(JOINT_NAMES)
        self._use_fovea: bool = bool(self.cfg.use_fovea) if self.cfg.use_fovea is not None else ("fovea" in self.cfg.camera_order)
        self._fovea_crop_px: int = int(self.cfg.fovea_crop_px)
        self._camera_order: tuple[str, ...] = self.cfg.camera_order
        if self._use_fovea and "fovea" not in self._camera_order:
            self._camera_order = (*self._camera_order, "fovea")

        if policy_override is not None:
            self._policy = policy_override
            self._preprocess = preprocess_override or (lambda batch: batch)
            self._postprocess = postprocess_override or (lambda act: act)
            self._image_keys = (
                list(image_keys_override)
                if image_keys_override is not None
                else ["observation.images.camera1", "observation.images.camera2"]
            )
            self._device = "cpu"
            self._precision = "fp32"
            self._use_torch = False
            self._n_action_steps: int | None = getattr(
                getattr(policy_override, "config", None), "n_action_steps", None
            )
            ov_feats = getattr(getattr(policy_override, "config", None), "input_features", None) or {}
            ov_state = ov_feats.get("observation.state")
            if ov_state is not None and getattr(ov_state, "shape", None):
                self._expected_state_dim = int(ov_state.shape[0])
            return

        if not smolvla_available():
            raise RuntimeError(
                "SmolVLA requires the 'vla' extra (torch + lerobot[smolvla]). Install on RunPod with:\n"
                "  uv sync --extra sim --extra dev --extra viz --extra vla"
            )

        import torch
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

        self._device, self._precision = resolve_device_and_dtype(
            self.cfg.device, self.cfg.precision
        )
        self._use_torch = True

        policy = SmolVLAPolicy.from_pretrained(self.cfg.model_id)
        policy = policy.to(self._device).eval()
        if self.cfg.compile_model and self._device.startswith("cuda"):
            policy = torch.compile(policy)
        self._policy = policy

        self._preprocess, self._postprocess = make_pre_post_processors(
            policy.config,
            self.cfg.model_id,
            preprocessor_overrides={"device_processor": {"device": self._device}},
        )
        self._image_keys = list(policy.config.image_features.keys())
        state_feat = (policy.config.input_features or {}).get("observation.state")
        if state_feat is not None and getattr(state_feat, "shape", None):
            self._expected_state_dim = int(state_feat.shape[0])
        if self.cfg.use_fovea is None:
            meta = _load_interact_meta(self.cfg.model_id)
            if meta.get("use_fovea"):
                self._use_fovea = True
                self._fovea_crop_px = int(meta.get("fovea_crop_px", self._fovea_crop_px))
        if self._use_fovea and "fovea" not in self._camera_order:
            self._camera_order = (*self._camera_order, "fovea")
        self._n_action_steps = self.cfg.n_action_steps if self.cfg.n_action_steps is not None else getattr(policy.config, "n_action_steps", None)

    @property
    def instruction(self) -> str:
        """Current language instruction passed to SmolVLA."""
        return self._instruction

    @property
    def runtime_info(self) -> str:
        """Human-readable summary of model, device, and precision."""
        return f"{self.cfg.model_id} (device={self._device}, precision={self._precision})"

    @property
    def last_chunk(self) -> np.ndarray | None:
        """Most recently predicted action chunk ``(H, 6)`` in LeRobot units, or None."""
        return None if self._last_chunk is None else self._last_chunk.copy()

    @property
    def pending_chunk(self) -> np.ndarray | None:
        """Remaining unexecuted steps of ``last_chunk`` with shape ``(H_rem, 6)``, or None."""
        if self._last_chunk is None:
            return None
        return self._last_chunk[self._chunk_step :].copy()

    @property
    def chunk_index(self) -> int:
        """1-based counter incremented each time SmolVLA generates a new action chunk."""
        return self._chunk_index

    @property
    def chunk_step(self) -> int:
        """Number of steps already consumed from ``last_chunk``."""
        return self._chunk_step

    @property
    def last_inference_ms(self) -> float:
        """Wall-clock milliseconds spent on the most recent policy forward pass."""
        return self._last_inference_ms

    def set_instruction(self, text: str, t: float | None = None) -> None:
        """Update the subtask instruction and clear any stale queued action chunk."""
        cleaned = text.strip()
        if cleaned and cleaned != self._instruction:
            self._instruction = cleaned
            self._chunk_queue.clear()
            self._last_chunk = None
            self._chunk_step = 0
            if hasattr(self._policy, "reset"):
                self._policy.reset()
            if self._on_phase is not None:
                self._on_phase(self._last_t if t is None else t, "smolvla", cleaned)
                self._announced = True

    def reset(self) -> None:
        """Reset SmolVLA's internal action chunk queue and smoothing state."""
        self._prev_action = None
        self._announced = False
        self._chunk_queue.clear()
        self._last_chunk = None
        self._chunk_index = 0
        self._chunk_step = 0
        self._last_inference_ms = 0.0
        if hasattr(self._policy, "reset"):
            self._policy.reset()

    @property
    def expected_state_dim(self) -> int:
        """Expected length of ``observation.state`` for the loaded policy."""
        return self._expected_state_dim

    @property
    def use_fovea(self) -> bool:
        """Whether 4x target-centered fovea crops are fed to the policy's third camera slot."""
        return self._use_fovea

    def set_n_action_steps(self, steps: int | None) -> None:
        """Dynamically adjust executed chunk horizon (Adaptive Action Chunking, zero overhead)."""
        self._n_action_steps = None if steps is None else max(1, int(steps))

    def set_use_fovea(self, enabled: bool) -> None:
        """Dynamically toggle 4x target-centered camera3 fovea for zero-reload ablations."""
        self._use_fovea = bool(enabled)
        base_cams = tuple(c for c in self._camera_order if c != "fovea")
        self._camera_order = (*base_cams, "fovea") if self._use_fovea else base_cams
        self.reset()

    def set_interact_token(self, token: np.ndarray | None, *, clear_queue: bool = False) -> None:
        """Set the continuous InteractToken vector appended to ``observation.state``."""
        if token is None:
            self._interact_token = None
        else:
            self._interact_token = np.asarray(token, dtype=np.float32).reshape(-1)
        if clear_queue:
            self._chunk_queue.clear()
            self._last_chunk = None
            self._chunk_step = 0
            if hasattr(self._policy, "reset"):
                self._policy.reset()

    def _build_batch(self, obs: dict[str, Any]) -> dict[str, Any]:
        joint_vec = np.array(
            [float(obs[f"{j}.pos"]) for j in JOINT_NAMES],
            dtype=np.float32,
        )
        if self._expected_state_dim > len(JOINT_NAMES):
            extra_dim = self._expected_state_dim - len(JOINT_NAMES)
            raw_tok = obs.get("interact_token", self._interact_token)
            if raw_tok is not None:
                tok_arr = np.asarray(raw_tok, dtype=np.float32).reshape(-1)
                if tok_arr.size < extra_dim:
                    tok_arr = np.pad(tok_arr, (0, extra_dim - tok_arr.size))
                else:
                    tok_arr = tok_arr[:extra_dim]
            else:
                tok_arr = np.zeros(extra_dim, dtype=np.float32)
            state_vec = np.concatenate([joint_vec, tok_arr], axis=0)
        else:
            tok_arr = None
            state_vec = joint_vec

        obs_for_cams = obs
        if self._use_fovea and "fovea" not in obs and isinstance(obs.get("scene"), np.ndarray):
            from robot_agent.ral.interact_token import INTERACT_DIM, crop_target_fovea

            fovea_tok = (
                tok_arr
                if (tok_arr is not None and tok_arr.size >= 5)
                else np.zeros(INTERACT_DIM, dtype=np.float32)
            )
            obs_for_cams = dict(obs)
            obs_for_cams["fovea"] = crop_target_fovea(
                obs["scene"], fovea_tok, crop_px=self._fovea_crop_px
            )
        cam_map = map_cameras_to_policy_keys(obs_for_cams, self._image_keys, self._camera_order)

        if not self._use_torch:
            batch: dict[str, Any] = {
                "observation.state": state_vec[None, :],
                "task": self._instruction,
            }
            for k, img in cam_map.items():
                batch[k] = img
            return batch

        import torch

        batch = {
            "observation.state": torch.from_numpy(state_vec).unsqueeze(0).to(self._device),
            "task": self._instruction,
        }
        for k, img in cam_map.items():
            # Convert HxWx3 uint8 -> 1x3xHxW float32 in [0, 1].
            tensor = (
                torch.from_numpy(np.ascontiguousarray(img))
                .permute(2, 0, 1)
                .unsqueeze(0)
                .to(device=self._device, dtype=torch.float32)
                .div_(255.0)
            )
            batch[k] = tensor
        return batch

    def _predict_chunk(self, obs: dict[str, Any]) -> np.ndarray:
        """Run one policy forward pass and return an ``(H, 6)`` chunk in LeRobot units."""
        t0 = time.perf_counter()
        batch = self._build_batch(obs)
        batch = self._preprocess(batch)
        has_chunk_api = hasattr(self._policy, "predict_action_chunk")

        if not self._use_torch:
            if has_chunk_api:
                raw_chunk = self._policy.predict_action_chunk(batch)
                arr = np.asarray(raw_chunk, dtype=np.float64)
                if arr.ndim == 3:
                    arr = arr[0]
                elif arr.ndim == 1:
                    arr = arr[None, :]
                steps = [
                    np.asarray(self._postprocess(arr[i]), dtype=np.float64).reshape(-1)[
                        : len(JOINT_NAMES)
                    ]
                    for i in range(arr.shape[0])
                ]
                chunk = np.stack(steps, axis=0)
            else:
                raw_action = self._postprocess(self._policy.select_action(batch))
                vec = np.asarray(raw_action, dtype=np.float64).reshape(-1)[: len(JOINT_NAMES)]
                chunk = vec[None, :]
        else:
            import torch

            amp_dtype = (
                torch.bfloat16
                if self._precision == "bf16"
                else (torch.float16 if self._precision == "fp16" else None)
            )
            use_amp = amp_dtype is not None and self._device.startswith("cuda")
            with torch.inference_mode():
                if has_chunk_api:
                    if use_amp:
                        with torch.autocast(device_type="cuda", dtype=amp_dtype):
                            raw_chunk = self._policy.predict_action_chunk(batch)
                    else:
                        raw_chunk = self._policy.predict_action_chunk(batch)
                    # raw_chunk has shape (B, H, D) or (H, D); postprocess per step so any
                    # LeRobot normalizer expecting (B, D) works reliably.
                    if raw_chunk.ndim == 2:
                        raw_chunk = raw_chunk.unsqueeze(0)
                    horizon = raw_chunk.shape[1]
                    steps = []
                    for i in range(horizon):
                        step_act = self._postprocess(raw_chunk[:, i, :])
                        vec = step_act.detach().float().cpu().numpy().reshape(-1)[
                            : len(JOINT_NAMES)
                        ]
                        steps.append(vec.astype(np.float64))
                    chunk = np.stack(steps, axis=0)
                else:
                    if use_amp:
                        with torch.autocast(device_type="cuda", dtype=amp_dtype):
                            raw_action = self._policy.select_action(batch)
                    else:
                        raw_action = self._policy.select_action(batch)
                    raw_action = self._postprocess(raw_action)
                    vec = raw_action.detach().float().cpu().numpy().reshape(-1)[
                        : len(JOINT_NAMES)
                    ]
                    chunk = vec.astype(np.float64)[None, :]

        if self._n_action_steps is not None and self._n_action_steps > 0:
            chunk = chunk[: int(self._n_action_steps)]
        self._last_inference_ms = (time.perf_counter() - t0) * 1000.0
        return chunk

    def get_action(self, t: float) -> dict[str, float]:
        """Query SmolVLA from the latest observation and return a clamped LeRobot action."""
        self._last_t = t
        if not self._announced and self._on_phase is not None:
            self._on_phase(t, "smolvla", self._instruction)
            self._announced = True

        obs = self._obs_provider()
        if self._prev_action is None:
            self._prev_action = {f"{j}.pos": float(obs[f"{j}.pos"]) for j in JOINT_NAMES}

        if not self._chunk_queue:
            chunk = self._predict_chunk(obs)
            self._last_chunk = chunk
            self._chunk_index += 1
            self._chunk_step = 0
            self._chunk_queue.extend(chunk)

        vec = self._chunk_queue.popleft()
        self._chunk_step += 1

        action = _clamp_action(vec, self._prev_action, self.cfg.max_joint_step_deg)
        self._prev_action = action
        return dict(action)
