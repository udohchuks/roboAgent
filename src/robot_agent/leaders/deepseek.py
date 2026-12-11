"""DeepSeek (System 2) multimodal API orchestrator paired with a System 1 VLA leader."""

from __future__ import annotations

import base64
import io
import json
import os
import urllib.error
import urllib.request
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image

from robot_agent.sim.units import JOINT_NAMES

DEFAULT_DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEFAULT_DEEPSEEK_MODEL = "deepseek-flash"

def build_system_prompt() -> str:
    """Build System 2 prompt with the exact SmolVLA menu, examples, and optional perception tool."""
    return (
        "You are System 2, the visual orchestrator for a 6-DOF SO-101 tabletop robot arm. "
        "You see the live scene camera (and scene_projected showing SmolVLA predicted path), "
        "the wrist camera, current joint positions, servo grasp state (OPEN / EMPTY_CLOSED / HOLDING / DROPPED), "
        "and recent subtasks. You MUST output instructions matching the exact SmolVLA training menu format:\n"
        "  Task: <overall task> Step: <menu step>\n"
        "Valid per-action steps (Stage 1 / fine control):\n"
        "  Move above the {obj}. | Lower to the {obj}. | Close the gripper. | Lift. | "
        "Move over the box. | Lower into the box. | Open the gripper. | Back off. | Go home.\n"
        "Valid per-object step (Stage 2):\n"
        "  Pick up the {obj} and place it into the box.\n"
        "Keep the exact same subtask string while SmolVLA is still making progress; only switch when a step completes or fails.\n"
        "Examples:\n"
        "  {\"subtask\": \"Task: Pack the plum and the strawberry into the box. Step: Move above the plum.\", \"done\": false, \"reason\": \"Plum is on the right side of the table; gripper is open.\"}\n"
        "  {\"subtask\": \"Task: Pack the plum and the strawberry into the box. Step: Lift.\", \"done\": false, \"reason\": \"Servo reports HOLDING (gap=14.2); lift plum off table.\"}\n"
        "Optional perception tool (only when unsure where a subtle object is):\n"
        "  {\"tool\": \"detect_objects\", \"camera\": \"scene\", \"queries\": [\"plum\", \"brown box\"]}\n"
        "Respond with strict JSON only."
    )


_SYSTEM_PROMPT = build_system_prompt()


@dataclass(frozen=True)
class DeepSeekPlan:
    """Single planning decision returned by DeepSeek System 2."""

    subtask: str
    done: bool
    reason: str


def encode_camera_jpeg_data_url(image: np.ndarray, *, quality: int = 85) -> str:
    """Encode an HxWx3 uint8 RGB array as a compact base64 JPEG data URL."""
    buf = io.BytesIO()
    Image.fromarray(np.asarray(image, dtype=np.uint8)).save(buf, format="JPEG", quality=quality)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def extract_camera_images(obs: dict[str, Any]) -> dict[str, np.ndarray]:
    """Return all RGB camera frames present in ``obs`` (preserving scene/wrist order)."""
    preferred = ("scene", "wrist")
    out: dict[str, np.ndarray] = {}
    for name in preferred:
        val = obs.get(name)
        if isinstance(val, np.ndarray) and val.ndim == 3:
            out[name] = val
    for key, val in obs.items():
        if key not in out and isinstance(val, np.ndarray) and val.ndim == 3:
            out[key] = val
    return out


class DeepSeekPlanner:
    """Thin stdlib multimodal client for DeepSeek's OpenAI-compatible chat completions API."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        timeout_s: float = 25.0,
        include_images: bool = True,
        jpeg_quality: int = 85,
        transport: Callable[[str, dict[str, str], dict[str, Any]], dict[str, Any]] | None = None,
        perception_tool: Any = None,
    ) -> None:
        self._api_key = api_key if api_key is not None else os.environ.get("DEEPSEEK_API_KEY", "")
        self._base_url = (
            base_url
            if base_url is not None
            else os.environ.get("DEEPSEEK_BASE_URL", DEFAULT_DEEPSEEK_BASE_URL)
        ).rstrip("/")
        self._model = (
            model
            if model is not None
            else os.environ.get("DEEPSEEK_MODEL", DEFAULT_DEEPSEEK_MODEL)
        )
        self._timeout_s = float(timeout_s)
        self._include_images = bool(include_images)
        self._jpeg_quality = int(jpeg_quality)
        self._transport = transport
        self._perception_tool = perception_tool

        if not self._api_key and self._transport is None:
            raise RuntimeError(
                "Missing DEEPSEEK_API_KEY environment variable. Set it in your shell before running:\n"
                "  export DEEPSEEK_API_KEY='sk-...'"
            )

    @property
    def model(self) -> str:
        """Configured DeepSeek model name."""
        return self._model

    def _post_json(self, url: str, headers: dict[str, str], payload: dict[str, Any]) -> dict[str, Any]:
        if self._transport is not None:
            return self._transport(url, headers, payload)
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=self._timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _build_user_content(
        self,
        *,
        user_text: str,
        camera_images: dict[str, np.ndarray] | None,
    ) -> str | list[dict[str, Any]]:
        if not self._include_images or not camera_images:
            return user_text
        parts: list[dict[str, Any]] = [{"type": "text", "text": user_text}]
        for cam_name, img in camera_images.items():
            parts.append({"type": "text", "text": f"Camera view: {cam_name}"})
            parts.append(
                {
                    "type": "image_url",
                    "image_url": {
                        "url": encode_camera_jpeg_data_url(img, quality=self._jpeg_quality)
                    },
                }
            )
        return parts

    def next_subtask(
        self,
        *,
        task_instruction: str,
        elapsed_s: float,
        joint_summary: str,
        history: list[str],
        camera_images: dict[str, np.ndarray] | None = None,
        servo_summary: str = "",
    ) -> DeepSeekPlan:
        """Ask DeepSeek (with live camera images + joints) for the next low-level subtask."""
        history_text = ", ".join(history[-6:]) if history else "none yet"
        user_text = (
            f"Overall task: {task_instruction}\n"
            f"Elapsed time: {elapsed_s:.1f}s\n"
            f"Current joints (LeRobot units): {joint_summary}\n"
            f"Previous subtasks issued: {history_text}\n"
            + (f"Servo grasp check: {servo_summary}\n" if servo_summary else "")
            + (f"Recent perception memory: {json.dumps(self._perception_tool.memory.summary(elapsed_s))}\n" if self._perception_tool is not None and self._perception_tool.memory.summary(elapsed_s) else "")
            + "Inspect the camera views and return the next menu-formatted subtask JSON (or call detect_objects)."
        )
        url = f"{self._base_url}/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        user_content = self._build_user_content(user_text=user_text, camera_images=camera_images)
        payload: dict[str, Any] = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ],
            "temperature": 0.2,
            "max_tokens": 160,
            "thinking": {"type": "disabled"},
            "response_format": {"type": "json_object"},
        }
        try:
            resp = self._post_json(url, headers, payload)
        except urllib.error.HTTPError as exc:
            # If the configured endpoint/model is text-only and rejects image_url with HTTP 400,
            # fall back once to text-only so the rollout can still run instead of crashing.
            if exc.code == 400 and isinstance(user_content, list):
                payload["messages"][1]["content"] = user_text
                resp = self._post_json(url, headers, payload)
            else:
                detail = ""
                try:
                    detail = exc.read().decode("utf-8", errors="replace")[:300]
                except OSError:
                    detail = ""
                raise RuntimeError(f"DeepSeek HTTP {exc.code}: {detail or exc.reason}") from exc
        content = resp["choices"][0]["message"].get("content") or ""
        if self._perception_tool is not None and camera_images:
            try:
                maybe = json.loads(content.strip().strip("`"))
            except Exception:
                maybe = None
            if isinstance(maybe, dict) and maybe.get("tool") == "detect_objects":
                cam = str(maybe.get("camera", "scene"))
                img = camera_images[cam] if cam in camera_images else camera_images.get("scene")
                queries = [str(q) for q in maybe.get("queries", []) if str(q).strip()]
                dets = self._perception_tool.detect(img, queries, camera=cam, t=elapsed_s) if (img is not None and queries) else []
                payload["messages"].append({"role": "assistant", "content": content})
                payload["messages"].append({"role": "user", "content": f"Tool detect_objects({cam}) result: {json.dumps(dets)}. Now return the final subtask JSON."})
                resp2 = self._post_json(url, headers, payload)
                content = resp2["choices"][0]["message"].get("content") or ""
        return _parse_plan(content, fallback=task_instruction)


def _parse_plan(raw_content: str | None, fallback: str) -> DeepSeekPlan:
    text = (raw_content or "").strip()
    if text.startswith("```"):
        lines = [ln for ln in text.splitlines() if not ln.strip().startswith("```")]
        text = "\n".join(lines).strip()
    try:
        parsed = json.loads(text)
        subtask = str(parsed.get("subtask", "")).strip() or fallback
        done = bool(parsed.get("done", False))
        reason = str(parsed.get("reason", "")).strip()
        return DeepSeekPlan(subtask=subtask, done=done, reason=reason)
    except (json.JSONDecodeError, TypeError, AttributeError):
        return DeepSeekPlan(subtask=text or fallback, done=False, reason="plain-text fallback")


class DeepSeekSmolVLALeader:
    """Hierarchical System 2 (multimodal DeepSeek API) + System 1 (SmolVLA) leader.

    Sends live ``scene`` (plus ``scene_projected`` when available) and ``wrist``
    camera images + joint positions from ``obs_provider`` to DeepSeek on a slow
    cadence (default every 6 s), while SmolVLA runs continuously at 30 Hz on the
    GPU. By default (``async_replan=True``), DeepSeek calls run in a background
    thread so API latency never blocks the 30 Hz control loop (Rule 2). Never
    accesses privileged object poses.
    """

    def __init__(
        self,
        planner: DeepSeekPlanner,
        vla: Any,
        obs_provider: Callable[[], dict[str, Any]],
        task_instruction: str,
        *,
        replan_interval_s: float = 6.0,
        async_replan: bool = True,
        on_phase: Callable[[float, str, str], None] | None = None,
        gripper_signals_provider: Callable[[], dict[str, float]] | None = None,
        servo_checker: Any = None,
    ) -> None:
        self._planner = planner
        self._vla = vla
        self._obs_provider = obs_provider
        self._task_instruction = task_instruction
        self._replan_interval_s = max(0.5, float(replan_interval_s))
        self._async_replan = bool(async_replan)
        self._on_phase = on_phase
        self._gripper_signals_provider = gripper_signals_provider
        if servo_checker is None and gripper_signals_provider is not None:
            from robot_agent.sim.servo_check import ServoGraspChecker
            servo_checker = ServoGraspChecker()
        self._servo_checker = servo_checker
        self._last_servo_summary = ""
        self._next_plan_t: float = 0.0
        self._history: list[str] = []
        self._generation: int = 0
        self._last_projected_scene: np.ndarray | None = None
        self._executor: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="deepseek")
            if self._async_replan
            else None
        )
        self._pending_future: Future[DeepSeekPlan] | None = None
        self._pending_gen: int = 0

    def reset(self) -> None:
        """Reset both System 2 history and System 1 VLA state."""
        self._generation += 1
        self._next_plan_t = 0.0
        self._history = []
        self._last_projected_scene = None
        self._pending_future = None
        self._last_servo_summary = ""
        if self._servo_checker is not None:
            self._servo_checker.reset()
        self._vla.reset()

    def close(self) -> None:
        """Shut down the background DeepSeek worker thread cleanly."""
        self._generation += 1
        self._pending_future = None
        if self._executor is not None:
            self._executor.shutdown(wait=False, cancel_futures=True)
            self._executor = None

    def set_projected_scene(self, image: np.ndarray | None) -> None:
        """Provide the latest action-chunk projected scene image for System 2 inspection."""
        self._last_projected_scene = None if image is None else image.copy()

    @property
    def last_chunk(self) -> np.ndarray | None:
        """Forward the underlying VLA's most recent ``(H, 6)`` action chunk."""
        return getattr(self._vla, "last_chunk", None)

    @property
    def pending_chunk(self) -> np.ndarray | None:
        """Forward the remaining unexecuted steps of the underlying VLA chunk."""
        return getattr(self._vla, "pending_chunk", None)

    @property
    def chunk_index(self) -> int:
        """Forward the underlying VLA's 1-based chunk counter."""
        return int(getattr(self._vla, "chunk_index", 0))

    @property
    def chunk_step(self) -> int:
        """Forward how many steps of the current chunk have been executed."""
        return int(getattr(self._vla, "chunk_step", 0))

    @property
    def last_inference_ms(self) -> float:
        """Forward the underlying VLA's last chunk inference time in milliseconds."""
        return float(getattr(self._vla, "last_inference_ms", 0.0))

    def _joint_summary(self, obs: dict[str, Any]) -> str:
        parts = [f"{j}={float(obs[f'{j}.pos']):.1f}" for j in JOINT_NAMES if f"{j}.pos" in obs]
        return ", ".join(parts)

    def _apply_plan(self, plan: DeepSeekPlan, t: float) -> None:
        self._history.append(plan.subtask)
        self._vla.set_instruction(plan.subtask, t=t)
        if self._on_phase is not None:
            detail = f"{plan.subtask} ({plan.reason})" if plan.reason else plan.subtask
            self._on_phase(t, "deepseek", detail)

    def _poll_pending(self, t: float) -> None:
        if self._pending_future is None or not self._pending_future.done():
            return
        fut = self._pending_future
        gen = self._pending_gen
        self._pending_future = None
        if gen != self._generation:
            return
        try:
            plan = fut.result()
            self._apply_plan(plan, t)
        except (OSError, ValueError, KeyError, RuntimeError, IndexError, TypeError, AttributeError) as exc:
            if self._on_phase is not None:
                self._on_phase(t, "deepseek", f"replan error (keeping previous): {exc}")

    def get_action(self, t: float) -> dict[str, float]:
        """Periodically replan with visual DeepSeek (non-blocking by default), then step SmolVLA."""
        if self._gripper_signals_provider is not None and self._servo_checker is not None:
            sig = self._gripper_signals_provider()
            self._last_servo_summary = self._servo_checker.update(sig["cmd"], sig["actual"], sig["force"]).summary()
        self._poll_pending(t)

        if t >= self._next_plan_t and self._pending_future is None:
            obs = self._obs_provider()
            cameras = {k: v.copy() for k, v in extract_camera_images(obs).items()}
            if self._last_projected_scene is not None:
                cameras["scene_projected"] = self._last_projected_scene.copy()
            joint_summary = self._joint_summary(obs)
            history_snapshot = list(self._history)
            self._next_plan_t = t + self._replan_interval_s

            if self._async_replan and self._executor is not None:
                self._pending_gen = self._generation
                self._pending_future = self._executor.submit(
                    self._planner.next_subtask,
                    task_instruction=self._task_instruction,
                    elapsed_s=t,
                    joint_summary=joint_summary,
                    history=history_snapshot,
                    camera_images=cameras,
                    servo_summary=self._last_servo_summary,
                )
            else:
                try:
                    plan = self._planner.next_subtask(
                        task_instruction=self._task_instruction,
                        elapsed_s=t,
                        joint_summary=joint_summary,
                        history=history_snapshot,
                        camera_images=cameras,
                        servo_summary=self._last_servo_summary,
                    )
                    self._apply_plan(plan, t)
                except (
                    OSError,
                    ValueError,
                    KeyError,
                    RuntimeError,
                    IndexError,
                    TypeError,
                    AttributeError,
                ) as exc:
                    if self._on_phase is not None:
                        self._on_phase(t, "deepseek", f"replan error (keeping previous): {exc}")

        return self._vla.get_action(t)
