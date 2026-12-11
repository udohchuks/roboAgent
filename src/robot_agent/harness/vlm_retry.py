"""VLM-guided closed-loop grasp retry supervision using DeepSeek System 2.

Diagnoses failed grasps (e.g. ``servo=DROPPED``) by overlaying a labeled 0-100
coordinate grid on the saved pre-grasp wrist image so the VLM points directly to
the real target center (projected through exact camera rays) along with optional
clamped Z/yaw adjustments or a target-only query refinement.
"""

from __future__ import annotations

import json
import os
import re
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from robot_agent.leaders.deepseek import (
    DEFAULT_DEEPSEEK_BASE_URL,
    DEFAULT_DEEPSEEK_MODEL,
    encode_camera_jpeg_data_url,
)

_KNOWN_SCENE_OBJECTS = (
    "lemon",
    "strawberry",
    "plum",
    "peach",
    "pear",
    "marker",
    "padlock",
    "clamp",
    "foam",
    "brick",
    "sponge",
    "box",
)

_GRID_BOX_COLORS = (
    (0, 230, 100),
    (255, 180, 0),
    (0, 210, 255),
)

_RETRY_SYSTEM_PROMPT = (
    "You are System 2, the visual failure diagnostician for a 6-DOF SO-101 robot arm. "
    "A grasp attempt just failed. You see two annotated pre-grasp images:\n"
    "1. Overhead scene camera: green target box with a red crosshair at the aim point.\n"
    "2. Wrist camera overlaid with a 0-to-100 coordinate grid (u=0..100 left-to-right, "
    "v=0..100 top-to-bottom), a WHITE CROSSHAIR at gripper center (u=50, v=55), and detector box.\n"
    "IMPORTANT: Ignore any box sitting on the robot's own yellow gripper jaws in the "
    "lower corners of the wrist image.\n"
    "Diagnose why the grasp failed and point to the REAL target object's center on the 0-100 "
    "wrist grid so exact camera geometry can center the arm:\n"
    "- target_u_pct (5..95 or null) and target_v_pct (5..95 or null): pixel percentage location "
    "of the REAL target object's center in the wrist image if visible (preferred over cm guesses!).\n"
    "- dz_cm (-0.8 to 0.4): negative lowers the grasp closer to the table (e.g. -0.5 if jaws "
    "closed in air above the object); 0.0 if height was fine.\n"
    "- dyaw_deg (-90 to 90): 90 ONLY if jaws straddled the object's long side; otherwise 0.\n"
    "- query_override: short refined phrase describing ONLY the TARGET object (NEVER name a "
    "distractor or wrong object!), or null.\n"
    "Respond with strict JSON only:\n"
    '{"action": "retry"|"skip", "target_u_pct": <float|null>, "target_v_pct": <float|null>, '
    '"dz_cm": <float>, "dyaw_deg": <float>, "query_override": <string|null>, '
    '"reason": "<one short sentence>"}'
)


@dataclass(frozen=True)
class VLMRetryAdjustment:
    """Clamped spatial and query correction returned by DeepSeek for a failed grasp."""

    action: str = "retry"               # "retry" or "skip"
    target_u_pct: float | None = None   # 0..100 grid U of real target in wrist image
    target_v_pct: float | None = None   # 0..100 grid V of real target in wrist image
    shift_right_m: float = 0.0          # fallback wrist-camera right shift in metres
    shift_down_m: float = 0.0           # fallback wrist-camera down shift in metres
    dx_m: float = 0.0                   # world X shift in metres
    dy_m: float = 0.0                   # world Y shift in metres
    dz_m: float = 0.0                   # grasp Z shift in metres (negative = lower)
    dyaw_rad: float = 0.0               # jaw rotation delta in radians
    query_override: str | None = None   # optional refined detector prompt for target only
    reason: str = "fallback"


def draw_som_grid(
    image_rgb: np.ndarray,
    candidates: list[dict[str, Any]] | None = None,
    *,
    show_crosshair: bool = False,
) -> np.ndarray:
    """Overlay a 0-100 labeled coordinate grid and optional detector boxes onto an RGB image."""
    img = image_rgb.copy()
    h, w = img.shape[:2]
    overlay = img.copy()
    for pct in (20, 40, 60, 80):
        x = round(w * pct / 100.0)
        y = round(h * pct / 100.0)
        cv2.line(overlay, (x, 0), (x, h), (220, 220, 220), 1)
        cv2.line(overlay, (0, y), (w, y), (220, 220, 220), 1)
    cv2.addWeighted(overlay, 0.35, img, 0.65, 0.0, img)
    for pct in (20, 40, 60, 80):
        x = round(w * pct / 100.0)
        y = round(h * pct / 100.0)
        cv2.putText(img, str(pct), (x + 2, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(img, str(pct), (3, y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    if show_crosshair:
        cv2.drawMarker(img, (w // 2, int(h * 0.55)), (255, 255, 255), cv2.MARKER_CROSS, 26, 2)
    for idx, det in enumerate(candidates or []):
        x1, y1, x2, y2 = [int(v) for v in det["box_xyxy"]]
        col = _GRID_BOX_COLORS[idx % len(_GRID_BOX_COLORS)]
        cv2.rectangle(img, (x1, y1), (x2, y2), col, 2)
    return img


def sanitize_query_override(query_override: Any, target_label: str | None) -> str | None:
    """Keep query_override only if it describes target_label and never a different scene item."""
    if not isinstance(query_override, str):
        return None
    cleaned = query_override.strip()
    if not cleaned:
        return None
    if not target_label:
        return cleaned
    low_q = cleaned.lower()
    target_tokens = set(re.findall(r"[a-z]+", target_label.lower()))
    for word in _KNOWN_SCENE_OBJECTS:
        if word in target_tokens:
            continue
        if re.search(rf"\b{re.escape(word)}\b", low_q):
            return None
    return cleaned


def wrist_shift_to_world_xy(
    cam_rot: np.ndarray,
    shift_right_m: float,
    shift_down_m: float,
) -> tuple[float, float]:
    """Project a wrist-camera image shift (right, down) onto horizontal world (dx, dy)."""
    r_mat = np.asarray(cam_rot, dtype=np.float64).reshape(3, 3)
    right_xy = r_mat[:2, 0].copy()
    down_xy = -r_mat[:2, 1].copy()
    rn = float(np.linalg.norm(right_xy))
    dn = float(np.linalg.norm(down_xy))
    if rn > 1e-6:
        right_xy /= rn
    if dn > 1e-6:
        down_xy /= dn
    delta_xy = float(shift_right_m) * right_xy + float(shift_down_m) * down_xy
    return float(delta_xy[0]), float(delta_xy[1])


def annotate_retry_images(
    scene_rgb: np.ndarray,
    wrist_rgb: np.ndarray,
    scene_box: dict[str, Any] | None,
    wrist_box: dict[str, Any] | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Draw detection boxes and center crosshairs so the VLM can inspect alignment directly."""
    s = scene_rgb.copy()
    w = wrist_rgb.copy()
    if scene_box is not None:
        x1, y1, x2, y2 = [int(v) for v in scene_box["box_xyxy"]]
        cv2.rectangle(s, (x1, y1), (x2, y2), (0, 230, 100), 2)
        cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
        cv2.drawMarker(s, (cx, cy), (255, 40, 40), cv2.MARKER_CROSS, 18, 2)
    h, ww = w.shape[:2]
    cv2.drawMarker(w, (ww // 2, int(h * 0.55)), (255, 255, 255), cv2.MARKER_CROSS, 24, 2)
    if wrist_box is not None:
        x1, y1, x2, y2 = [int(v) for v in wrist_box["box_xyxy"]]
        cv2.rectangle(w, (x1, y1), (x2, y2), (255, 210, 0), 2)
    return s, w


def _extract_json_obj(raw_text: str) -> dict[str, Any]:
    cleaned = raw_text.strip()
    m = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if not m:
        raise ValueError(f"No JSON object found in VLM response: {cleaned[:120]}")
    return json.loads(m.group(0))


def _project_shifts(
    obj: dict[str, Any],
    *,
    wrist_cam_rot: np.ndarray | None,
    max_xy_cm: float,
) -> tuple[float, float, float, float]:
    sr_cm = float(np.clip(float(obj.get("shift_wrist_right_cm", 0.0)), -max_xy_cm, max_xy_cm))
    sd_cm = float(np.clip(float(obj.get("shift_wrist_down_cm", 0.0)), -max_xy_cm, max_xy_cm))
    if wrist_cam_rot is not None and (abs(sr_cm) > 1e-6 or abs(sd_cm) > 1e-6):
        dx_m, dy_m = wrist_shift_to_world_xy(wrist_cam_rot, sr_cm / 100.0, sd_cm / 100.0)
        dx_m = float(np.clip(dx_m, -max_xy_cm / 100.0, max_xy_cm / 100.0))
        dy_m = float(np.clip(dy_m, -max_xy_cm / 100.0, max_xy_cm / 100.0))
    else:
        dx_m = float(np.clip(float(obj.get("dx_cm", 0.0)), -max_xy_cm, max_xy_cm)) / 100.0
        dy_m = float(np.clip(float(obj.get("dy_cm", 0.0)), -max_xy_cm, max_xy_cm)) / 100.0
    return sr_cm / 100.0, sd_cm / 100.0, dx_m, dy_m


def _opt_pct(val: Any) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if not (2.0 <= f <= 98.0):
        return None
    return f


def parse_retry_json(
    raw_text: str,
    *,
    wrist_cam_rot: np.ndarray | None = None,
    target_label: str | None = None,
    max_xy_cm: float = 1.5,
    min_dz_cm: float = -0.8,
    max_dz_cm: float = 0.4,
    max_dyaw_deg: float = 90.0,
) -> VLMRetryAdjustment:
    """Parse and safely clamp DeepSeek's JSON retry adjustment."""
    obj = _extract_json_obj(raw_text)
    action = str(obj.get("action", "retry")).strip().lower()
    if action not in ("retry", "skip"):
        action = "retry"
    tu = _opt_pct(obj.get("target_u_pct"))
    tv = _opt_pct(obj.get("target_v_pct"))
    if (tu is None) != (tv is None):
        tu = tv = None
    sr_m, sd_m, dx_m, dy_m = _project_shifts(obj, wrist_cam_rot=wrist_cam_rot, max_xy_cm=max_xy_cm)
    dz_cm = float(np.clip(float(obj.get("dz_cm", 0.0)), min_dz_cm, max_dz_cm))
    dyaw_deg = float(np.clip(float(obj.get("dyaw_deg", 0.0)), -max_dyaw_deg, max_dyaw_deg))
    query_override = sanitize_query_override(obj.get("query_override"), target_label)
    reason = str(obj.get("reason", "")).strip() or "vlm adjustment"
    return VLMRetryAdjustment(
        action=action,
        target_u_pct=tu,
        target_v_pct=tv,
        shift_right_m=sr_m,
        shift_down_m=sd_m,
        dx_m=dx_m,
        dy_m=dy_m,
        dz_m=dz_cm / 100.0,
        dyaw_rad=float(np.deg2rad(dyaw_deg)),
        query_override=query_override,
        reason=reason,
    )


class VLMRetryAdvisor:
    """Multimodal DeepSeek System 2 visual failure diagnostician using a 0-100 wrist grid."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        timeout_s: float = 20.0,
        transport: Callable[[str, dict[str, str], dict[str, Any]], dict[str, Any]] | None = None,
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
        self._transport = transport

    @property
    def available(self) -> bool:
        return bool(self._api_key) or self._transport is not None

    def _call_vlm(
        self,
        system_prompt: str,
        user_content: list[dict[str, Any]],
        *,
        max_tokens: int = 260,
    ) -> str:
        payload = {
            "model": self._model,
            "temperature": 0.1,
            "max_tokens": max_tokens,
            "thinking": {"type": "disabled"},
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
        }
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self._api_key}",
        }
        url = f"{self._base_url}/v1/chat/completions"
        if self._transport is not None:
            resp = self._transport(url, headers, payload)
        else:
            req = urllib.request.Request(
                url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST"
            )
            with urllib.request.urlopen(req, timeout=self._timeout_s) as r:
                resp = json.loads(r.read().decode("utf-8"))
        return str(resp["choices"][0]["message"]["content"])

    def advise(
        self,
        *,
        target_label: str,
        attempt: int,
        failure_reason: str,
        scene_rgb: np.ndarray,
        wrist_rgb: np.ndarray,
        scene_box: dict[str, Any] | None = None,
        wrist_box: dict[str, Any] | None = None,
        wrist_cam_rot: np.ndarray | None = None,
        est_height_cm: float | None = None,
        prev_adjustments: list[dict[str, Any]] | None = None,
    ) -> VLMRetryAdjustment:
        """Ask DeepSeek to visually diagnose the failed attempt using a 0-100 wrist grid."""
        fallback = VLMRetryAdjustment(
            action="retry",
            dz_m=-0.004 if attempt == 1 else -0.006,
            dyaw_rad=0.0 if attempt == 1 else float(np.pi / 2.0),
            reason="heuristic fallback (no VLM key or call error)",
        )
        if not self.available:
            return fallback

        ann_s, _ = annotate_retry_images(scene_rgb, wrist_rgb, scene_box, None)
        ann_w = draw_som_grid(
            wrist_rgb, [wrist_box] if wrist_box is not None else [], show_crosshair=True
        )
        summary = {
            "target": target_label,
            "failed_attempt": attempt,
            "failure_reason": failure_reason,
            "est_object_height_cm": None if est_height_cm is None else round(est_height_cm, 2),
            "scene_box": scene_box,
            "wrist_box": wrist_box,
            "previous_adjustments": prev_adjustments or [],
        }
        user_content = [
            {"type": "text", "text": f"Grasp failure telemetry:\n{json.dumps(summary, indent=2)}"},
            {"type": "text", "text": "Pre-grasp overhead scene camera:"},
            {"type": "image_url", "image_url": {"url": encode_camera_jpeg_data_url(ann_s)}},
            {"type": "text", "text": "Pre-grasp wrist camera (0-100 grid, WHITE CROSSHAIR=gripper):"},
            {"type": "image_url", "image_url": {"url": encode_camera_jpeg_data_url(ann_w)}},
        ]
        try:
            content = self._call_vlm(_RETRY_SYSTEM_PROMPT, user_content)
            return parse_retry_json(
                content, wrist_cam_rot=wrist_cam_rot, target_label=target_label
            )
        except (OSError, RuntimeError, ValueError, KeyError, json.JSONDecodeError) as exc:
            return VLMRetryAdjustment(
                action=fallback.action,
                dz_m=fallback.dz_m,
                dyaw_rad=fallback.dyaw_rad,
                reason=f"fallback:{exc}",
            )
