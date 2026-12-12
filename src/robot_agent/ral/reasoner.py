"""Local System 2 embodied reasoner backed by allenai/Molmo2-ER (4B, Apache 2.0).

Provides three zero-hardcoding visual reasoning skills using native 0-1000
Molmo2 pointing tags (``<points coords="...">``):
1. ``plan_next``: inspects the scene + instruction to pick the next item (or DONE).
2. ``point_grasp``: points directly to the target object on ``scene`` or ``wrist``.
3. ``point_place``: points directly to a free empty spot inside the container.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

import numpy as np

from robot_agent.ral.contracts import Point2D

DEFAULT_MOLMO_ER_MODEL = "allenai/Molmo2-ER"

_COORD_ATTR_RE = re.compile(r'<(?:points|tracks)[^>]*?\bcoords="([^"]+)"', flags=re.IGNORECASE)
_NUM_RE = re.compile(r"\d+(?:\.\d+)?")
_POINT_TAG_RE = re.compile(r"<point\b([^>]+)>", flags=re.IGNORECASE)
_X_ATTR_RE = re.compile(r'\bx\d*="([0-9.]+)"', flags=re.IGNORECASE)
_Y_ATTR_RE = re.compile(r'\by\d*="([0-9.]+)"', flags=re.IGNORECASE)


def parse_molmo2_points(
    text: str,
    width: int,
    height: int,
    *,
    camera: str = "scene",
    label: str = "",
) -> list[Point2D]:
    """Parse Molmo2-ER ``<points coords="...">`` (0-1000 scale) into pixel ``Point2D``s.

    Handles all official Molmo2 coordinate group layouts:
    - 2 tokens per segment: ``x y``
    - 3k tokens per segment: ``id x y [id x y ...]``
    - 3k+1 tokens per segment (official Molmo2-ER): ``frame_or_img id x y [id x y ...]``
    Also falls back to order-independent ``<point x="..." y="...">`` tags.
    """
    pts: list[Point2D] = []
    for m in _COORD_ATTR_RE.finditer(text):
        for seg in m.group(1).split(";"):
            nums = [float(v) for v in _NUM_RE.findall(seg)]
            n = len(nums)
            pairs: list[tuple[float, float]] = []
            if n == 2:
                pairs.append((nums[0], nums[1]))
            elif n >= 3 and n % 3 == 0:
                for i in range(0, n, 3):
                    pairs.append((nums[i + 1], nums[i + 2]))
            elif n >= 4 and n % 3 == 1:
                # Leading image/frame/timestamp token followed by (id, x, y) triples
                for i in range(1, n, 3):
                    pairs.append((nums[i + 1], nums[i + 2]))
            for rx, ry in pairs:
                if 0.0 <= rx <= 1000.0 and 0.0 <= ry <= 1000.0:
                    pts.append(
                        Point2D(
                            u=(rx / 1000.0) * float(width),
                            v=(ry / 1000.0) * float(height),
                            camera=camera,
                            label=label,
                        )
                    )
    if pts:
        return pts

    # Fallback for Molmo1-style <point x=".." y=".."> (0-100 percent scale, order-independent)
    for tag in _POINT_TAG_RE.finditer(text):
        attrs = tag.group(1)
        xs = [float(v) for v in _X_ATTR_RE.findall(attrs)]
        ys = [float(v) for v in _Y_ATTR_RE.findall(attrs)]
        for rx, ry in zip(xs, ys):
            scale = 1000.0 if (rx > 100.0 or ry > 100.0) else 100.0
            if 0.0 <= rx <= scale and 0.0 <= ry <= scale:
                pts.append(
                    Point2D(
                        u=(rx / scale) * float(width),
                        v=(ry / scale) * float(height),
                        camera=camera,
                        label=label,
                    )
                )
    return pts


def parse_instruction_items(instruction: str) -> list[str]:
    """Extract requested item names purely from the plain-English instruction text."""
    m = re.search(
        r"(?:pack|put|place|move)\s+(.*?)\s+(?:into|in|to)\s+the\s+(?:box|bin|basket|container)",
        instruction,
        flags=re.IGNORECASE,
    )
    if not m:
        return []
    parts = re.split(r",|\band\b", m.group(1))
    items: list[str] = []
    for raw in parts:
        cleaned = re.sub(r"^\s*(the|a|an)\s+", "", raw.strip().lower()).strip(" .")
        if cleaned and cleaned not in items:
            items.append(cleaned)
    return items


class Molmo2ERReasoner:
    """Local HuggingFace ``allenai/Molmo2-ER`` embodied planner and spatial pointer."""

    def __init__(
        self,
        *,
        model_id: str = DEFAULT_MOLMO_ER_MODEL,
        device: str = "auto",
        generate_override: Callable[[list[np.ndarray], str], str] | None = None,
    ) -> None:
        self.model_id = model_id
        self._device = device
        self._dtype: Any = None
        self._generate_override = generate_override
        self._processor: Any = None
        self._model: Any = None

    def _ensure_loaded(self) -> None:
        if self._model is not None or self._generate_override is not None:
            return
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        from transformers.models.auto.configuration_auto import CONFIG_MAPPING

        dev = ("cuda" if torch.cuda.is_available() else "cpu") if self._device == "auto" else self._device
        self._device = dev
        if str(dev).startswith("cuda"):
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            dtype = torch.float32
        self._dtype = dtype

        # Prefer native transformers 5.x molmo2 support; use trust_remote_code on 4.x
        has_native_molmo2 = "molmo2" in CONFIG_MAPPING
        trust_remote = not has_native_molmo2
        self._processor = AutoProcessor.from_pretrained(self.model_id, trust_remote_code=trust_remote)
        try:
            model = AutoModelForImageTextToText.from_pretrained(
                self.model_id, trust_remote_code=trust_remote, dtype=dtype
            )
        except TypeError:
            model = AutoModelForImageTextToText.from_pretrained(
                self.model_id, trust_remote_code=trust_remote, torch_dtype=dtype
            )
        self._model = model.to(dev).eval()

    def _ask(self, images: list[np.ndarray], prompt: str, *, max_new_tokens: int = 128) -> str:
        if self._generate_override is not None:
            return str(self._generate_override(images, prompt))
        import torch
        from PIL import Image

        self._ensure_loaded()
        content: list[dict[str, Any]] = [
            {"type": "image", "image": Image.fromarray(np.asarray(im, dtype=np.uint8))}
            for im in images
        ]
        content.append({"type": "text", "text": prompt})
        messages = [{"role": "user", "content": content}]
        raw_inputs = self._processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )
        inputs = {
            k: (v.to(self._device) if isinstance(v, torch.Tensor) else v)
            for k, v in raw_inputs.items()
        }
        with torch.inference_mode():
            if str(self._device).startswith("cuda") and self._dtype in (torch.bfloat16, torch.float16):
                with torch.autocast(device_type="cuda", dtype=self._dtype):
                    out_ids = self._model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
            else:
                out_ids = self._model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        trimmed = out_ids[0, inputs["input_ids"].shape[-1] :]
        return str(self._processor.decode(trimmed, skip_special_tokens=True)).strip()

    def plan_next(
        self,
        instruction: str,
        scene_rgb: np.ndarray,
        remaining: list[str],
        packed: list[str],
    ) -> tuple[str | None, str]:
        """Choose the next remaining item visible outside the container, or None when done."""
        if not remaining:
            return None, "all items packed"
        prompt = (
            f"Task: {instruction}\n"
            f"Already packed: {packed or 'none'}.\n"
            f"Remaining candidate items: {remaining}.\n"
            "Look at the overhead tabletop image. Which ONE item from the remaining list is "
            "clearly visible on the table outside the container and easiest to pick next? "
            "Reply with ONLY the exact item name from the remaining list, or DONE if all are "
            "already inside the container."
        )
        raw = self._ask([scene_rgb], prompt, max_new_tokens=32)
        lines = [ln.strip().lower() for ln in raw.splitlines() if ln.strip()]
        tail = lines[-1] if lines else raw.lower()
        if re.search(r"\bdone\b", tail) and not any(
            re.search(rf"\b{re.escape(item.lower())}\b", tail) for item in remaining
        ):
            return None, raw
        # Prefer exact/word-boundary match on the final line first, then full response
        for candidate_text in (tail, raw.lower()):
            for item in remaining:
                if re.search(rf"\b{re.escape(item.lower())}\b", candidate_text):
                    return item, raw
        return remaining[0], f"fallback({raw[:60]})"

    def point_grasp(
        self,
        item: str,
        rgb: np.ndarray,
        *,
        camera: str = "scene",
        attempt: int = 1,
    ) -> tuple[Point2D | None, str]:
        """Point directly to the best graspable center of ``item`` in ``scene`` or ``wrist``."""
        h, w = rgb.shape[:2]
        if camera == "wrist":
            prompt = (
                f"Point to the best grasp center of the {item} in this wrist camera view. "
                "Ignore the robot gripper fingers and other objects. "
                "If the target is not visible, reply NONE."
            )
        else:
            retry_note = " (previous grasp missed; look closely at the exact center)" if attempt > 1 else ""
            prompt = (
                f"Point to the {item} sitting on the tabletop outside the container"
                f"{retry_note}. Ignore the robot arm and anything already inside the container. "
                "If it is not visible outside the container, reply NONE."
            )
        raw = self._ask([rgb], prompt, max_new_tokens=96)
        if re.search(r"\bnone\b", raw.lower()) and "<point" not in raw.lower():
            return None, raw
        pts = parse_molmo2_points(raw, w, h, camera=camera, label=item)
        return (pts[0] if pts else None), raw

    def point_place(self, item: str, scene_rgb: np.ndarray) -> tuple[Point2D | None, str]:
        """Point to an empty free interior spot inside the container for placing ``item``."""
        h, w = scene_rgb.shape[:2]
        prompt = (
            f"Point to an empty open spot inside the open container where the {item} "
            "can be placed cleanly without hitting the walls or other items."
        )
        raw = self._ask([scene_rgb], prompt, max_new_tokens=96)
        pts = parse_molmo2_points(raw, w, h, camera="scene", label="place_interior")
        if not pts:
            return None, raw
        if len(pts) == 1:
            return pts[0], raw
        # When multiple candidate free spots are emitted, pick the one closest to their median
        uvs = np.array([[p.u, p.v] for p in pts], dtype=np.float64)
        med = np.median(uvs, axis=0)
        best_idx = int(np.argmin(np.linalg.norm(uvs - med[None, :], axis=1)))
        return pts[best_idx], raw
