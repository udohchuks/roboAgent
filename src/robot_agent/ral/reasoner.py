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

from robot_agent.ral.contracts import GraspState, Point2D, SkillKind, SupervisorDecision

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


_ASSIST_LEVELS: dict[str, float] = {
    "none": 0.0,
    "off": 0.0,
    "light": 0.25,
    "low": 0.25,
    "medium": 0.45,
    "med": 0.45,
    "strong": 0.65,
    "high": 0.65,
}

_PHASE_ALIASES: dict[str, SkillKind | None] = {
    "approach": SkillKind.APPROACH,
    "move_above": SkillKind.APPROACH,
    "lower": SkillKind.LOWER,
    "descend": SkillKind.LOWER,
    "close": SkillKind.CLOSE,
    "grasp": SkillKind.CLOSE,
    "grip": SkillKind.CLOSE,
    "lift": SkillKind.LIFT,
    "transfer": SkillKind.TRANSFER,
    "move_over_box": SkillKind.TRANSFER,
    "carry": SkillKind.TRANSFER,
    "place": SkillKind.LOWER_PLACE,
    "lower_place": SkillKind.LOWER_PLACE,
    "lower_into_box": SkillKind.LOWER_PLACE,
    "release": SkillKind.RELEASE,
    "open": SkillKind.RELEASE,
    "drop": SkillKind.RELEASE,
    "retreat": SkillKind.RETREAT,
    "back_off": SkillKind.RETREAT,
    "home": SkillKind.HOME,
    "go_home": SkillKind.HOME,
    "done": None,
    "complete": None,
    "finished": None,
}


def step_instruction_for(instruction: str, phase: SkillKind, item: str | None) -> str:
    """Format the exact subtask instruction string SmolVLA was trained on."""
    obj = item or "object"
    step_map = {
        SkillKind.APPROACH: f"Move above the {obj}.",
        SkillKind.LOWER: f"Lower to the {obj}.",
        SkillKind.CLOSE: "Close the gripper.",
        SkillKind.LIFT: "Lift.",
        SkillKind.TRANSFER: "Move over the box.",
        SkillKind.LOWER_PLACE: "Lower into the box.",
        SkillKind.RELEASE: "Open the gripper.",
        SkillKind.RETREAT: "Back off.",
        SkillKind.HOME: "Go home.",
    }
    return f"Task: {instruction} Step: {step_map[phase]}"


def parse_supervisor_decision(
    raw: str,
    items: list[str],
    servo_state: GraspState,
    *,
    default_item: str | None = None,
) -> SupervisorDecision:
    """Parse key-value supervisor lines from Molmo2-ER into a typed ``SupervisorDecision``."""
    fields: dict[str, str] = {}
    for line in raw.splitlines():
        cleaned = line.strip().strip("*` ")
        if ":" not in cleaned:
            continue
        k, v = cleaned.split(":", 1)
        key = re.sub(r"[^a-z_]", "", k.strip().lower())
        val = v.strip().strip("*` ")
        if key:
            fields[key] = val

    # Parse PHASE (constrained by verified hardware gripper state so 4B VLM cannot mix empty/carry phases)
    phase_str = re.sub(r"[^a-z_]", "", fields.get("phase", "").lower().replace(" ", "_").replace("-", "_"))
    phase_found = phase_str in _PHASE_ALIASES
    if phase_found:
        phase = _PHASE_ALIASES[phase_str]
    elif re.search(r"\bdone\b", raw.lower()):
        phase = None
    else:
        phase = SkillKind.LIFT if servo_state == GraspState.HOLDING else SkillKind.APPROACH

    if servo_state == GraspState.HOLDING:
        if phase not in (SkillKind.LIFT, SkillKind.TRANSFER, SkillKind.LOWER_PLACE, SkillKind.RELEASE):
            phase = SkillKind.TRANSFER
    else:
        if phase in (SkillKind.LIFT, SkillKind.TRANSFER, SkillKind.LOWER_PLACE, SkillKind.RELEASE):
            phase = SkillKind.APPROACH

    # Parse ITEM
    item_raw = fields.get("item", "").lower()
    item: str | None = None
    for cand in items:
        if re.search(rf"\b{re.escape(cand.lower())}\b", item_raw):
            item = cand
            break
    if item is None and item_raw not in ("none", "n/a", ""):
        for cand in items:
            if cand.lower() in item_raw:
                item = cand
                break
    if item is None and phase is not None:
        item = default_item if default_item in items else (items[0] if items else None)

    # Parse ASSIST
    assist_raw = re.sub(r"[^a-z0-9.]", "", fields.get("assist", "").lower())
    if assist_raw in _ASSIST_LEVELS:
        assist_alpha = _ASSIST_LEVELS[assist_raw]
    else:
        m_num = _NUM_RE.search(assist_raw)
        if m_num:
            assist_alpha = float(np.clip(float(m_num.group(0)), 0.0, 0.70))
        else:
            assist_alpha = 0.0 if phase in (SkillKind.CLOSE, SkillKind.RELEASE) else 0.35

    # Parse HEIGHT_CM
    m_h = _NUM_RE.search(fields.get("height_cm", fields.get("height", "")))
    if m_h:
        height_cm = float(np.clip(float(m_h.group(0)), 0.0, 15.0))
    else:
        height_cm = 10.0 if phase in (SkillKind.APPROACH, SkillKind.LIFT, SkillKind.TRANSFER, SkillKind.RETREAT) else 0.0

    # Parse DURATION_S
    m_d = _NUM_RE.search(fields.get("duration_s", fields.get("duration", "")))
    duration_s = float(np.clip(float(m_d.group(0)), 0.5, 3.0)) if m_d else 1.5

    return SupervisorDecision(
        phase=phase,
        item=item,
        assist_alpha=assist_alpha,
        height_cm=height_cm,
        duration_s=duration_s,
        raw=raw,
    )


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
        if camera == "wrist":
            from robot_agent.ral.interact_token import is_valid_wrist_point

            pts = [p for p in pts if is_valid_wrist_point(p, (w, h))]
        return (pts[0] if pts else None), raw

    def point_grasp_wrist_grid(
        self,
        item: str,
        wrist_rgb: np.ndarray,
        *,
        use_grid_overlay: bool = False,
    ) -> tuple[Point2D | None, str]:
        """Point to ``item`` in ``wrist_rgb`` with interior-margin validation.

        Queries Molmo2-ER on clean RGB by default so drawn yellow grid numbers never attract
        false clicks near the top/left border, while still parsing fallback ``(x, y)`` pairs
        and rejecting out-of-distribution border points outside the training margin.
        """
        from robot_agent.ral.interact_token import draw_wrist_grid, is_valid_wrist_point

        h, w = wrist_rgb.shape[:2]
        if use_grid_overlay:
            img = draw_wrist_grid(wrist_rgb, step=20)
            prompt = (
                f"This wrist camera view has a 0-100 coordinate grid (x left-to-right, y top-to-bottom). "
                f"Point to the exact grasp center of the {item}. "
                "Ignore the robot gripper fingers and other objects. "
                "If the item is not visible, reply NONE."
            )
        else:
            img = wrist_rgb
            prompt = (
                f"Point to the exact grasp center of the {item} in this wrist camera view. "
                "Ignore the robot gripper fingers and other objects. "
                "If the item is not clearly visible inside the view, reply NONE."
            )
        raw = self._ask([img], prompt, max_new_tokens=96)
        if re.search(r"\bnone\b", raw.lower()) and "<point" not in raw.lower():
            return None, raw
        pts = [p for p in parse_molmo2_points(raw, w, h, camera="wrist", label=item) if is_valid_wrist_point(p, (w, h))]
        if pts:
            return pts[0], raw
        # Fallback: parse plain "(x, y)" coordinates (0-1 normalized, 0-100 grid, or 0-1000).
        m_pair = re.search(r"(\d+(?:\.\d+)?)\s*[, ]\s*(\d+(?:\.\d+)?)", raw)
        if m_pair:
            rx, ry = float(m_pair.group(1)), float(m_pair.group(2))
            cand: Point2D | None = None
            if 0.0 <= rx <= 1.0 and 0.0 <= ry <= 1.0:
                cand = Point2D(u=rx * float(w), v=ry * float(h), camera="wrist", label=item)
            elif 0.0 <= rx <= 100.0 and 0.0 <= ry <= 100.0:
                cand = Point2D(u=(rx / 100.0) * float(w), v=(ry / 100.0) * float(h), camera="wrist", label=item)
            elif 0.0 <= rx <= 1000.0 and 0.0 <= ry <= 1000.0:
                cand = Point2D(u=(rx / 1000.0) * float(w), v=(ry / 1000.0) * float(h), camera="wrist", label=item)
            if is_valid_wrist_point(cand, (w, h)):
                return cand, raw
        return None, raw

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

    def supervise(
        self,
        instruction: str,
        scene_rgb: np.ndarray,
        wrist_rgb: np.ndarray,
        *,
        items: list[str],
        servo_state: GraspState,
        gripper_actual: float,
        gripper_force: float,
        ee_height_cm: float,
        target_xy_err_cm: float | None = None,
        target_z_above_cm: float | None = None,
        box_xy_err_cm: float | None = None,
        moved_cm: float | None = None,
        history: list[str] | None = None,
        default_item: str | None = None,
    ) -> SupervisorDecision:
        """Observe both live cameras + verified geometry & servo state to supervise SmolVLA."""
        hist_text = "\n".join(f"  - {h}" for h in (history or [])[-4:]) or "  - (episode start)"
        geom_parts = [f"ee_height={ee_height_cm:.1f}cm"]
        if target_xy_err_cm is not None:
            geom_parts.append(f"item_xy_err={target_xy_err_cm:.1f}cm")
        if target_z_above_cm is not None:
            geom_parts.append(f"z_above_item={target_z_above_cm:.1f}cm")
        if box_xy_err_cm is not None:
            geom_parts.append(f"box_xy_err={box_xy_err_cm:.1f}cm")
        if moved_cm is not None:
            geom_parts.append(f"last_move={moved_cm:.1f}cm")
        geom_line = ", ".join(geom_parts)

        if servo_state == GraspState.HOLDING:
            prompt = (
                "Image 1 is the overhead tabletop camera. Image 2 is the gripper wrist camera.\n"
                f"Task: {instruction}\n"
                f"Held item: {default_item or 'object'} (hardware servo CONFIRMS HOLDING, opening={gripper_actual:.0f}/100, force={gripper_force:.2f})\n"
                f"Verified 3D geometry (DA3 + FK): {geom_line}\n"
                f"Recent turns:\n{hist_text}\n\n"
                "You supervise SmolVLA while carrying the held item into the wooden box:\n"
                "- If ee_height < 8.5 cm: choose PHASE: LIFT, HEIGHT_CM: 11, ASSIST: medium.\n"
                "- Else if box_xy_err is unknown or > 3.5 cm: choose PHASE: TRANSFER, HEIGHT_CM: 11, ASSIST: medium (strong if last_move < 2 cm).\n"
                "- Else if ee_height > 5.0 cm: choose PHASE: PLACE, HEIGHT_CM: 3, ASSIST: medium.\n"
                "- Else (over the box and low): choose PHASE: RELEASE, HEIGHT_CM: 3, ASSIST: none.\n\n"
                "Reply with EXACTLY 5 lines:\n"
                "PHASE: <LIFT | TRANSFER | PLACE | RELEASE>\n"
                f"ITEM: {default_item or 'object'}\n"
                "ASSIST: <none | light | medium | strong>\n"
                "HEIGHT_CM: <2 to 14>\n"
                "DURATION_S: <0.8 to 2.0>"
            )
        else:
            prompt = (
                "Image 1 is the overhead tabletop camera. Image 2 is the gripper wrist camera.\n"
                f"Task: {instruction}\n"
                f"Requested items: {items}\n"
                f"Hardware gripper sensor: NOT HOLDING (state={servo_state.value}, opening={gripper_actual:.0f}/100)\n"
                f"Verified 3D geometry (DA3 + FK): {geom_line}\n"
                f"Recent turns:\n{hist_text}\n\n"
                "You supervise SmolVLA (controls arm + gripper) to pick ONE requested item still outside the wooden box:\n"
                "- If all requested items are already inside the wooden box: PHASE: DONE.\n"
                "- If item_xy_err is unknown or > 3.0 cm: PHASE: APPROACH, HEIGHT_CM: 10, ASSIST: medium (strong if last_move < 2 cm).\n"
                "- Else if z_above_item > 2.5 cm: PHASE: LOWER, HEIGHT_CM: 0, ASSIST: medium.\n"
                "- Else (aligned and low on the item): PHASE: CLOSE, HEIGHT_CM: 0, ASSIST: light.\n"
                "- If the last turn was CLOSE and stayed EMPTY, choose PHASE: APPROACH with ASSIST: strong to re-align.\n\n"
                "Reply with EXACTLY 5 lines:\n"
                "PHASE: <APPROACH | LOWER | CLOSE | DONE>\n"
                "ITEM: <exact item name from requested items, or none>\n"
                "ASSIST: <light | medium | strong>\n"
                "HEIGHT_CM: <0 to 12>\n"
                "DURATION_S: <0.8 to 2.0>"
            )
        raw = self._ask([scene_rgb, wrist_rgb], prompt, max_new_tokens=64)
        return parse_supervisor_decision(raw, items, servo_state, default_item=default_item)
