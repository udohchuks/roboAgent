"""Native HuggingFace Qwen3-VL / Qwen2.5-VL open-vocabulary object grounder and pointer.

Implements the same ``detect`` and ``detect_single`` interface as
``GroundingDINOTool`` so any evaluation script can swap detectors with a single flag,
while leveraging Qwen3-VL's native 0-1000 ``bbox_2d`` and ``point_2d`` grounding heads.
"""

from __future__ import annotations

import json
import re
from typing import Any

import numpy as np

from robot_agent.perception.gdino import Detection, ObjectMemory

DEFAULT_QWENVL_MODEL = "Qwen/Qwen3-VL-4B-Instruct"


def parse_qwen_grounding_json(
    raw_text: str,
    width: int,
    height: int,
    *,
    label: str,
    camera: str,
    t: float,
) -> list[Detection]:
    """Parse Qwen3-VL JSON grounding output (0-1000 normalized ``bbox_2d`` / ``point_2d``)."""
    cleaned = raw_text.strip()
    m = re.search(r"(\[.*\]|\{.*\})", cleaned, flags=re.DOTALL)
    if not m:
        return []
    try:
        parsed = json.loads(m.group(1))
    except json.JSONDecodeError:
        return []
    items = parsed if isinstance(parsed, list) else [parsed]
    dets: list[Detection] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        if item.get("found") is False:
            continue
        bbox = item.get("bbox_2d")
        pt = item.get("point_2d")
        if isinstance(bbox, list) and len(bbox) == 4:
            x1, y1, x2, y2 = (float(v) for v in bbox)
            # Qwen3-VL uses 0..1000 normalized coordinates
            if max(abs(x1), abs(y1), abs(x2), abs(y2)) <= 1000.5:
                x1 = x1 * width / 1000.0
                x2 = x2 * width / 1000.0
                y1 = y1 * height / 1000.0
                y2 = y2 * height / 1000.0
            x1, x2 = max(0.0, min(x1, x2)), min(float(width), max(x1, x2))
            y1, y2 = max(0.0, min(y1, y2)), min(float(height), max(y1, y2))
            area = (x2 - x1) * (y2 - y1)
            if area < 36.0 or area > 0.70 * float(width * height):
                continue
            cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
            if isinstance(pt, list) and len(pt) == 2:
                px, py = float(pt[0]), float(pt[1])
                if max(abs(px), abs(py)) <= 1000.5:
                    px, py = px * width / 1000.0, py * height / 1000.0
                if x1 <= px <= x2 and y1 <= py <= y2:
                    cx, cy = px, py
            lbl = str(item.get("label", label)).strip().lower() or label.strip().lower()
            score = float(item.get("confidence", 0.90))
            dets.append(
                Detection(
                    label=lbl,
                    score=float(np.clip(score, 0.05, 0.99)),
                    box_xyxy=(x1, y1, x2, y2),
                    center_xy=(cx, cy),
                    camera=camera,
                    t=t,
                )
            )
        elif isinstance(pt, list) and len(pt) == 2:
            px, py = float(pt[0]), float(pt[1])
            if max(abs(px), abs(py)) <= 1000.5:
                px, py = px * width / 1000.0, py * height / 1000.0
            if 0.0 <= px <= width and 0.0 <= py <= height:
                half = 24.0
                x1, y1 = max(0.0, px - half), max(0.0, py - half)
                x2, y2 = min(float(width), px + half), min(float(height), py + half)
                lbl = str(item.get("label", label)).strip().lower() or label.strip().lower()
                dets.append(
                    Detection(
                        label=lbl,
                        score=0.85,
                        box_xyxy=(x1, y1, x2, y2),
                        center_xy=(px, py),
                        camera=camera,
                        t=t,
                    )
                )
    return dets


class Qwen3VLGrounder:
    """Lazy-loaded Qwen3-VL native 2D object grounder and pixel pointer."""

    def __init__(
        self,
        *,
        model_id: str = DEFAULT_QWENVL_MODEL,
        device: str = "auto",
        max_age_s: float = 8.0,
        generate_override: Any = None,
    ) -> None:
        self._model_id = model_id
        self._device = device
        self._generate_override = generate_override
        self._processor: Any = None
        self._model: Any = None
        self.memory = ObjectMemory(max_age_s=max_age_s)

    def _ensure_loaded(self) -> None:
        if self._model is not None or self._generate_override is not None:
            return
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        dev = (
            ("cuda" if torch.cuda.is_available() else "cpu")
            if self._device == "auto"
            else self._device
        )
        self._device = dev
        self._processor = AutoProcessor.from_pretrained(self._model_id)
        dtype = torch.bfloat16 if dev == "cuda" else torch.float32
        self._model = (
            AutoModelForImageTextToText.from_pretrained(self._model_id, dtype=dtype)
            .to(dev)
            .eval()
        )

    def _run_vlm(self, image: np.ndarray, prompt: str, *, max_new_tokens: int = 128) -> str:
        if self._generate_override is not None:
            return str(self._generate_override(image, prompt))
        import torch
        from PIL import Image

        self._ensure_loaded()
        pil = Image.fromarray(np.asarray(image, dtype=np.uint8))
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": pil},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        inputs = self._processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self._device)
        with torch.inference_mode():
            out_ids = self._model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )
        trimmed = out_ids[0][inputs["input_ids"].shape[-1] :]
        return str(self._processor.decode(trimmed, skip_special_tokens=True))

    def detect_single(
        self,
        image: np.ndarray,
        query: str,
        *,
        camera: str = "scene",
        t: float = 0.0,
    ) -> dict[str, Any] | None:
        h, w = image.shape[:2]
        q = query.strip().lower()
        if camera == "wrist":
            prompt = (
                f"Find the '{q}' in this wrist-mounted robot gripper camera view. "
                "Ignore the robot's own yellow gripper jaws in the corners of the image and "
                "ignore other objects. If the object is visible (even partially), output its "
                "tight 0-1000 normalized bounding box and center point as strict JSON: "
                '{"found": true, "bbox_2d": [x1, y1, x2, y2], "point_2d": [x, y]}. '
                'Only output {"found": false} if the object is completely absent.'
            )
        elif q == "box":
            prompt = (
                "Find the open brown/cardboard box on the table. Output its tight 0-1000 "
                "normalized bounding box and open interior center point as strict JSON: "
                '{"found": true, "bbox_2d": [x1, y1, x2, y2], "point_2d": [x, y]}.'
            )
        else:
            prompt = (
                f"Find the '{q}' on the tabletop (ignore the robot arm, the cardboard box, and "
                "other items). Even if the object is small, output its tight 0-1000 normalized "
                "bounding box and center point as strict JSON: "
                '{"found": true, "bbox_2d": [x1, y1, x2, y2], "point_2d": [x, y]}. '
                'Only output {"found": false} if it is genuinely not on the table.'
            )
        raw = self._run_vlm(image, prompt, max_new_tokens=96)
        dets = parse_qwen_grounding_json(raw, w, h, label=q, camera=camera, t=t)
        if not dets:
            return None
        best = dets[0]
        self.memory.update([best], t=t)
        return {
            "label": q,
            "camera": camera,
            "score": round(best.score, 2),
            "center_px": [round(best.center_xy[0], 1), round(best.center_xy[1], 1)],
            "box_xyxy": [round(v, 1) for v in best.box_xyxy],
            "t": round(t, 2),
        }

    def detect(
        self,
        image: np.ndarray,
        queries: list[str],
        *,
        camera: str = "scene",
        t: float = 0.0,
    ) -> list[dict[str, Any]]:
        h, w = image.shape[:2]
        clean_q = [q.strip().lower() for q in queries if q.strip()]
        prompt = (
            f"Locate each visible tabletop object from this list: {clean_q}. "
            "Ignore the robot arm. Return strict JSON array using 0-1000 normalized coordinates: "
            '[{"label": "<name>", "bbox_2d": [x1, y1, x2, y2], "point_2d": [x, y]}]'
        )
        raw = self._run_vlm(image, prompt, max_new_tokens=220)
        dets = parse_qwen_grounding_json(raw, w, h, label="", camera=camera, t=t)
        self.memory.update(dets, t=t)
        return self.memory.summary(t=t, camera=camera)


class HybridGrounder:
    """Primary semantic VLM grounder (Qwen3-VL) with fine-tuned detector fallback on misses."""

    def __init__(self, primary: Any, fallback: Any) -> None:
        self.primary = primary
        self.fallback = fallback

    def detect_single(
        self,
        image: np.ndarray,
        query: str,
        *,
        camera: str = "scene",
        t: float = 0.0,
    ) -> dict[str, Any] | None:
        det = self.primary.detect_single(image, query, camera=camera, t=t)
        if det is not None:
            return det
        return self.fallback.detect_single(image, query, camera=camera, t=t)

    def detect(
        self,
        image: np.ndarray,
        queries: list[str],
        *,
        camera: str = "scene",
        t: float = 0.0,
    ) -> list[dict[str, Any]]:
        dets = self.primary.detect(image, queries, camera=camera, t=t)
        if dets:
            return dets
        return self.fallback.detect(image, queries, camera=camera, t=t)
