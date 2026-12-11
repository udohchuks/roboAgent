"""Grounding DINO tiny perception tool + multi-frame object memory for System 2."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

DEFAULT_GDINO_MODEL = "IDEA-Research/grounding-dino-tiny"

@dataclass(frozen=True)
class Detection:
    label: str
    score: float
    box_xyxy: tuple[float, float, float, float]
    center_xy: tuple[float, float]
    camera: str
    t: float

class ObjectMemory:
    """Multi-frame object memory so a 1-frame detection miss does not erase an object."""
    def __init__(self, max_age_s: float = 8.0) -> None:
        self._max_age_s = float(max_age_s)
        self._tracks: dict[tuple[str, str], tuple[Detection, int]] = {}

    def update(self, detections: list[Detection], t: float) -> None:
        for d in detections:
            key = (d.camera, d.label)
            prev = self._tracks.get(key)
            hits = (prev[1] + 1) if prev is not None else 1
            if prev is None or d.score >= prev[0].score or (t - prev[0].t) > 1.0:
                self._tracks[key] = (d, hits)
        self._prune(t)

    def _prune(self, t: float) -> None:
        for k in [k for k, (d, _) in self._tracks.items() if (t - d.t) > self._max_age_s]:
            del self._tracks[k]

    def summary(self, t: float, camera: str | None = None) -> list[dict[str, Any]]:
        self._prune(t)
        return [
            {"label": d.label, "camera": cam, "score": round(d.score, 2),
             "center_px": [round(d.center_xy[0], 1), round(d.center_xy[1], 1)],
             "box_xyxy": [round(v, 1) for v in d.box_xyxy],
             "age_s": round(max(0.0, t - d.t), 1), "hits": hits}
            for (cam, _), (d, hits) in sorted(self._tracks.items())
            if camera is None or cam == camera
        ]

class GroundingDINOTool:
    """Lazy-loaded Grounding DINO tiny detector (zero-shot or fine-tuned) for System 2."""
    def __init__(self, *, model_id: str = DEFAULT_GDINO_MODEL, device: str = "auto",
                 box_threshold: float = 0.25, text_threshold: float = 0.25,
                 max_age_s: float = 8.0, detector_override: Any = None) -> None:
        self._model_id, self._device = model_id, device
        self._box_threshold, self._text_threshold = float(box_threshold), float(text_threshold)
        self._detector_override, self._processor, self._model = detector_override, None, None
        self.memory = ObjectMemory(max_age_s=max_age_s)

    def _ensure_loaded(self) -> None:
        if self._model is not None or self._detector_override is not None: return
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        dev = ("cuda" if torch.cuda.is_available() else "cpu") if self._device == "auto" else self._device
        self._device = dev
        self._processor = AutoProcessor.from_pretrained(self._model_id)
        self._model = AutoModelForZeroShotObjectDetection.from_pretrained(self._model_id).to(dev).eval()

    def _infer(self, image: np.ndarray, queries: list[str], *, camera: str, t: float) -> list[Detection]:
        if self._detector_override is not None:
            return list(self._detector_override(image, queries, camera, t))
        import torch
        from PIL import Image
        self._ensure_loaded()
        text = ". ".join(q.strip().lower() for q in queries if q.strip()) + "."
        pil = Image.fromarray(np.asarray(image, dtype=np.uint8))
        w, h = pil.size
        inputs = self._processor(images=pil, text=text, return_tensors="pt").to(self._device)
        with torch.inference_mode():
            outputs = self._model(**inputs)
        res = self._processor.post_process_grounded_object_detection(
            outputs, inputs.input_ids, threshold=self._box_threshold,
            text_threshold=self._text_threshold, target_sizes=[(h, w)],
        )[0]
        raw_labels = res.get("text_labels", res["labels"])
        dets: list[Detection] = []
        for b, sc, lbl in zip(res["boxes"], res["scores"], raw_labels):
            x1, y1, x2, y2 = (float(v) for v in b.tolist())
            area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
            if area < 36.0 or area > 0.65 * float(w * h): continue
            dets.append(Detection(label=str(lbl).strip(), score=float(sc),
                                  box_xyxy=(x1, y1, x2, y2), center_xy=((x1+x2)/2.0, (y1+y2)/2.0),
                                  camera=camera, t=t))
        return dets

    def detect(self, image: np.ndarray, queries: list[str], *, camera: str = "scene", t: float = 0.0) -> list[dict[str, Any]]:
        dets = self._infer(image, queries, camera=camera, t=t)
        self.memory.update(dets, t=t)
        return self.memory.summary(t=t, camera=camera)

    def detect_single(self, image: np.ndarray, query: str, *, camera: str = "scene", t: float = 0.0) -> dict[str, Any] | None:
        dets = self._infer(image, [query], camera=camera, t=t)
        if not dets: return None
        best = max(dets, key=lambda d: d.score)
        self.memory.update([best], t=t)
        return {"label": query.strip().lower(), "camera": camera, "score": round(best.score, 2),
                "center_px": [round(best.center_xy[0], 1), round(best.center_xy[1], 1)],
                "box_xyxy": [round(v, 1) for v in best.box_xyxy], "t": round(t, 2)}
