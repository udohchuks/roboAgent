"""Slim 8-float InteractToken contract, 2D pure-RGB grasp axis, and training projection.

Shared single source of truth between offline dataset export and the online zero-privilege
fixed harness. All spatial fields live in pure 2D camera pixel coordinates so runtime
control requires zero depth estimation, zero inverse kinematics, and zero camera extrinsics.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import cv2
import mujoco
import numpy as np

from robot_agent.ral.contracts import CameraModel, Point2D
from robot_agent.sim.units import JOINT_NAMES

INTERACT_FIELD_NAMES: tuple[str, ...] = (
    "interact_scene_u",
    "interact_scene_v",
    "interact_grasp_cos",
    "interact_grasp_sin",
    "interact_clearance",
    "interact_wrist_u",
    "interact_wrist_v",
    "interact_wrist_visible",
)
INTERACT_DIM: int = len(INTERACT_FIELD_NAMES)
STATE_WITH_INTERACT_NAMES: tuple[str, ...] = tuple(JOINT_NAMES) + INTERACT_FIELD_NAMES

GRASP_PHASES: frozenset[str] = frozenset({"approach_via", "approach", "descend", "close", "lift"})
PLACE_PHASES: frozenset[str] = frozenset({"transfer_via", "transfer", "lower", "release", "retreat"})
HIGH_CLEARANCE_PHASES: frozenset[str] = frozenset(
    {"lift", "transfer_via", "transfer", "lower", "release", "retreat", "back_off", "home"}
)
# Only activate wrist_uv during tabletop grasp descent (matching runtime SkillKind.LOWER 1-to-1).
WRIST_ACTIVE_PHASES: frozenset[str] = frozenset({"descend"})
DEFAULT_WRIST_MARGIN_NORM: float = 0.06


@dataclass(frozen=True)
class InteractToken:
    """Slim 8-float continuous conditioning token appended to ``observation.state``."""

    scene_u: float = 0.0        # [-1, 1] normalized target X in overhead scene image
    scene_v: float = 0.0        # [-1, 1] normalized target Y in overhead scene image
    grasp_cos: float = 0.0      # [-1, 1] cos(2 * theta_2d), continuous modulo pi
    grasp_sin: float = 0.0      # [-1, 1] sin(2 * theta_2d), continuous modulo pi
    clearance: float = 0.0      # [0, 1]  0=tabletop low, 1=high clearance over box rim
    wrist_u: float = 0.0        # [-1, 1] normalized target X in wrist image when visible
    wrist_v: float = 0.0        # [-1, 1] normalized target Y in wrist image when visible
    wrist_visible: float = 0.0  # {0, 1}  1 when wrist_u/v is active and valid

    def to_vector(self) -> np.ndarray:
        """Pack into an 8-element float32 vector matching ``INTERACT_FIELD_NAMES``."""
        wv = 1.0 if float(self.wrist_visible) >= 0.5 else 0.0
        wu = float(np.clip(self.wrist_u, -1.0, 1.0)) if wv > 0.5 else 0.0
        wvy = float(np.clip(self.wrist_v, -1.0, 1.0)) if wv > 0.5 else 0.0
        return np.array(
            [
                float(np.clip(self.scene_u, -1.0, 1.0)),
                float(np.clip(self.scene_v, -1.0, 1.0)),
                float(np.clip(self.grasp_cos, -1.0, 1.0)),
                float(np.clip(self.grasp_sin, -1.0, 1.0)),
                float(np.clip(self.clearance, 0.0, 1.0)),
                wu,
                wvy,
                wv,
            ],
            dtype=np.float32,
        )

    @classmethod
    def inactive(cls, *, clearance: float = 1.0) -> InteractToken:
        """Return an inactive neutral token (used for home / back-off)."""
        return cls(clearance=float(np.clip(clearance, 0.0, 1.0)))

    @classmethod
    def from_pixels(
        cls,
        scene_pt: Point2D | None,
        scene_size: tuple[int, int],
        *,
        grasp_axis: tuple[float, float] = (1.0, 0.0),
        clearance: float = 0.0,
        wrist_pt: Point2D | None = None,
        wrist_size: tuple[int, int] = (640, 480),
    ) -> InteractToken:
        """Build a normalized ``InteractToken`` from 2D pixel coordinates."""
        sw, sh = float(max(1, scene_size[0])), float(max(1, scene_size[1]))
        if scene_pt is not None:
            su = 2.0 * (float(scene_pt.u) / sw) - 1.0
            sv = 2.0 * (float(scene_pt.v) / sh) - 1.0
        else:
            su, sv = 0.0, 0.0

        if wrist_pt is not None:
            ww, wh = float(max(1, wrist_size[0])), float(max(1, wrist_size[1]))
            wu = 2.0 * (float(wrist_pt.u) / ww) - 1.0
            wv = 2.0 * (float(wrist_pt.v) / wh) - 1.0
            wvis = 1.0
        else:
            wu, wv, wvis = 0.0, 0.0, 0.0

        return cls(
            scene_u=float(np.clip(su, -1.0, 1.0)),
            scene_v=float(np.clip(sv, -1.0, 1.0)),
            grasp_cos=float(np.clip(grasp_axis[0], -1.0, 1.0)),
            grasp_sin=float(np.clip(grasp_axis[1], -1.0, 1.0)),
            clearance=float(np.clip(clearance, 0.0, 1.0)),
            wrist_u=float(np.clip(wu, -1.0, 1.0)),
            wrist_v=float(np.clip(wv, -1.0, 1.0)),
            wrist_visible=wvis,
        )

    def with_wrist(
        self,
        wrist_pt: Point2D | None,
        wrist_size: tuple[int, int] = (640, 480),
    ) -> InteractToken:
        """Return a copy with updated wrist pixel target."""
        if wrist_pt is None:
            return InteractToken(
                scene_u=self.scene_u,
                scene_v=self.scene_v,
                grasp_cos=self.grasp_cos,
                grasp_sin=self.grasp_sin,
                clearance=self.clearance,
                wrist_u=0.0,
                wrist_v=0.0,
                wrist_visible=0.0,
            )
        ww, wh = float(max(1, wrist_size[0])), float(max(1, wrist_size[1]))
        wu = float(np.clip(2.0 * (float(wrist_pt.u) / ww) - 1.0, -1.0, 1.0))
        wv = float(np.clip(2.0 * (float(wrist_pt.v) / wh) - 1.0, -1.0, 1.0))
        return InteractToken(
            scene_u=self.scene_u,
            scene_v=self.scene_v,
            grasp_cos=self.grasp_cos,
            grasp_sin=self.grasp_sin,
            clearance=self.clearance,
            wrist_u=wu,
            wrist_v=wv,
            wrist_visible=1.0,
        )


def project_world_to_pixel(xyz: np.ndarray, cam: CameraModel) -> tuple[float, float, bool]:
    """Project a 3D world point into MuJoCo/OpenGL pinhole camera pixel coordinates."""
    p_world = np.asarray(xyz, dtype=np.float64).reshape(3)
    p_cam = cam.rot.T @ (p_world - cam.pos)
    depth = -float(p_cam[2])
    if depth <= 1e-4:
        return 0.0, 0.0, False
    u = float(cam.cx + cam.fx * (float(p_cam[0]) / depth))
    v = float(cam.cy - cam.fy * (float(p_cam[1]) / depth))
    in_bounds = 0.0 <= u < float(cam.width) and 0.0 <= v < float(cam.height)
    return u, v, in_bounds


def axis_angle_to_double_vec(theta_rad: float) -> tuple[float, float]:
    """Encode an undirected 2D grasp axis angle as continuous ``(cos 2*theta, sin 2*theta)``."""
    return math.cos(2.0 * float(theta_rad)), math.sin(2.0 * float(theta_rad))


def estimate_2d_grasp_axis(
    scene_rgb: np.ndarray,
    u: float,
    v: float,
    *,
    crop_px: int = 96,
    min_aspect: float = 1.25,
) -> tuple[float, float]:
    """Estimate narrow-side 2D grasp axis ``(cos 2*theta, sin 2*theta)`` from pure RGB.

    Uses local LAB color contrast against the crop border (tabletop background) and 2D PCA
    on the connected foreground component containing ``(u, v)``. Zero depth or camera
    extrinsics required; handles flat objects (e.g. sponge) and elongated bricks cleanly.
    """
    h, w = scene_rgb.shape[:2]
    half = max(16, int(crop_px) // 2)
    cx = int(np.clip(round(float(u)), 0, w - 1))
    cy = int(np.clip(round(float(v)), 0, h - 1))
    x0, x1 = max(0, cx - half), min(w, cx + half)
    y0, y1 = max(0, cy - half), min(h, cy + half)
    crop = scene_rgb[y0:y1, x0:x1]
    if crop.shape[0] < 16 or crop.shape[1] < 16:
        return (1.0, 0.0)

    lab = cv2.cvtColor(crop, cv2.COLOR_RGB2LAB).astype(np.float32)
    # Estimate tabletop background color from the outer 4-pixel border ring of the crop.
    border_mask = np.zeros(lab.shape[:2], dtype=bool)
    border_mask[:4, :] = True
    border_mask[-4:, :] = True
    border_mask[:, :4] = True
    border_mask[:, -4:] = True
    bg_lab = np.median(lab[border_mask], axis=0)
    dist = np.linalg.norm(lab - bg_lab[None, None, :], axis=2)

    # Adaptive foreground threshold via Otsu on clipped distance map.
    dist_u8 = np.clip(dist * 3.0, 0.0, 255.0).astype(np.uint8)
    otsu_thr, fg = cv2.threshold(dist_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if otsu_thr < 18:
        # Very low contrast patch: fall back to a modest fixed threshold.
        fg = (dist > 10.0).astype(np.uint8) * 255

    # Mask out outer corners so neighboring objects or arm links near crop edges cannot merge
    # with the clicked target component.
    yy, xx = np.ogrid[: crop.shape[0], : crop.shape[1]]
    lx = int(np.clip(cx - x0, 0, crop.shape[1] - 1))
    ly = int(np.clip(cy - y0, 0, crop.shape[0] - 1))
    rad_lim = 0.45 * float(min(crop.shape[0], crop.shape[1]))
    fg = np.where((xx - lx) ** 2 + (yy - ly) ** 2 <= rad_lim * rad_lim, fg, np.uint8(0))

    kernel = np.ones((3, 3), dtype=np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, kernel)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, kernel)

    n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(fg, connectivity=8)
    if n_labels <= 1:
        return (1.0, 0.0)

    lbl = int(labels[ly, lx])
    if lbl == 0:
        # Search a tiny 9x9 window around the clicked pixel if the click grazed an edge.
        patch = labels[max(0, ly - 4) : min(crop.shape[0], ly + 5), max(0, lx - 4) : min(crop.shape[1], lx + 5)]
        nz = patch[patch > 0]
        if nz.size == 0:
            return (1.0, 0.0)
        vals, counts = np.unique(nz, return_counts=True)
        lbl = int(vals[int(np.argmax(counts))])

    area = int(stats[lbl, cv2.CC_STAT_AREA])
    cc_x, cc_y = float(centroids[lbl, 0]), float(centroids[lbl, 1])
    max_cc_shift = 0.28 * float(min(crop.shape[0], crop.shape[1]))
    if (
        area < 25
        or area > int(0.75 * crop.shape[0] * crop.shape[1])
        or math.hypot(cc_x - float(lx), cc_y - float(ly)) > max_cc_shift
    ):
        return (1.0, 0.0)

    ys, xs = np.nonzero(labels == lbl)
    pts = np.stack([xs.astype(np.float64), ys.astype(np.float64)], axis=1)
    pts -= pts.mean(axis=0, keepdims=True)
    cov = (pts.T @ pts) / max(1, len(pts) - 1)
    evals, evecs = np.linalg.eigh(cov)
    lam_min = max(1e-6, float(evals[0]))
    lam_max = max(lam_min, float(evals[1]))
    aspect = math.sqrt(lam_max / lam_min)
    if aspect < float(min_aspect):
        # Roughly circular object (e.g. peach/lemon): use canonical axis.
        return (1.0, 0.0)

    # Minor eigenvector points across the NARROW side of the object (jaw closing direction).
    minor = evecs[:, 0]
    theta_2d = math.atan2(float(minor[1]), float(minor[0]))
    return axis_angle_to_double_vec(theta_2d)


def is_valid_wrist_point(
    pt: Point2D | None,
    wrist_size: tuple[int, int] = (640, 480),
    *,
    margin_norm: float = DEFAULT_WRIST_MARGIN_NORM,
) -> bool:
    """Return True if ``pt`` lies safely inside the interior margin matching training tokens."""
    if pt is None:
        return False
    w, h = float(max(1, wrist_size[0])), float(max(1, wrist_size[1]))
    m = float(np.clip(margin_norm, 0.0, 0.45))
    return (m * w <= float(pt.u) <= (1.0 - m) * w) and (m * h <= float(pt.v) <= (1.0 - m) * h)


class WristPatchTracker:
    """Pure-2D 30 Hz wrist target tracker using normalized template correlation (<0.2 ms/tick).

    Eliminates train/eval mismatch where a frozen pre-descent ``wrist_uv`` caused SmolVLA to
    keep steering sideways after moving. Automatically drops ``wrist_visible -> 0`` when the
    target leaves the interior margin or correlation drops (e.g. jaw occlusion).
    """

    def __init__(
        self,
        *,
        patch_half_px: int = 16,
        search_half_px: int = 44,
        min_corr: float = 0.55,
        ema_alpha: float = 0.08,
        margin_norm: float = DEFAULT_WRIST_MARGIN_NORM,
    ) -> None:
        self.patch_half_px = max(6, int(patch_half_px))
        self.search_half_px = max(self.patch_half_px + 8, int(search_half_px))
        self.min_corr = float(min_corr)
        self.ema_alpha = float(ema_alpha)
        self.margin_norm = float(margin_norm)
        self._template: np.ndarray | None = None
        self._u: float = 0.0
        self._v: float = 0.0
        self._label: str = ""
        self._active: bool = False

    @property
    def active(self) -> bool:
        return self._active

    def reset(self) -> None:
        self._template = None
        self._active = False

    def init(self, wrist_rgb: np.ndarray, pt: Point2D | None) -> Point2D | None:
        """Initialize tracking around ``pt`` if it lies inside the valid wrist interior."""
        h, w = wrist_rgb.shape[:2]
        if not is_valid_wrist_point(pt, (w, h), margin_norm=self.margin_norm):
            self.reset()
            return None
        assert pt is not None
        ph = self.patch_half_px
        cx = int(np.clip(round(float(pt.u)), ph, w - 1 - ph))
        cy = int(np.clip(round(float(pt.v)), ph, h - 1 - ph))
        gray = cv2.cvtColor(np.asarray(wrist_rgb, dtype=np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
        patch = gray[cy - ph : cy + ph + 1, cx - ph : cx + ph + 1]
        if patch.shape != (2 * ph + 1, 2 * ph + 1) or float(patch.std()) < 2.0:
            self.reset()
            return None
        self._template = patch.copy()
        self._u = float(cx)
        self._v = float(cy)
        self._label = pt.label
        self._active = True
        return Point2D(u=self._u, v=self._v, camera="wrist", label=self._label)

    def update(self, wrist_rgb: np.ndarray) -> Point2D | None:
        """Track the target patch in the latest ``wrist_rgb`` frame, or return None if lost."""
        if not self._active or self._template is None:
            return None
        h, w = wrist_rgb.shape[:2]
        ph = self.patch_half_px
        sh = self.search_half_px
        cx = round(self._u)
        cy = round(self._v)
        x0 = max(0, cx - sh)
        x1 = min(w, cx + sh + 1)
        y0 = max(0, cy - sh)
        y1 = min(h, cy + sh + 1)
        if (x1 - x0) < 2 * ph + 3 or (y1 - y0) < 2 * ph + 3:
            self.reset()
            return None

        gray = cv2.cvtColor(np.asarray(wrist_rgb, dtype=np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
        roi = gray[y0:y1, x0:x1]
        res = cv2.matchTemplate(roi, self._template, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        if not math.isfinite(float(max_val)) or float(max_val) < self.min_corr:
            self.reset()
            return None

        new_u = float(x0 + max_loc[0] + ph)
        new_v = float(y0 + max_loc[1] + ph)
        cand = Point2D(u=new_u, v=new_v, camera="wrist", label=self._label)
        if not is_valid_wrist_point(cand, (w, h), margin_norm=self.margin_norm):
            self.reset()
            return None

        self._u = new_u
        self._v = new_v
        if float(max_val) >= 0.78 and self.ema_alpha > 0.0:
            ux = int(np.clip(round(new_u), ph, w - 1 - ph))
            uy = int(np.clip(round(new_v), ph, h - 1 - ph))
            fresh = gray[uy - ph : uy + ph + 1, ux - ph : ux + ph + 1]
            if fresh.shape == self._template.shape:
                self._template = (1.0 - self.ema_alpha) * self._template + self.ema_alpha * fresh
        return cand


def crop_target_fovea(
    scene_rgb: np.ndarray,
    token: InteractToken | np.ndarray,
    *,
    crop_px: int = 160,
    out_size: tuple[int, int] = (256, 256),
    draw_reticle: bool = True,
) -> np.ndarray:
    """Build a 4x target-centered fovea RGB image for ``observation.images.camera3``.

    Centers ``(scene_u, scene_v)`` at the exact middle of a zero-padded ``crop_px x crop_px``
    window from ``scene_rgb`` so SmolVLA sees both the target object and its own approaching
    gripper jaws at ~2 mm/px resolution (zero depth, zero IK, zero camera calibration).
    """
    out_w, out_h = int(out_size[0]), int(out_size[1])
    if isinstance(token, InteractToken):
        su, sv, g_cos, g_sin, clr = (
            token.scene_u,
            token.scene_v,
            token.grasp_cos,
            token.grasp_sin,
            token.clearance,
        )
    else:
        arr = np.asarray(token, dtype=np.float32).reshape(-1)
        su, sv = float(arr[0]), float(arr[1])
        g_cos, g_sin = float(arr[2]), float(arr[3])
        clr = float(arr[4])

    if abs(su) <= 1e-4 and abs(sv) <= 1e-4:
        return np.zeros((out_h, out_w, 3), dtype=np.uint8)

    img = np.asarray(scene_rgb, dtype=np.uint8)
    h, w = img.shape[:2]
    half = max(16, int(crop_px) // 2)
    cx = int(np.clip(round((su + 1.0) * 0.5 * float(w)), 0, w - 1))
    cy = int(np.clip(round((sv + 1.0) * 0.5 * float(h)), 0, h - 1))

    padded = cv2.copyMakeBorder(img, half, half, half, half, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    # In padded coordinates, original (cx, cy) sits at (cx + half, cy + half).
    patch = padded[cy : cy + 2 * half, cx : cx + 2 * half]
    fovea = cv2.resize(patch, (out_w, out_h), interpolation=cv2.INTER_LINEAR)

    if draw_reticle:
        mx, my = out_w // 2, out_h // 2
        ring_color = (0, 220, 255) if clr >= 0.5 else (60, 255, 100)
        # Hollow outer ring leaves central object pixels 100% unobstructed.
        cv2.circle(fovea, (mx, my), 20, ring_color, 1, cv2.LINE_AA)
        if abs(g_cos) > 1e-3 or abs(g_sin) > 1e-3:
            theta = 0.5 * math.atan2(g_sin, g_cos)
            ct, st = math.cos(theta), math.sin(theta)
            for sign in (-1.0, 1.0):
                x_in = round(mx + sign * 21.0 * ct)
                y_in = round(my + sign * 21.0 * st)
                x_out = round(mx + sign * 32.0 * ct)
                y_out = round(my + sign * 32.0 * st)
                cv2.line(fovea, (x_in, y_in), (x_out, y_out), (255, 180, 40), 2, cv2.LINE_AA)
    return fovea


def draw_wrist_grid(wrist_rgb: np.ndarray, *, step: int = 20) -> np.ndarray:
    """Overlay a clean 0-100 coordinate grid on ``wrist_rgb`` for VLM retry pointing."""
    out = np.asarray(wrist_rgb, dtype=np.uint8).copy()
    h, w = out.shape[:2]
    for pct in range(step, 100, step):
        x = round((pct / 100.0) * w)
        y = round((pct / 100.0) * h)
        cv2.line(out, (x, 0), (x, h - 1), (220, 220, 220), 1, cv2.LINE_AA)
        cv2.line(out, (0, y), (w - 1, y), (220, 220, 220), 1, cv2.LINE_AA)
        cv2.putText(out, str(pct), (x + 2, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 0), 1, cv2.LINE_AA)
        cv2.putText(out, str(pct), (3, y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 0), 1, cv2.LINE_AA)
    return out


def draw_interact_overlay(
    scene_rgb: np.ndarray,
    wrist_rgb: np.ndarray,
    token: InteractToken,
    *,
    hud_lines: list[str] | None = None,
) -> np.ndarray:
    """Render side-by-side BGR debug frame showing the live InteractToken cues."""
    s = cv2.cvtColor(scene_rgb, cv2.COLOR_RGB2BGR)
    w = cv2.cvtColor(wrist_rgb, cv2.COLOR_RGB2BGR)
    sh, sw = s.shape[:2]
    wh, ww = w.shape[:2]

    active_scene = abs(token.scene_u) > 1e-4 or abs(token.scene_v) > 1e-4
    if active_scene:
        su = round((token.scene_u + 1.0) * 0.5 * sw)
        sv = round((token.scene_v + 1.0) * 0.5 * sh)
        color = (255, 220, 0) if token.clearance >= 0.5 else (0, 255, 100)
        cv2.circle(s, (su, sv), 11, color, 2, cv2.LINE_AA)
        cv2.drawMarker(s, (su, sv), color, cv2.MARKER_CROSS, 16, 2)
        if abs(token.grasp_cos) > 1e-3 or abs(token.grasp_sin) > 1e-3:
            theta = 0.5 * math.atan2(token.grasp_sin, token.grasp_cos)
            dx, dy = round(22.0 * math.cos(theta)), round(22.0 * math.sin(theta))
            cv2.line(s, (su - dx, sv - dy), (su + dx, sv + dy), (0, 180, 255), 2, cv2.LINE_AA)

    if token.wrist_visible >= 0.5:
        wu = round((token.wrist_u + 1.0) * 0.5 * ww)
        wv = round((token.wrist_v + 1.0) * 0.5 * wh)
        cv2.circle(w, (wu, wv), 12, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.drawMarker(w, (wu, wv), (0, 255, 255), cv2.MARKER_CROSS, 18, 2)

    frame = np.concatenate([s, w], axis=1)
    if hud_lines:
        banner_h = 22 * len(hud_lines) + 10
        cv2.rectangle(frame, (0, 0), (frame.shape[1], banner_h), (18, 18, 18), -1)
        for i, line in enumerate(hud_lines):
            cv2.putText(
                frame,
                line,
                (10, 20 + i * 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (240, 240, 240),
                1,
                cv2.LINE_AA,
            )
    return frame


@dataclass(frozen=True)
class TokenNoiseConfig:
    """Realistic perception noise and dropout applied during offline training export."""

    scene_bias_px: float = 4.5          # per-segment VLM click bias std (px)
    scene_outlier_prob: float = 0.15    # occasional larger perception offset probability
    scene_outlier_px: float = 11.0      # outlier std (px)
    scene_frame_jitter_px: float = 1.0  # tiny frame-to-frame jitter (px)
    axis_bias_deg: float = 9.0          # 2D PCA axis estimation error std (deg)
    wrist_noise_px: float = 7.0         # wrist pointing noise std (px)
    wrist_dropout_prob: float = 0.40    # drop wrist_uv so policy works with/without wrist pointer
    wrist_margin_norm: float = 0.06     # ignore wrist projections right on the image border


def compute_training_interact_tokens(
    run: Any,
    model: mujoco.MjModel,
    data: mujoco.MjData,
    catalog: Any,
    *,
    scene_cam: str = "scene",
    wrist_cam: str = "wrist_cam",
    image_size: tuple[int, int] = (640, 480),
    noise_cfg: TokenNoiseConfig | None = None,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Compute per-frame ``(N, 8)`` slim InteractToken targets for a ``RawRun``.

    Uses fast kinematics-only MuJoCo forward passes (no rendering) to project each frame's
    target object or container drop spot into ``scene`` and ``wrist`` pixels, then applies
    segment-consistent perception noise and wrist dropout so SmolVLA generalizes to live
    Molmo2-ER outputs.
    """
    from robot_agent.data.raw_record import SIM_STATE_SPEC
    from robot_agent.leaders.teacher import _grasp_yaw_and_width

    ncfg = TokenNoiseConfig() if noise_cfg is None else noise_cfg
    gen = np.random.default_rng(int(run.meta.get("seed", 0))) if rng is None else rng

    sim_states = run.frames["sim_state"]
    item_pos = run.frames["item_pos"]
    item_quat = run.frames["item_quat"]
    obj_ids = run.frames["obj_id"]
    n_frames = len(sim_states)
    w, h = int(image_size[0]), int(image_size[1])
    site_id = int(model.site("gripperframe").id)

    # Pre-identify container index (fallback drop spot if an item has no release frame).
    box_idx = next((idx for idx, name in enumerate(run.items) if catalog.is_container(name)), -1)

    # First lightweight pass:
    # 1. Anchor each grasp attempt (oid, retry) to the resting tabletop object pose so scene_uv
    #    does not drift across the overhead image when the object rises in Z during lift.
    # 2. Locate exact release EE XYZ per object for accurate container drop targets.
    retries = run.frames["retry"]
    grasp_anchor_by_attempt: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
    release_xyz_by_obj: dict[int, np.ndarray] = {}
    for i in range(n_frames):
        oid = int(obj_ids[i])
        if oid < 0:
            continue
        ph_i = run.phase_at(i)
        att_key = (oid, int(retries[i]))
        if att_key not in grasp_anchor_by_attempt and ph_i in ("approach_via", "approach", "descend", "close"):
            grasp_anchor_by_attempt[att_key] = (
                np.asarray(item_pos[i, oid], dtype=np.float64).copy(),
                np.asarray(item_quat[i, oid], dtype=np.float64).copy(),
            )
        if oid not in release_xyz_by_obj and ph_i == "release":
            mujoco.mj_setState(model, data, sim_states[i], SIM_STATE_SPEC)
            mujoco.mj_kinematics(model, data)
            release_xyz_by_obj[oid] = np.array(data.site_xpos[site_id], dtype=np.float64)

    # Pre-sample segment-consistent perception bias whenever (obj_id, retry, is_place) changes.
    out = np.zeros((n_frames, INTERACT_DIM), dtype=np.float32)
    seg_key: tuple[int, int, bool] | None = None
    seg_scene_du = 0.0
    seg_scene_dv = 0.0
    seg_axis_dtheta = 0.0
    seg_wrist_drop = False
    seg_wrist_du = 0.0
    seg_wrist_dv = 0.0

    # Cache static scene camera model once from frame 0.
    mujoco.mj_setState(model, data, sim_states[0], SIM_STATE_SPEC)
    mujoco.mj_kinematics(model, data)
    mujoco.mj_camlight(model, data)
    scam = CameraModel.from_mujoco(model, data, scene_cam, w, h)

    for i in range(n_frames):
        phase = run.phase_at(i)
        oid = int(obj_ids[i])
        is_grasp = phase in GRASP_PHASES and oid >= 0
        is_place = phase in PLACE_PHASES and (oid >= 0 or box_idx >= 0)
        clearance = 1.0 if phase in HIGH_CLEARANCE_PHASES else 0.0

        if not (is_grasp or is_place):
            out[i] = InteractToken.inactive(clearance=clearance).to_vector()
            continue

        cur_key = (oid, int(retries[i]), is_place)
        if cur_key != seg_key:
            seg_key = cur_key
            sigma = ncfg.scene_outlier_px if gen.random() < ncfg.scene_outlier_prob else ncfg.scene_bias_px
            seg_scene_du = float(gen.normal(0.0, sigma)) if sigma > 0.0 else 0.0
            seg_scene_dv = float(gen.normal(0.0, sigma)) if sigma > 0.0 else 0.0
            seg_axis_dtheta = math.radians(float(gen.normal(0.0, ncfg.axis_bias_deg))) if ncfg.axis_bias_deg > 0.0 else 0.0
            seg_wrist_drop = bool(gen.random() < ncfg.wrist_dropout_prob)
            seg_wrist_du = float(gen.normal(0.0, ncfg.wrist_noise_px)) if ncfg.wrist_noise_px > 0.0 else 0.0
            seg_wrist_dv = float(gen.normal(0.0, ncfg.wrist_noise_px)) if ncfg.wrist_noise_px > 0.0 else 0.0

        if is_grasp:
            anchor_pos, anchor_quat = grasp_anchor_by_attempt.get(
                (oid, int(retries[i])),
                (np.asarray(item_pos[i, oid], dtype=np.float64), np.asarray(item_quat[i, oid], dtype=np.float64)),
            )
            scene_target_xyz = anchor_pos
            wrist_target_xyz = np.asarray(item_pos[i, oid], dtype=np.float64)
            obj_name = run.items[oid]
            spec = catalog.objects[obj_name]
            finger_yaw, _ = _grasp_yaw_and_width(spec, anchor_quat)
            p0_u, p0_v, ok0 = project_world_to_pixel(scene_target_xyz, scam)
            d_world = np.array([math.cos(finger_yaw), math.sin(finger_yaw), 0.0], dtype=np.float64)
            p1_u, p1_v, ok1 = project_world_to_pixel(scene_target_xyz + 0.03 * d_world, scam)
            if ok0 and ok1 and (abs(p1_u - p0_u) + abs(p1_v - p0_v)) > 1e-3:
                theta_2d = math.atan2(p1_v - p0_v, p1_u - p0_u) + seg_axis_dtheta
                g_cos, g_sin = axis_angle_to_double_vec(theta_2d)
            else:
                g_cos, g_sin = (1.0, 0.0)
        else:
            if oid in release_xyz_by_obj:
                scene_target_xyz = release_xyz_by_obj[oid]
            elif box_idx >= 0:
                scene_target_xyz = np.asarray(item_pos[i, box_idx], dtype=np.float64) + np.array([0.0, 0.0, 0.03])
            else:
                out[i] = InteractToken.inactive(clearance=clearance).to_vector()
                continue
            wrist_target_xyz = scene_target_xyz
            p0_u, p0_v, ok0 = project_world_to_pixel(scene_target_xyz, scam)
            g_cos, g_sin = (1.0, 0.0)  # canonical box-aligned orientation for safe wall clearance

        if not ok0:
            out[i] = InteractToken.inactive(clearance=clearance).to_vector()
            continue

        ju = float(gen.normal(0.0, ncfg.scene_frame_jitter_px)) if ncfg.scene_frame_jitter_px > 0.0 else 0.0
        jv = float(gen.normal(0.0, ncfg.scene_frame_jitter_px)) if ncfg.scene_frame_jitter_px > 0.0 else 0.0
        su = float(np.clip(p0_u + seg_scene_du + ju, 0.0, float(w - 1)))
        sv = float(np.clip(p0_v + seg_scene_dv + jv, 0.0, float(h - 1)))

        wrist_pt: Point2D | None = None
        if (not seg_wrist_drop) and (phase in WRIST_ACTIVE_PHASES):
            mujoco.mj_setState(model, data, sim_states[i], SIM_STATE_SPEC)
            mujoco.mj_kinematics(model, data)
            mujoco.mj_camlight(model, data)
            wcam = CameraModel.from_mujoco(model, data, wrist_cam, w, h)
            wu, wv, wok = project_world_to_pixel(wrist_target_xyz, wcam)
            margin = float(ncfg.wrist_margin_norm)
            if wok and (margin * w <= wu <= (1.0 - margin) * w) and (margin * h <= wv <= (1.0 - margin) * h):
                wu_n = float(np.clip(wu + seg_wrist_du, 0.0, float(w - 1)))
                wv_n = float(np.clip(wv + seg_wrist_dv, 0.0, float(h - 1)))
                cand_w = Point2D(u=wu_n, v=wv_n, camera="wrist")
                if is_valid_wrist_point(cand_w, (w, h), margin_norm=margin):
                    wrist_pt = cand_w

        tok = InteractToken.from_pixels(
            Point2D(u=su, v=sv, camera="scene"),
            (w, h),
            grasp_axis=(g_cos, g_sin),
            clearance=clearance,
            wrist_pt=wrist_pt,
            wrist_size=(w, h),
        )
        out[i] = tok.to_vector()

    return out
