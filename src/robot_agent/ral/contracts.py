"""Typed runtime contracts for OpenRAL-Lite (pure Python, sim-to-real uniform)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Any, Protocol

import numpy as np


@dataclass(frozen=True)
class CameraModel:
    """Calibrated pinhole camera intrinsics and world-frame extrinsics.

    Follows the MuJoCo / OpenGL camera convention: +X right, +Y up, -Z forward.
    """

    name: str
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    pos: np.ndarray  # (3,) world position in metres
    rot: np.ndarray  # (3, 3) camera-to-world rotation matrix

    @classmethod
    def from_mujoco(
        cls,
        model: Any,
        data: Any,
        cam_name: str,
        width: int = 640,
        height: int = 480,
    ) -> CameraModel:
        """Build a CameraModel from live MuJoCo camera intrinsics and extrinsics."""
        import mujoco

        cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
        if cid < 0:
            raise ValueError(f"Unknown MuJoCo camera: {cam_name!r}")
        fovy_rad = math.radians(float(model.cam_fovy[cid]))
        fy = (height / 2.0) / math.tan(fovy_rad / 2.0)
        return cls(
            name=cam_name,
            width=int(width),
            height=int(height),
            fx=float(fy),
            fy=float(fy),
            cx=float(width) / 2.0,
            cy=float(height) / 2.0,
            pos=np.array(data.cam_xpos[cid], dtype=np.float64),
            rot=np.array(data.cam_xmat[cid], dtype=np.float64).reshape(3, 3),
        )


@dataclass(frozen=True)
class Point2D:
    """Normalized-to-pixel 2D point predicted by the local VLM reasoner."""

    u: float
    v: float
    camera: str
    label: str = ""


@dataclass(frozen=True)
class Point3D:
    """Metric 3D world point lifted from a 2D pixel and DA3METRIC-LARGE depth."""

    xyz: np.ndarray       # (3,) surface world coordinates in metres
    grasp_xyz: np.ndarray  # (3,) midpoint grasp target in metres
    table_z: float
    camera: str
    label: str = ""

    @property
    def height_m(self) -> float:
        return max(0.0, float(self.xyz[2]) - float(self.table_z))


class GraspState(str, Enum):
    """Hardware-observable gripper state derived purely from servo signals."""

    OPEN = "OPEN"
    CLOSING = "CLOSING"
    HOLDING = "HOLDING"
    EMPTY = "EMPTY"


class SkillKind(str, Enum):
    """Primitive skill phases executed by System 1 under SafetyKernel supervision."""

    APPROACH = "approach"
    LOWER = "lower"
    CLOSE = "close"
    LIFT = "lift"
    TRANSFER = "transfer"
    LOWER_PLACE = "lower_place"
    RELEASE = "release"
    RETREAT = "retreat"
    HOME = "home"


@dataclass(frozen=True)
class SkillGoal:
    """Typed System-2 -> System-1 skill dispatch contract."""

    kind: SkillKind
    instruction: str
    target_xyz: np.ndarray | None = None
    yaw_rad: float | None = None
    min_z_floor: float | None = None
    assist_alpha: float | None = None
    grip_cmd: float | None = None
    grip_schedule: tuple[float, ...] | None = None
    max_steps: int = 60
    smooth_carry: bool = False
    check_transit: bool = False
    stop_on_settle: bool = False


@dataclass(frozen=True)
class SupervisorDecision:
    """Dynamic per-cycle command emitted by the on-board VLM supervisor."""

    phase: SkillKind | None  # None indicates task DONE
    item: str | None
    assist_alpha: float      # VLM-chosen assist ceiling (0.0 = pure SmolVLA .. 0.65 = strong)
    height_cm: float         # VLM-chosen target height offset above surface (cm)
    duration_s: float        # VLM-chosen execution window before next visual check (s)
    raw: str = ""


@dataclass(frozen=True)
class BudgetMiss:
    """Deterministic timeout or stall report from ExecutionBudget / Watchdog."""

    kind: str
    elapsed_steps: int
    detail: str


@dataclass(frozen=True)
class SafetyVerdict:
    """Output of the deny-by-default SafetyKernel for a single control tick."""

    action: dict[str, float]
    alpha: float
    clamped: bool
    reason: str = "ok"


class RobotHAL(Protocol):
    """Minimal hardware abstraction protocol shared by MuJoCo sim and real SO-101."""

    @property
    def gripper_range(self) -> tuple[float, float]: ...

    @property
    def table_z(self) -> float: ...

    def get_observation(self) -> dict[str, Any]: ...

    def joint_observation(self) -> dict[str, float]: ...

    def send_action(self, action: dict[str, float]) -> dict[str, float]: ...

    def step(self) -> None: ...

    def gripper_signals(self) -> dict[str, float]: ...

    def camera_model(self, name: str) -> CameraModel: ...

    def ee_xyz(self) -> np.ndarray: ...
