"""OpenRAL-Lite: typed, zero-privilege dual-system harness for SO-101 manipulation."""

from robot_agent.ral.contracts import (
    BudgetMiss,
    CameraModel,
    GraspState,
    Point2D,
    Point3D,
    RobotHAL,
    SafetyVerdict,
    SkillGoal,
    SkillKind,
)
from robot_agent.ral.depth import (
    DA3MetricDepth,
    anchor_depth_to_table_plane,
    canonical_to_metric_depth,
    depth_to_world_xyz,
)
from robot_agent.ral.reasoner import Molmo2ERReasoner, parse_instruction_items, parse_molmo2_points
from robot_agent.ral.runtime import EpisodeResult, OpenRALLiteRuntime, SimHAL, draw_debug_frame
from robot_agent.ral.safety import (
    ExecutionBudget,
    SafetyConfig,
    SafetyKernel,
    ServoGraspGate,
    SteerConfig,
    close_ramp_schedule,
    compute_steering_alpha,
    fk_from_action,
    residual_steer,
)
from robot_agent.ral.world_state import (
    WorldState,
    apply_asymmetric_jaw_offset,
    estimate_local_grasp_pose,
    estimate_local_grasp_yaw,
    lift_point_to_3d,
    path_clearance_z,
)

__all__ = [
    "BudgetMiss",
    "CameraModel",
    "DA3MetricDepth",
    "EpisodeResult",
    "ExecutionBudget",
    "GraspState",
    "Molmo2ERReasoner",
    "OpenRALLiteRuntime",
    "Point2D",
    "Point3D",
    "RobotHAL",
    "SafetyConfig",
    "SafetyKernel",
    "SafetyVerdict",
    "ServoGraspGate",
    "SimHAL",
    "SkillGoal",
    "SkillKind",
    "SteerConfig",
    "WorldState",
    "anchor_depth_to_table_plane",
    "apply_asymmetric_jaw_offset",
    "canonical_to_metric_depth",
    "close_ramp_schedule",
    "compute_steering_alpha",
    "depth_to_world_xyz",
    "draw_debug_frame",
    "estimate_local_grasp_pose",
    "estimate_local_grasp_yaw",
    "fk_from_action",
    "lift_point_to_3d",
    "parse_instruction_items",
    "parse_molmo2_points",
    "path_clearance_z",
    "residual_steer",
]
