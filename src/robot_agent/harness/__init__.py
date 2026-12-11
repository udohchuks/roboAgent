"""Step-gated runtime harness wrapping System 1 (SmolVLA) with perception + servo checks."""
from robot_agent.harness.gated_harness import (
    GateConfig,
    GateDecision,
    check_approach_gate,
    check_grasp_gate,
    check_transit_guard,
)

__all__ = ["GateConfig", "GateDecision", "check_approach_gate", "check_grasp_gate", "check_transit_guard"]
