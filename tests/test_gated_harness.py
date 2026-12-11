import numpy as np
from robot_agent.harness.gated_harness import GateConfig, check_approach_gate, check_grasp_gate, check_transit_guard
from robot_agent.sim.servo_check import GraspState

def test_gates_block_unsafe_transitions():
    cfg = GateConfig(approach_xy_tol_m=0.035)
    assert not check_approach_gate(np.array([0.0, 0.0]), None, cfg).allowed
    assert not check_approach_gate(np.array([0.0, 0.0]), np.array([0.08, 0.0]), cfg).allowed
    assert check_approach_gate(np.array([0.0, 0.0]), np.array([0.02, 0.01]), cfg).allowed

    # Never allow transfer/drop unless HOLDING
    assert not check_grasp_gate(GraspState.OPEN).allowed
    assert not check_grasp_gate(GraspState.EMPTY_CLOSED).allowed
    assert not check_grasp_gate(GraspState.DROPPED).allowed
    assert check_grasp_gate(GraspState.HOLDING).allowed

    # Abort mid-transit if dropped
    assert check_transit_guard(GraspState.HOLDING).allowed
    assert not check_transit_guard(GraspState.DROPPED).allowed
