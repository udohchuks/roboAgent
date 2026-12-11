import json
import numpy as np
from robot_agent.leaders.deepseek import DeepSeekPlanner, DeepSeekSmolVLALeader, build_system_prompt
from robot_agent.perception.gdino import Detection, GroundingDINOTool
from robot_agent.sim.servo_check import GraspState, ServoGraspChecker


def test_servo_grasp_states():
    chk = ServoGraspChecker(debounce_ticks=2)
    assert chk.update(cmd=80.0, actual=79.5, force=0.0).state == GraspState.OPEN
    # Close onto object (gap > 2.5, force high)
    chk.update(cmd=5.0, actual=22.0, force=1.5)
    assert chk.update(cmd=5.0, actual=22.0, force=1.5).state == GraspState.HOLDING
    # Drop while cmd stays closed
    chk.update(cmd=5.0, actual=5.2, force=0.02)
    assert chk.update(cmd=5.0, actual=5.2, force=0.02).state == GraspState.DROPPED
    # Open resets
    chk.update(cmd=80.0, actual=79.0, force=0.0)
    assert chk.update(cmd=80.0, actual=79.0, force=0.0).state == GraspState.OPEN
    # Empty close
    chk.update(cmd=5.0, actual=5.1, force=0.01)
    assert chk.update(cmd=5.0, actual=5.1, force=0.01).state == GraspState.EMPTY_CLOSED


def test_gdino_memory_and_deepseek_tool_call():
    def fake_det(img, queries, camera, t):
        return [Detection(label="plum", score=0.88, box_xyxy=(10, 20, 50, 60), center_xy=(30.0, 40.0), camera=camera, t=t)]

    tool = GroundingDINOTool(detector_override=fake_det, max_age_s=5.0)
    calls = []

    def fake_transport(url, headers, payload):
        calls.append(payload)
        if len(calls) == 1:
            return {"choices": [{"message": {"content": json.dumps({"tool": "detect_objects", "camera": "scene", "queries": ["plum"]})}}]}
        return {"choices": [{"message": {"content": json.dumps({"subtask": "Task: Pack the plum. Step: Move above the plum.", "done": False, "reason": "Found plum at (30, 40)."})}}]}

    planner = DeepSeekPlanner(api_key="test", transport=fake_transport, perception_tool=tool)
    img = np.zeros((32, 32, 3), dtype=np.uint8)
    plan = planner.next_subtask(
        task_instruction="Pack the plum.",
        elapsed_s=2.0,
        joint_summary="gripper=80.0",
        history=[],
        camera_images={"scene": img},
        servo_summary="state=OPEN cmd=80.0 actual=80.0 gap=0.0 force=0.00",
    )
    assert len(calls) == 2
    assert "Move above the plum." in plan.subtask
    assert "Task: <overall task> Step: <menu step>" in build_system_prompt()
    # Multi-frame persistence: still remembered at t=5.0s, pruned at t=8.0s
    assert len(tool.memory.summary(t=5.0)) == 1
    assert len(tool.memory.summary(t=8.0)) == 0
