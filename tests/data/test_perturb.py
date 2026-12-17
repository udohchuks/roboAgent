"""Perturbations change only the executed action, ramp smoothly and mask only the mistake."""

from __future__ import annotations

from itertools import pairwise

from robot_agent.data.perturb import KINDS, Perturber, choose_kind

DT = 1.0 / 30.0
CLEAN = {f"{j}.pos": 0.0 for j in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")}


def _run(kind: str, phases: list[str], obj: str = "plum", retries: list[int] | None = None, seed: int = 1):
    p = Perturber(kind, seed, DT)
    out = []
    for i, ph in enumerate(phases):
        r = 0 if retries is None else retries[i]
        ex, mask = p.apply(i, ph, obj if ph not in ("home",) else None, r, dict(CLEAN), 0.2)
        out.append((ex, mask))
    return p, out


def test_choose_kind_is_repeatable_and_valid() -> None:
    assert choose_kind(1234) == choose_kind(1234)
    assert {choose_kind(s) for s in range(200)} <= set(KINDS)


def test_label_input_is_never_changed() -> None:
    action = dict(CLEAN)
    Perturber("push", 3, DT).apply(0, "approach", "plum", 0, action, 0.2)
    assert action == CLEAN


def test_push_ramps_in_and_out_without_jumps_and_stops_at_descend() -> None:
    phases = ["approach"] * 60 + ["descend"] * 30
    _, out = _run("push", phases)
    pan = [ex["shoulder_pan.pos"] for ex, _ in out]
    assert max(abs(v) for v in pan) > 1.0  # an offset of about 1-3 cm was applied
    steps = [abs(b - a) for a, b in pairwise(pan)]
    assert max(steps) <= max(abs(v) for v in pan) / 9 + 1e-9  # one ramp step per tick at most
    # Once the descend starts, the level only goes down: never on into the grasp.
    descend = [abs(v) for v in pan[60:]]
    assert all(b <= a + 1e-12 for a, b in pairwise(descend))
    assert descend[-1] == 0.0
    assert all(mask for _, mask in out)


def test_noise_ramps_at_phase_edges() -> None:
    phases = ["approach"] * 40 + ["descend"] * 20
    _, out = _run("noise", phases)
    first = out[0][0]["shoulder_lift.pos"]
    assert abs(first) <= 1.5 / 9 + 1e-9  # starts from zero, ramps in
    assert out[-1][0]["shoulder_lift.pos"] == 0.0  # fully off after the free phase


def test_miss_masks_only_until_the_grasp_is_decided() -> None:
    phases = ["approach"] * 5 + ["descend"] * 15 + ["close"] * 20 + ["back_off"] * 20 + ["approach"] * 10
    retries = [0] * 40 + [1] * 30
    p, out = _run("miss", phases, retries=retries)
    masks = [m for _, m in out]
    assert not all(masks)
    first_masked = masks.index(False)
    last_masked = len(masks) - 1 - masks[::-1].index(False)
    assert phases[first_masked] == "descend"
    assert last_masked < 40  # nothing masked from the back-off on
    assert p.summary()["masked_ticks"] == masks.count(False)


def test_miss_releases_when_the_target_is_skipped() -> None:
    p = Perturber("miss", 1, DT)
    masks = []
    for i in range(40):
        ph, obj = ("descend", "plum") if i < 20 else ("approach", "pear")
        _, m = p.apply(i, ph, obj, 0, dict(CLEAN), 0.2)
        masks.append(m)
    assert all(masks[20:])


def test_none_and_world_never_change_actions() -> None:
    for kind in ("none", "world"):
        _, out = _run(kind, ["approach"] * 10 + ["descend"] * 10)
        assert all(ex == CLEAN and m for ex, m in out)


def test_descend_push_ramps_smoothly_in_descend_and_clears_before_close() -> None:
    phases = ["approach"] * 15 + ["descend"] * 25 + ["close"] * 15
    _, out = _run("descend_push", phases)
    pan = [ex["shoulder_pan.pos"] for ex, _ in out]
    assert all(v == 0.0 for v in pan[:15])
    assert max(abs(v) for v in pan[15:40]) > 1.0
    assert pan[-1] == 0.0
    assert all(mask for _, mask in out)
