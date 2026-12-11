"""Automated smoke and physics validation tests."""

from pathlib import Path
import os
import sys

os.environ["MUJOCO_GL"] = "glfw"

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from mujoco_lab.controllers import compute_panda_ik_delta, make_os_controller  # noqa: E402
from mujoco_lab.experiments import run_contact_validation, run_pick_and_place  # noqa: E402
from mujoco_lab.model import PhysicsConfig, has_two_sided_gripper_contact, load_lab  # noqa: E402


def test_scene_compiles_and_contains_panda():
    model, data = load_lab()
    assert model.nq >= 16
    assert model.nu == 8
    assert model.site("EEF").id >= 0
    assert data.time == 0.0


def test_physics_parameters_are_applied():
    model, _ = load_lab(physics=PhysicsConfig(gravity_z=-3.0, object_mass=0.6, object_friction=0.4))
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "cube")
    geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "cube")
    assert model.opt.gravity[2] == -3.0
    assert model.body_mass[body_id] == 0.6
    assert model.geom_friction[geom_id, 0] == 0.4


def test_ik_and_operational_controller_are_finite():
    model, data = load_lab()
    mujoco.mj_forward(model, data)
    current = data.site("EEF").xpos.copy()
    delta = compute_panda_ik_delta(model, data, current + np.array([0.01, 0.0, 0.01]))
    assert delta.shape == (7,)
    assert np.isfinite(delta).all()
    torques = make_os_controller(model, data).compute_control_signal(current, np.array([0.0, 1.0, 0.0, 0.0]))
    assert torques.shape == (7,)
    assert np.isfinite(torques).all()


def test_contact_validation_records_samples():
    model, data = load_lab()
    result = run_contact_validation(model, data, 0.05)
    assert result.metrics.samples
    assert result.metrics.summary()["samples"] > 0


def test_pick_and_place_produces_metrics():
    model, data = load_lab()
    result = run_pick_and_place(model, data, 0.05)
    assert result.metrics.samples
    assert np.isfinite(result.metrics.summary()["max_position_error"])


def test_pick_and_place_completes_two_contact_only_triangles():
    model, data = load_lab()
    assert not np.any(model.eq_type == mujoco.mjtEq.mjEQ_WELD)
    checkpoints = iter(
        (time + offset, station, lifted)
        for offset in (0, 50.4)
        for time, station, lifted in (
            (7.5, "a", True), (16, "b", False),
            (24.3, "b", True), (32.8, "c", False),
            (41.1, "c", True), (49.6, "a", False),
        )
    )
    checkpoint = next(checkpoints)

    def observe():
        nonlocal checkpoint
        if checkpoint is None or data.time < checkpoint[0]:
            return
        _, station, lifted = checkpoint
        pad = model.geom(f"station_{station}")
        cube = data.body("cube").xpos
        height = cube[2] - (pad.pos[2] + pad.size[1] + model.geom("cube").size[2])
        assert np.linalg.norm(cube[:2] - pad.pos[:2]) < 0.03, (data.time, cube)
        assert has_two_sided_gripper_contact(model, data) == lifted
        if lifted:
            assert height > 0.12
        else:
            assert abs(height) < 0.004
        checkpoint = next(checkpoints, None)
        return checkpoint is not None

    run_pick_and_place(model, data, float("inf"), observe)
    assert checkpoint is None

