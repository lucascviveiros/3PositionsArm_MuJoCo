"""Model loading and physics parameter configuration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SCENE_PATH = PROJECT_ROOT / "models" / "lab_scene.xml"


@dataclass(frozen=True)
class PhysicsConfig:
    """Runtime physics parameters exposed by the experiment interface."""

    gravity_z: float = -9.81
    object_mass: float = 0.1
    object_friction: float = 1.0
    timestep: float = 0.001


def load_lab(
    scene_path: Path | str = DEFAULT_SCENE_PATH,
    physics: PhysicsConfig = PhysicsConfig(),
) -> tuple[mujoco.MjModel, mujoco.MjData]:
    """Load the original Panda scene and apply experiment-level parameters."""

    model = mujoco.MjModel.from_xml_path(str(scene_path))
    model.opt.gravity[2] = physics.gravity_z
    model.opt.timestep = physics.timestep

    cube_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "cube")
    if cube_body < 0:
        raise ValueError("The scene must contain a body named 'cube'.")
    model.body_mass[cube_body] = physics.object_mass

    cube_geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "cube")
    if cube_geom < 0:
        raise ValueError("The scene must contain a geom named 'cube'.")
    model.geom_friction[cube_geom, 0] = physics.object_friction

    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    return model, data


def set_object_parameters(
    model: mujoco.MjModel,
    mass: float | None = None,
    friction: float | None = None,
) -> None:
    """Update object parameters without rebuilding the model."""

    if mass is not None:
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "cube")
        model.body_mass[body_id] = mass
    if friction is not None:
        geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "cube")
        model.geom_friction[geom_id, 0] = friction


def contact_force_norm(model: mujoco.MjModel, data: mujoco.MjData) -> float:
    """Return the maximum normal contact-force magnitude for the current step."""

    maximum = 0.0
    for index in range(data.ncon):
        force = np.zeros(6, dtype=float)
        mujoco.mj_contactForce(model, data, index, force)
        maximum = max(maximum, float(np.linalg.norm(force[:3])))
    return maximum


def has_two_sided_gripper_contact(model: mujoco.MjModel, data: mujoco.MjData) -> bool:
    """Return true only when both Panda finger bodies contact the cube."""

    cube_geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "cube")
    left_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_finger")
    right_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_finger")
    touched_bodies: set[int] = set()

    for index in range(data.ncon):
        contact = data.contact[index]
        if contact.geom1 == cube_geom:
            other_geom = contact.geom2
        elif contact.geom2 == cube_geom:
            other_geom = contact.geom1
        else:
            continue
        other_body = int(model.geom_bodyid[other_geom])
        if other_body in (left_body, right_body):
            touched_bodies.add(other_body)

    return left_body in touched_bodies and right_body in touched_bodies

