"""Controllers and trajectory orchestration.

The operational-space implementation itself is reused literally from
MuJoCo-Example-Manipulation. This module only supplies the lab-level adapters.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from third_party.manipulation.controllers.os_controller import OSController
from third_party.tutorial.examples.inverse_kinematics import ik_step


PANDA_NULL = np.array([0.0, -0.7853, 0.0, -2.35609, 0.0, 1.57079, 0.7853])
DOWNWARD_QUATERNION = np.array([0.0, 1.0, 0.0, 0.0])


def make_os_controller(
    model: mujoco.MjModel, data: mujoco.MjData, *, task_damping: float = 48.99
) -> OSController:
    config = {
        "null": {"qpos": PANDA_NULL.tolist()},
        "gains": {
            "position": {"kp": 600.0, "kd": task_damping},
            "orientation": {"kp": 600.0, "kd": task_damping},
            "nullspace": {"kp": 1.0, "kd": 1.0},
        },
    }
    return ModernOSController(model, data, config)


class _ModernDataProxy:
    """Expose the legacy actuator-moment matrix expected by the source controller."""

    def __init__(self, data: mujoco.MjData):
        self._data = data
        moment = np.asarray(data.actuator_moment)
        self.actuator_moment = np.diag(moment) if moment.ndim == 1 else moment

    def __getattr__(self, name):
        return getattr(self._data, name)


class ModernOSController(OSController):
    """Compatibility adapter for MuJoCo 3.x's renamed packed mass matrix.

    The reused controller was written against an older Python binding where
    ``MjData.qM`` exposed the packed mass matrix. MuJoCo 3.x exposes the same
    data as ``MjData.M``. The control law remains the original implementation.
    """

    def __init__(self, model, data, config, eef_name="EEF"):
        self._raw_data = data
        super().__init__(model, data, config, eef_name)
        self.data = _ModernDataProxy(data)

    def _compute_jacobian(self):
        jac_pos = np.zeros((3, self.model.nv))
        jac_rot = np.zeros((3, self.model.nv))
        mujoco.mj_jacSite(self.model, self._raw_data, jac_pos, jac_rot, self.eef_id)
        return np.concatenate((jac_pos[:, self.joint_ids], jac_rot[:, self.joint_ids]), axis=0)

    def _compute_mass_matrix(self):
        nv = self.model.nv
        mass = np.zeros((nv, nv))
        mujoco.mj_fullM(self.model, self._raw_data, mass)
        mass = mass[self.joint_ids, :][:, self.joint_ids]

        mass_inv = np.linalg.inv(mass)
        mx_inv = self.jac @ mass_inv @ self.jac.T
        if abs(np.linalg.det(mx_inv)) >= 1e-2:
            mx = np.linalg.inv(mx_inv)
        else:
            mx = np.linalg.pinv(mx_inv, rcond=1e-2)
        return mass, mx


def apply_operational_control(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    controller: OSController,
    target_pos: np.ndarray,
    target_quat: np.ndarray = DOWNWARD_QUATERNION,
    finger_width: float = 0.04,
) -> None:
    torques = controller.compute_control_signal(target_pos, target_quat)
    data.ctrl[:7] = torques[:7]
    data.ctrl[7] = finger_width


def compute_panda_ik_delta(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    target_pos: np.ndarray,
    step_size: float = 0.5,
    damping: float = 1e-4,
) -> np.ndarray:
    """Use the tutorial's damped least-squares Jacobian IK on the Panda EEF."""

    delta = ik_step(model, data, target_pos, site_name="EEF", step_size=step_size, damping=damping)
    return delta[:7].copy()


@dataclass
class Waypoint:
    position: np.ndarray
    finger_width: float
    duration: float


class PickPlacePlan:
    """Slow, physical A -> B -> C -> A pick-and-place trajectory."""

    def __init__(self, model, start: np.ndarray) -> None:
        stations = []
        for name in "abc":
            pad = model.geom(f"station_{name}")
            station = pad.pos.copy()
            # The fingertip pads sit above the EEF reference point.
            station[2] += pad.size[1] + model.geom("cube").size[2] - 0.018
            stations.append(station)
        self.waypoints: list[Waypoint] = []
        self.start = start.copy()
        self.start_width = 0.04
        self.offset = np.zeros(3)

        for source, destination in zip(stations, stations[1:] + stations[:1]):
            source_high = source + np.array([0.0, 0.0, 0.16])
            destination_high = destination + np.array([0.0, 0.0, 0.16])
            self.waypoints.extend(
                [
                    Waypoint(source_high, 0.04, 2.0),
                    Waypoint(source, 0.04, 2.0),
                    Waypoint(source, 0.018, 1.2),
                    Waypoint(source_high, 0.018, 2.0),
                    Waypoint(destination_high, 0.018, 4.0),
                    Waypoint(destination, 0.018, 2.3),
                    Waypoint(destination, 0.04, 1.3),
                    Waypoint(destination_high, 0.04, 2.0),
                ]
            )
        self.index = 0
        self.elapsed = 0.0

    def current(self) -> Waypoint:
        waypoint = self.waypoints[self.index]
        fraction = self.elapsed / waypoint.duration
        blend = fraction**3 * (10 - 15 * fraction + 6 * fraction**2)
        return Waypoint(
            self.start + blend * (waypoint.position + self.offset - self.start),
            self.start_width + blend * (waypoint.finger_width - self.start_width),
            waypoint.duration,
        )

    def step(self, dt: float) -> None:
        waypoint = self.waypoints[self.index]
        self.elapsed += dt
        if self.elapsed >= waypoint.duration:
            self.elapsed = 0.0
            self.start = waypoint.position + self.offset
            self.start_width = waypoint.finger_width
            self.index = (self.index + 1) % len(self.waypoints)


class ManualJointController:
    """Joint-space manual target controller used by the console experiment."""

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData):
        self.model = model
        self.data = data
        self.target = data.qpos[:7].copy()

    def reset(self) -> None:
        self.target = self.data.qpos[:7].copy()

    def adjust(self, joint_index: int, delta: float) -> None:
        if not 0 <= joint_index < 7:
            raise ValueError("joint_index must be between 0 and 6")
        self.target[joint_index] += delta

    def apply(self) -> None:
        error = self.target - self.data.qpos[:7]
        torque = 120.0 * error - 12.0 * self.data.qvel[:7] + self.data.qfrc_bias[:7]
        self.data.ctrl[:7] = np.clip(torque, -87.0, 87.0)
        self.data.ctrl[7] = 0.04

