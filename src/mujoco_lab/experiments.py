"""Experiment runners for the native Windows CLI and viewer."""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from queue import Empty, Queue
from typing import Callable

import mujoco
import numpy as np

from .controllers import (
    DOWNWARD_QUATERNION,
    ManualJointController,
    PickPlacePlan,
    apply_operational_control,
    make_os_controller,
)
from .metrics import MetricsRecorder


@dataclass
class ExperimentResult:
    name: str
    metrics: MetricsRecorder


def step_simulation(model, data, metrics, target=None, steps=1):
    for _ in range(steps):
        mujoco.mj_step(model, data)
        metrics.record(target)


def run_pick_and_place(model, data, duration: float, on_step: Callable[[], bool | None] | None = None) -> ExperimentResult:
    # The Panda's joint servos already damp motion. Reduce the outer loop's
    # velocity feedback so it does not amplify step-to-step contact oscillations.
    controller = make_os_controller(model, data, task_damping=15.0)
    plan = PickPlacePlan(model, data.site("EEF").xpos)
    # Limit the tendon force for the contact-only demonstration.
    model.actuator("actuator8").forcerange[:] = [-36, 36]
    looping = math.isinf(duration)
    # Retain the latest five minutes at 100 Hz in an open-ended viewer session.
    metrics = MetricsRecorder(model, data, max_samples=30_000 if looping else None)
    sample_stride = max(1, round(0.01 / model.opt.timestep)) if looping else 1
    step = 0
    phase_index = -1
    while data.time < duration:
        if phase_index != plan.index:
            phase_index = plan.index
            phase = phase_index % 8
            cube_xy = data.body("cube").xpos[:2]
            if phase == 0:
                # Recenter the next grasp on the settled cube.
                station_xy = plan.waypoints[phase_index].position[:2]
                plan.offset[:2] = np.clip(cube_xy - station_xy, -0.06, 0.06)
            elif phase == 4:
                # Cancel the offset observed after lifting before placing.
                plan.offset[:2] = np.clip(plan.start[:2] - cube_xy, -0.03, 0.03)
        waypoint = plan.current()
        apply_operational_control(
            model, data, controller, waypoint.position, DOWNWARD_QUATERNION, waypoint.finger_width
        )
        mujoco.mj_step(model, data)
        step += 1
        if (step - 1) % sample_stride == 0:
            mujoco.mj_rnePostConstraint(model, data)
            metrics.record(waypoint.position)
        if on_step is not None and on_step() is False:
            break
        plan.step(model.opt.timestep)
    return ExperimentResult("pick_and_place", metrics)


def run_trajectory_tracking(model, data, duration: float, on_step: Callable[[], None] | None = None) -> ExperimentResult:
    controller = make_os_controller(model, data)
    metrics = MetricsRecorder(model, data)
    start = data.site("EEF").xpos.copy()
    while data.time < duration:
        phase = data.time * 1.5
        target = start + np.array([0.04 * np.sin(phase), 0.05 * np.cos(phase), 0.02 * np.sin(phase * 0.5)])
        apply_operational_control(model, data, controller, target, DOWNWARD_QUATERNION, 0.04)
        mujoco.mj_step(model, data)
        mujoco.mj_rnePostConstraint(model, data)
        metrics.record(target)
        if on_step is not None:
            on_step()
    return ExperimentResult("trajectory_tracking", metrics)


def run_contact_validation(model, data, duration: float, on_step: Callable[[], None] | None = None) -> ExperimentResult:
    metrics = MetricsRecorder(model, data)
    while data.time < duration:
        mujoco.mj_step(model, data)
        mujoco.mj_rnePostConstraint(model, data)
        metrics.record()
        if on_step is not None:
            on_step()
    return ExperimentResult("contact_validation", metrics)


def run_manual_console(model, data, duration: float, on_step: Callable[[], None] | None = None) -> ExperimentResult:
    """Run a native Windows console-controlled joint target experiment."""

    controller = ManualJointController(model, data)
    metrics = MetricsRecorder(model, data)
    commands: Queue[str] = Queue()

    def read_commands() -> None:
        print("Manual control: type 'j0 0.1', 'j3 -0.1', 'home', or 'quit'.")
        while True:
            command = input("> ").strip()
            commands.put(command)
            if command.lower() == "quit":
                return

    threading.Thread(target=read_commands, daemon=True).start()
    while data.time < duration:
        try:
            command = commands.get_nowait()
        except Empty:
            command = ""
        if command:
            if command.lower() == "quit":
                break
            if command.lower() == "home":
                controller.target[:] = data.qpos[:7]
            else:
                parts = command.split()
                if len(parts) == 2 and parts[0].lower().startswith("j"):
                    controller.adjust(int(parts[0][1:]), float(parts[1]))
        controller.apply()
        mujoco.mj_step(model, data)
        mujoco.mj_rnePostConstraint(model, data)
        metrics.record()
        if on_step is not None:
            on_step()
    return ExperimentResult("manual_console", metrics)


EXPERIMENTS: dict[str, Callable] = {
    "pick_and_place": run_pick_and_place,
    "trajectory_tracking": run_trajectory_tracking,
    "contact_validation": run_contact_validation,
    "manual_console": run_manual_console,
}

