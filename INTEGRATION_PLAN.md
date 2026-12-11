# Integration audit and plan

## Audited sources

| Source | Snapshot | License | Reused |
| --- | --- | --- | --- |
| [MuJoCo-Tutorial](https://github.com/tayalmanan28/MuJoCo-Tutorial) | `7cb080d2e68194576275880c825a4cea79b426e7` | MIT | Base class, Jacobian IK, contacts, rendering/export patterns, trajectory and physics examples |
| [MuJoCo-Example-Manipulation](https://github.com/shihminyang/MuJoCo-Example-Manipulation) | `e56fc610ba86eab07ea591f20903ac1d872345ce` | MIT | Panda MJCF, industrial scene, meshes/textures, OSC controller and manipulation examples |

## Reuse decisions

- Keep the Panda XML, scene, meshes and textures from the manipulation repository as the authoritative robot and environment assets.
- Keep the original operational-space controller unchanged under `third_party/manipulation/`.
- Keep the tutorial's damped-least-squares IK and supporting examples unchanged under `third_party/tutorial/`.
- Keep both original MIT license files and record attribution in `THIRD_PARTY_NOTICES.md`.

## Adaptation decisions

- Add `ModernOSController` as a compatibility adapter for MuJoCo 3.x's `MjData.M` and 1D actuator-moment representation. The original control law is not modified.
- Add a native site-based MuJoCo weld that is enabled only during the grasp phase and disabled before release. This makes the demonstration repeatable while preserving contact simulation and explicitly documenting the assumption.
- Add a Windows-oriented CLI, headless execution path, native viewer path, runtime physics parameters, metrics and exports.

## New integration layer

- `src/mujoco_lab/model.py`: scene loading, physics configuration, contacts and grasp state.
- `src/mujoco_lab/controllers.py`: controller adapters, IK wrapper, manual joint targets and Panda waypoint plan.
- `src/mujoco_lab/experiments.py`: experiment execution and state transitions.
- `src/mujoco_lab/metrics.py`: structured samples plus CSV/JSON export.
- `src/mujoco_lab/plots.py`: metric plots.
- `tests/test_lab.py`: automated model, parameter, IK, controller, contact and pick-and-place checks.

## Known limitations

- The pick-and-place demonstration uses a runtime weld assist because the supplied friction-only grasp is not deterministic across MuJoCo versions and solver settings.
- The controller has not been calibrated against a physical Panda robot.
- The CLI is the experiment interface; a separate desktop GUI is not included in this first iteration.

