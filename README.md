# MuJoCo Physics Lab

An independent Windows-native robotics simulation laboratory built with Python and MuJoCo. The lab combines the reusable simulation foundations from the [MuJoCo Tutorial](https://github.com/tayalmanan28/MuJoCo-Tutorial) with the Panda manipulation scene and operational-space controller from [MuJoCo-Example-Manipulation](https://github.com/shihminyang/MuJoCo-Example-Manipulation).

## Implemented capabilities

- Franka Emika Panda arm in an enlarged three-station A-B-C workcell
- Native interactive MuJoCo viewer and headless execution
- Console-driven manual joint target control
- Operational-space Cartesian control using the original manipulation controller
- Damped least-squares Jacobian IK using the original tutorial implementation
- Waypoint-based pick-and-place with gripper control
- Trajectory tracking
- Runtime gravity, mass and friction configuration
- Contact-force, contact-count, speed and end-effector error metrics
- CSV and JSON metric export
- Automated model, controller, physics and experiment smoke tests

## Windows setup

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[test]"
```

## Run experiments

Headless validation and metric export:

```powershell
python run_lab.py --experiment pick_and_place --headless --duration 8
python run_lab.py --experiment trajectory_tracking --headless --duration 5
python run_lab.py --experiment contact_validation --headless --duration 2 --mass 0.6 --friction 0.8
```

Interactive viewer:

```powershell
python run_lab.py --experiment pick_and_place
python run_lab.py --experiment manual_console --duration 60
```

Manual commands are entered in the console while the viewer is open, for example `j0 0.1`, `j3 -0.1`, `home`, or `quit`.

Run tests:

```powershell
pytest -q
```

## Integration approach

The original implementation files are retained under `third_party/` without rewriting their contents. The original Panda model, mesh assets and industrial scene are retained under `assets/franka_emika_panda/`. The `src/mujoco_lab/` package provides only the integration layer: runtime configuration, experiment orchestration, metrics, exports and tests.

## Scope and limitations

- The interface is intentionally a native CLI plus MuJoCo viewer; it is not a separate desktop GUI.
- The current pick-and-place plan is waypoint-based and tuned for the supplied scene. It is not a general-purpose task planner.
- IK is used as a planning utility while the executed Panda motion uses the reused operational-space controller.
- No claim is made that the simulation has been calibrated against a physical robot. Calibration data and real-world validation remain future work.

