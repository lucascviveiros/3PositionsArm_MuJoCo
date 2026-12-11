# Pick-and-Place Viewer Demonstration

The native MuJoCo viewer repeats `A -> B -> C -> A` until you close the window.

1. Approach the object from above.
2. Lower the end effector.
3. Close the gripper around opposite faces of the cube so the fingers hold it by friction.
4. Lift the object vertically.
5. Transport it to the drop location.
6. Lower the object and open the gripper.
7. Retract the arm after release.
8. Return to the next station and repeat the cycle around the triangle.

## Start without using terminal commands

Double-click:

```text
run_pick_and_place.bat
```

The batch file starts the project from its own directory, enables GLFW and runs `pick_and_place` continuously. Close the viewer to stop the simulation and export up to the latest five minutes of metrics.

## Equivalent PowerShell command

From this project directory:

```powershell
$env:MUJOCO_GL = "glfw"
python run_lab.py --experiment pick_and_place --loop --output-dir outputs/bat_pick_place
```

## Implementation details

- Entry point: `run_lab.py`
- Scene: `models/lab_scene.xml`
- Experiment runner: `src/mujoco_lab/experiments.py`
- Viewer lifecycle: `src/mujoco_lab/app.py`
- Output directory: `outputs/bat_pick_place`

The viewer paces playback against wall-clock time and refreshes at up to 60 Hz. Quintic interpolation smooths arm and gripper targets. The cube is a free rigid body. Contact forces and friction transmit the motion from the fingers to the cube.

## Validation

The two-lap regression test checks bilateral finger contact during all six lifts and verifies that each release leaves the cube resting within 3 cm of the intended station center using the default physics parameters.
