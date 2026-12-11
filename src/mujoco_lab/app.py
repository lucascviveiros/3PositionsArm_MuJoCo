"""Application entry points for interactive and headless experiments."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import mujoco
import mujoco.viewer

from .experiments import EXPERIMENTS
from .model import PhysicsConfig, load_lab
from .plots import export_metrics_plot


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="MuJoCo Physics Lab")
    parser.add_argument("--experiment", choices=sorted(EXPERIMENTS), default="pick_and_place")
    parser.add_argument("--duration", type=float, default=8.0)
    parser.add_argument("--headless", action="store_true", help="Run without the interactive viewer")
    parser.add_argument("--loop", action="store_true", help="Repeat pick-and-place until the viewer closes")
    parser.add_argument(
        "--keep-open",
        action="store_true",
        help="Keep the native viewer open after the experiment completes",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--gravity", type=float, default=-9.81)
    parser.add_argument("--mass", type=float, default=0.1)
    parser.add_argument("--friction", type=float, default=1.0)
    return parser


def run_viewer(model, data, runner, duration: float, keep_open: bool = False):
    """Run an experiment while displaying the built-in native viewer."""

    with mujoco.viewer.launch_passive(model, data) as viewer:
        frontview_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "frontview")
        if frontview_id >= 0:
            with viewer.lock():
                viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
                viewer.cam.fixedcamid = frontview_id
        start = time.perf_counter()
        next_frame = 0.0

        def render_step() -> bool:
            nonlocal next_frame
            if not viewer.is_running():
                return False
            if data.time >= next_frame:
                viewer.sync()
                delay = start + data.time - time.perf_counter()
                if delay > 0:
                    time.sleep(delay)
                next_frame = data.time + 1 / 60
            return True

        result = runner(model, data, duration, on_step=render_step)
        if viewer.is_running():
            viewer.sync()
        if keep_open and viewer.is_running():
            print("Experiment complete. Close the MuJoCo viewer to finish.")
            while viewer.is_running():
                viewer.sync()
                time.sleep(0.05)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.loop and (args.headless or args.experiment != "pick_and_place"):
        parser.error("--loop requires interactive pick_and_place")
    model, data = load_lab(
        physics=PhysicsConfig(
            gravity_z=args.gravity,
            object_mass=args.mass,
            object_friction=args.friction,
        )
    )
    runner = EXPERIMENTS[args.experiment]
    if args.headless:
        result = runner(model, data, args.duration)
    else:
        duration = float("inf") if args.loop else args.duration
        result = run_viewer(model, data, runner, duration, keep_open=args.keep_open)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    result.metrics.export_csv(args.output_dir / f"{result.name}_metrics.csv")
    result.metrics.export_summary(args.output_dir / f"{result.name}_summary.json")
    export_metrics_plot(result.metrics, args.output_dir / f"{result.name}_metrics.png")
    print(json.dumps({"experiment": result.name, **result.metrics.summary()}, indent=2))
    return 0

