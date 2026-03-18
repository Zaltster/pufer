from __future__ import annotations

import argparse
import time

import mujoco
import mujoco.viewer
import numpy as np

from .controller import StandingController
from .model import create_model_and_data
from .regression import run_standing_regression


def _parse_view_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch the unsupported standing viewer.")
    parser.add_argument("--seconds", type=float, default=20.0, help="Viewer runtime.")
    parser.add_argument("--world", type=str, default="flat_floor", choices=["flat_floor", "clinic_corridor"])
    return parser.parse_args()


def _parse_regression_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the unsupported standing regression.")
    parser.add_argument("--steps", type=int, default=3000, help="Simulation steps.")
    parser.add_argument("--world", type=str, default="flat_floor", choices=["flat_floor", "clinic_corridor"])
    return parser.parse_args()


def view_stand() -> None:
    args = _parse_view_args()
    model, data, ids = create_model_and_data(world=args.world)
    controller = StandingController(model, ids)
    deadline = time.time() + args.seconds

    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.azimuth = 135
        viewer.cam.elevation = -18
        viewer.cam.distance = 2.2
        viewer.cam.lookat[:] = np.array([0.0, 0.0, 0.8], dtype=np.float64)
        while viewer.is_running() and time.time() < deadline:
            step_start = time.time()
            controller.apply(data)
            mujoco.mj_step(model, data)
            viewer.sync()
            remaining = model.opt.timestep - (time.time() - step_start)
            if remaining > 0:
                time.sleep(remaining)


def run_standing_regression_cli() -> None:
    args = _parse_regression_args()
    result = run_standing_regression(steps=args.steps, world=args.world)
    print(
        f"success={result.success} steps={result.steps} duration_s={result.duration_s:.3f} "
        f"min_torso_height={result.min_torso_height:.4f} max_abs_roll={result.max_abs_roll:.4f} "
        f"max_abs_pitch={result.max_abs_pitch:.4f} mean_foot_load_sum={result.mean_foot_load_sum:.4f}"
    )
    raise SystemExit(0 if result.success else 1)
