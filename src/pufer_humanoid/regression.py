from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco
import numpy as np

from .controller import StandingController
from .model import create_model_and_data


@dataclass(frozen=True)
class StandingRegressionResult:
    success: bool
    steps: int
    duration_s: float
    min_torso_height: float
    max_abs_roll: float
    max_abs_pitch: float
    mean_foot_load_sum: float


def _roll_pitch(body_xmat: np.ndarray) -> tuple[float, float]:
    rotation = body_xmat.reshape(3, 3)
    pitch = math.asin(float(np.clip(-rotation[2, 0], -1.0, 1.0)))
    roll = math.atan2(float(rotation[2, 1]), float(rotation[2, 2]))
    return roll, pitch


def run_standing_regression(
    steps: int = 3000,
    world: str = "flat_floor",
    warmup_steps: int = 50,
) -> StandingRegressionResult:
    model, data, ids = create_model_and_data(world=world)
    controller = StandingController(model, ids)

    min_torso_height = float("inf")
    max_abs_roll = 0.0
    max_abs_pitch = 0.0
    accumulated_foot_load_sum = 0.0
    foot_load_samples = 0
    success = True

    for step in range(steps):
        controller.apply(data)
        mujoco.mj_step(model, data)

        torso_height = float(data.xpos[ids.torso_body_id][2])
        roll, pitch = _roll_pitch(data.xmat[ids.torso_body_id])
        left_load = float(np.linalg.norm(data.cfrc_ext[ids.left_foot_body_id][3:6]))
        right_load = float(np.linalg.norm(data.cfrc_ext[ids.right_foot_body_id][3:6]))
        foot_load_sum = left_load + right_load

        min_torso_height = min(min_torso_height, torso_height)
        max_abs_roll = max(max_abs_roll, abs(roll))
        max_abs_pitch = max(max_abs_pitch, abs(pitch))
        if step >= warmup_steps:
            accumulated_foot_load_sum += foot_load_sum
            foot_load_samples += 1

        if torso_height < 0.45 or abs(roll) > 0.85 or abs(pitch) > 0.75:
            success = False
            break

    return StandingRegressionResult(
        success=success,
        steps=steps,
        duration_s=steps * model.opt.timestep,
        min_torso_height=min_torso_height,
        max_abs_roll=max_abs_roll,
        max_abs_pitch=max_abs_pitch,
        mean_foot_load_sum=0.0 if foot_load_samples == 0 else accumulated_foot_load_sum / foot_load_samples,
    )
