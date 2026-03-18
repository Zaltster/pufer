"""Standing balance Gymnasium environment for the Unitree G1."""
from __future__ import annotations

import math
from dataclasses import dataclass

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from .controller import StandingController
from .model import ModelIds, create_model_and_data, reset_to_home
from .specs import (
    IMU_ACCEL_PELVIS,
    IMU_ACCEL_TORSO,
    IMU_GYRO_PELVIS,
    IMU_GYRO_TORSO,
    JOINT_ORDER,
    NUM_JOINTS,
)


def _roll_pitch_from_body(body_xmat: np.ndarray) -> tuple[float, float]:
    rotation = body_xmat.reshape(3, 3)
    pitch = math.asin(float(np.clip(-rotation[2, 0], -1.0, 1.0)))
    roll = math.atan2(float(rotation[2, 1]), float(rotation[2, 2]))
    return roll, pitch


@dataclass
class StandMetrics:
    torso_height: float
    torso_roll: float
    torso_pitch: float
    foot_load_sum: float


class HumanoidStandEnv(gym.Env[np.ndarray, np.ndarray]):
    metadata = {"render_modes": ["human"], "render_fps": 500}

    def __init__(self, world: str = "flat_floor", frame_skip: int = 5, reset_settle_steps: int = 25) -> None:
        super().__init__()
        self.world = world
        self.frame_skip = frame_skip
        self.reset_settle_steps = reset_settle_steps
        self.model, self.data, self.ids = create_model_and_data(world=world)
        self.controller = StandingController(self.model, self.ids)

        # Observation: roll/pitch/height(3) + imu_accel(3) + imu_gyro(3)
        #   + pelvis_accel(3) + pelvis_gyro(3)
        #   + joint_pos(N) + joint_vel(N)
        n = NUM_JOINTS
        obs_size = 3 + 3 + 3 + 3 + 3 + n * 2
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(obs_size,), dtype=np.float64)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(n,), dtype=np.float64)

    def _sensor(self, name: str) -> np.ndarray:
        return self.data.sensor(name).data.copy()

    def _joint_positions(self) -> np.ndarray:
        return np.array([self.data.qpos[qid] for qid in self.ids.qpos_ids], dtype=np.float64)

    def _joint_velocities(self) -> np.ndarray:
        return np.array([self.data.qvel[did] for did in self.ids.dof_ids], dtype=np.float64)

    def _foot_loads(self) -> np.ndarray:
        left = float(np.linalg.norm(self.data.cfrc_ext[self.ids.left_foot_body_id][3:6]))
        right = float(np.linalg.norm(self.data.cfrc_ext[self.ids.right_foot_body_id][3:6]))
        return np.array([left, right], dtype=np.float64)

    def _metrics(self) -> StandMetrics:
        roll, pitch = _roll_pitch_from_body(self.data.xmat[self.ids.torso_body_id])
        return StandMetrics(
            torso_height=float(self.data.xpos[self.ids.torso_body_id][2]),
            torso_roll=roll,
            torso_pitch=pitch,
            foot_load_sum=float(self._foot_loads().sum()),
        )

    def _observation(self) -> np.ndarray:
        metrics = self._metrics()
        return np.concatenate(
            [
                np.array([metrics.torso_roll, metrics.torso_pitch, metrics.torso_height], dtype=np.float64),
                self._sensor(IMU_ACCEL_TORSO),
                self._sensor(IMU_GYRO_TORSO),
                self._sensor(IMU_ACCEL_PELVIS),
                self._sensor(IMU_GYRO_PELVIS),
                self._joint_positions(),
                self._joint_velocities(),
            ]
        )

    def _terminated(self, metrics: StandMetrics) -> bool:
        return (
            metrics.torso_height < 0.45
            or abs(metrics.torso_roll) > 0.85
            or abs(metrics.torso_pitch) > 0.75
        )

    def reset(self, *, seed: int | None = None, options: dict | None = None) -> tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        reset_to_home(self.model, self.data, self.ids)
        for _ in range(self.reset_settle_steps):
            self.controller.apply(self.data)
            mujoco.mj_step(self.model, self.data)
        return self._observation(), {"world": self.world}

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict]:
        for _ in range(self.frame_skip):
            self.controller.apply(self.data, action)
            mujoco.mj_step(self.model, self.data)
        metrics = self._metrics()
        terminated = self._terminated(metrics)
        reward = (
            1.0
            - 1.2 * abs(metrics.torso_roll)
            - 1.2 * abs(metrics.torso_pitch)
            - 0.01 * float(np.square(action).sum())
            + 0.0015 * min(metrics.foot_load_sum, 300.0)
        )
        return self._observation(), reward, terminated, False, metrics.__dict__
