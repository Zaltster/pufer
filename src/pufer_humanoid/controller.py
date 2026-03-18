"""Standing controller for the Unitree G1.

The G1 uses position-controlled actuators (kp=500, dampratio=1),
so we just set ctrl to desired joint positions. No manual PD or
gravity compensation needed — MuJoCo handles it internally.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np

from .model import ModelIds
from .specs import JOINT_ORDER, NOMINAL_JOINT_POSITIONS


@dataclass
class StandingController:
    model: mujoco.MjModel
    ids: ModelIds
    nominal_q: np.ndarray = field(default_factory=lambda: NOMINAL_JOINT_POSITIONS.copy())
    action_scale: float = 0.12

    def desired_joint_positions(self, action: np.ndarray | None = None) -> np.ndarray:
        target = self.nominal_q.copy()
        if action is not None:
            clipped = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
            if clipped.shape != target.shape:
                raise ValueError(f"Expected action shape {target.shape}, received {clipped.shape}")
            target += clipped * self.action_scale
        return target

    def apply(self, data: mujoco.MjData, action: np.ndarray | None = None) -> np.ndarray:
        target = self.desired_joint_positions(action)
        # Position-controlled: ctrl IS the desired joint position
        data.ctrl[list(self.ids.actuator_ids)] = target
        return target
