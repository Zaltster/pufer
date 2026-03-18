"""Gymnasium environment for velocity-command walking on the Unitree G1."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from .model import ModelIds, create_model_and_data, reset_to_home
from .specs import (
    JOINT_ORDER,
    JOINT_SPECS,
    LOCOMOTION_JOINT_ORDER,
    LOCOMOTION_JOINTS,
    NOMINAL_JOINT_POSITIONS,
    NUM_LOCO_JOINTS,
    ROOT_STAND_HEIGHT,
)

# Indices of locomotion joints within full 43-joint order
_LOCO_INDICES: list[int] = [JOINT_ORDER.index(name) for name in LOCOMOTION_JOINT_ORDER]


@dataclass
class VelocityCommand:
    """Desired base velocity in robot frame: (vx, vy, vyaw)."""
    vx: float = 0.0
    vy: float = 0.0
    vyaw: float = 0.0


def _projected_gravity(body_xmat: np.ndarray) -> np.ndarray:
    """Gravity vector [0,0,-1] expressed in body frame."""
    rot = body_xmat.reshape(3, 3)
    return rot.T @ np.array([0.0, 0.0, -1.0])


class HumanoidWalkEnv(gym.Env[np.ndarray, np.ndarray]):
    """Velocity-tracking walking environment for the Unitree G1.

    Observation (94-dim):
        - base angular velocity in body frame (3)
        - projected gravity vector in body frame (3)
        - velocity command (vx, vy, vyaw) (3)
        - joint positions relative to nominal (29)
        - joint velocities (29)
        - previous actions (29)

    Action (29-dim):
        Position offsets for locomotion joints. Hand joints held at nominal.
    """

    metadata = {"render_modes": ["human"], "render_fps": 50}

    def __init__(
        self,
        world: str = "flat_floor",
        frame_skip: int = 10,
        max_episode_steps: int = 1000,
        action_scale: float = 0.25,
        randomize_friction: bool = True,
        randomize_mass: bool = True,
        apply_pushes: bool = True,
        sensor_noise: bool = True,
    ) -> None:
        super().__init__()
        self.world = world
        self.frame_skip = frame_skip
        self.max_episode_steps = max_episode_steps
        self.action_scale = action_scale
        self.randomize_friction = randomize_friction
        self.randomize_mass = randomize_mass
        self.apply_pushes = apply_pushes
        self.sensor_noise = sensor_noise

        self.model, self.data, self.ids = create_model_and_data(world=world)
        self.dt = self.model.opt.timestep * self.frame_skip

        self.nominal_q = NOMINAL_JOINT_POSITIONS.copy()

        # Spaces
        obs_dim = 3 + 3 + 3 + NUM_LOCO_JOINTS * 3  # 94
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float64)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(NUM_LOCO_JOINTS,), dtype=np.float64)

        # State
        self._step_count = 0
        self._prev_action = np.zeros(NUM_LOCO_JOINTS, dtype=np.float64)
        self._command = VelocityCommand()
        self._feet_air_time = np.zeros(2, dtype=np.float64)
        self._last_contacts = np.zeros(2, dtype=bool)

        # Store defaults for domain randomization
        self._default_geom_friction = self.model.geom_friction.copy()
        self._default_body_mass = self.model.body_mass.copy()

        self._target_height = ROOT_STAND_HEIGHT

        # Reward weights
        self._rw = {
            "lin_vel_x": 1.5,
            "lin_vel_y": 0.8,
            "ang_vel_yaw": 0.5,
            "lin_vel_z": -2.0,
            "ang_vel_xy": -0.05,
            "orientation": -5.0,
            "torques": -2e-5,
            "joint_acc": -2.5e-7,
            "action_rate": -0.01,
            "joint_limits": -10.0,
            "base_height": -30.0,
            "collision": -1.0,
            "feet_air_time": 1.0,
            "foot_slip": -0.1,
        }

    def _sample_command(self, rng: np.random.Generator) -> VelocityCommand:
        if rng.random() < 0.40:
            return VelocityCommand(0.0, 0.0, 0.0)
        return VelocityCommand(
            vx=float(rng.uniform(-0.5, 1.5)),
            vy=float(rng.uniform(-0.5, 0.5)),
            vyaw=float(rng.uniform(-1.0, 1.0)),
        )

    def _apply_domain_randomization(self, rng: np.random.Generator) -> None:
        if self.randomize_friction:
            self.model.geom_friction[:] = self._default_geom_friction * rng.uniform(0.5, 2.0)
        if self.randomize_mass:
            for i in range(self.model.nbody):
                self.model.body_mass[i] = self._default_body_mass[i] * rng.uniform(0.9, 1.1)

    def _foot_contacts(self) -> tuple[bool, bool]:
        """Check foot contacts via cfrc_ext (contact force on foot bodies)."""
        left = float(np.linalg.norm(self.data.cfrc_ext[self.ids.left_foot_body_id][3:6])) > 1.0
        right = float(np.linalg.norm(self.data.cfrc_ext[self.ids.right_foot_body_id][3:6])) > 1.0
        return left, right

    def _get_obs(self) -> np.ndarray:
        torso_xmat = self.data.xmat[self.ids.torso_body_id].reshape(3, 3)
        ang_vel_world = self.data.qvel[3:6].copy()
        ang_vel_body = torso_xmat.T @ ang_vel_world
        proj_grav = _projected_gravity(self.data.xmat[self.ids.torso_body_id])
        cmd = np.array([self._command.vx, self._command.vy, self._command.vyaw])

        q_all = np.array([self.data.qpos[self.ids.qpos_ids[i]] for i in _LOCO_INDICES], dtype=np.float64)
        q_nominal = self.nominal_q[_LOCO_INDICES]
        dq = q_all - q_nominal
        qvel = np.array([self.data.qvel[self.ids.dof_ids[i]] for i in _LOCO_INDICES], dtype=np.float64)

        obs = np.concatenate([ang_vel_body, proj_grav, cmd, dq, qvel, self._prev_action])

        if self.sensor_noise:
            obs[:3] += self.np_random.normal(0, 0.01, 3)
            obs[3:6] += self.np_random.normal(0, 0.005, 3)
            obs[9:9+NUM_LOCO_JOINTS] += self.np_random.normal(0, 0.005, NUM_LOCO_JOINTS)
            obs[9+NUM_LOCO_JOINTS:9+2*NUM_LOCO_JOINTS] += self.np_random.normal(0, 0.05, NUM_LOCO_JOINTS)

        return obs

    def _apply_action(self, action: np.ndarray) -> None:
        clipped = np.clip(action, -1.0, 1.0)
        target = self.nominal_q.copy()
        for i_loco, i_full in enumerate(_LOCO_INDICES):
            target[i_full] += clipped[i_loco] * self.action_scale

        for _ in range(self.frame_skip):
            # Position-controlled: ctrl = desired positions
            self.data.ctrl[list(self.ids.actuator_ids)] = target
            mujoco.mj_step(self.model, self.data)

        if self.apply_pushes and self.np_random.random() < 0.005:
            push = self.np_random.uniform(-15.0, 15.0, size=3)
            self.data.qvel[0:3] += push / max(sum(self.model.body_mass), 1.0)

    def _compute_rewards(self, action: np.ndarray) -> tuple[float, dict[str, float]]:
        rw = self._rw
        torso_xmat = self.data.xmat[self.ids.torso_body_id].reshape(3, 3)
        lin_vel_body = torso_xmat.T @ self.data.qvel[0:3].copy()
        ang_vel_body = torso_xmat.T @ self.data.qvel[3:6].copy()
        cmd = self._command

        r_lin_vel_x = rw["lin_vel_x"] * math.exp(-(cmd.vx - lin_vel_body[0]) ** 2 / 0.25)
        r_lin_vel_y = rw["lin_vel_y"] * math.exp(-(cmd.vy - lin_vel_body[1]) ** 2 / 0.25)
        r_ang_vel_yaw = rw["ang_vel_yaw"] * math.exp(-(cmd.vyaw - ang_vel_body[2]) ** 2 / 0.25)
        r_lin_vel_z = rw["lin_vel_z"] * lin_vel_body[2] ** 2
        r_ang_vel_xy = rw["ang_vel_xy"] * (ang_vel_body[0] ** 2 + ang_vel_body[1] ** 2)

        proj_grav = _projected_gravity(self.data.xmat[self.ids.torso_body_id])
        r_orientation = rw["orientation"] * (proj_grav[0] ** 2 + proj_grav[1] ** 2)

        # Torque penalty via actuator force
        r_torques = rw["torques"] * float(np.sum(self.data.actuator_force ** 2))

        qvel_loco = np.array([self.data.qvel[self.ids.dof_ids[i]] for i in _LOCO_INDICES], dtype=np.float64)
        r_joint_acc = rw["joint_acc"] * float(np.sum((qvel_loco / self.dt) ** 2))
        r_action_rate = rw["action_rate"] * float(np.sum((action - self._prev_action) ** 2))

        # Joint limits
        joint_limit_cost = 0.0
        for i_loco, i_full in enumerate(_LOCO_INDICES):
            jid = self.ids.joint_ids[i_full]
            low = self.model.jnt_range[jid][0]
            high = self.model.jnt_range[jid][1]
            q = float(self.data.qpos[self.ids.qpos_ids[i_full]])
            margin = 0.1 * (high - low)
            if q < low + margin:
                joint_limit_cost += ((low + margin - q) / margin) ** 2
            elif q > high - margin:
                joint_limit_cost += ((q - high + margin) / margin) ** 2
        r_joint_limits = rw["joint_limits"] * joint_limit_cost

        height = float(self.data.xpos[self.ids.torso_body_id][2])
        r_base_height = rw["base_height"] * (height - self._target_height) ** 2

        n_self_contacts = 0
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            b1 = self.model.geom_bodyid[c.geom1]
            b2 = self.model.geom_bodyid[c.geom2]
            if b1 == 0 or b2 == 0:
                continue
            n_self_contacts += 1
        r_collision = rw["collision"] * n_self_contacts

        left_contact, right_contact = self._foot_contacts()
        contacts = np.array([left_contact, right_contact])
        self._feet_air_time += self.dt
        first_contact = contacts & ~self._last_contacts
        r_feet_air_time = rw["feet_air_time"] * float(np.sum((self._feet_air_time - 0.5) * first_contact))
        self._feet_air_time[contacts] = 0.0
        self._last_contacts = contacts.copy()

        slip_cost = 0.0
        for foot_id, in_contact in [(self.ids.left_foot_body_id, left_contact), (self.ids.right_foot_body_id, right_contact)]:
            if in_contact:
                foot_vel = self.data.cvel[foot_id][3:6]
                slip_cost += float(np.sum(foot_vel[:2] ** 2))
        r_foot_slip = rw["foot_slip"] * slip_cost

        rewards = {
            "lin_vel_x": r_lin_vel_x, "lin_vel_y": r_lin_vel_y, "ang_vel_yaw": r_ang_vel_yaw,
            "lin_vel_z": r_lin_vel_z, "ang_vel_xy": r_ang_vel_xy, "orientation": r_orientation,
            "torques": r_torques, "joint_acc": r_joint_acc, "action_rate": r_action_rate,
            "joint_limits": r_joint_limits, "base_height": r_base_height, "collision": r_collision,
            "feet_air_time": r_feet_air_time, "foot_slip": r_foot_slip,
        }
        return float(sum(rewards.values())), rewards

    def _terminated(self) -> bool:
        height = float(self.data.xpos[self.ids.torso_body_id][2])
        proj_grav = _projected_gravity(self.data.xmat[self.ids.torso_body_id])
        return height < 0.35 or (proj_grav[0] ** 2 + proj_grav[1] ** 2) > 0.7

    def reset(self, *, seed: int | None = None, options: dict | None = None) -> tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        reset_to_home(self.model, self.data, self.ids)
        self._apply_domain_randomization(self.np_random)

        # Settle with nominal positions
        for _ in range(50):
            self.data.ctrl[list(self.ids.actuator_ids)] = self.nominal_q
            mujoco.mj_step(self.model, self.data)

        self._command = self._sample_command(self.np_random)
        self._step_count = 0
        self._prev_action = np.zeros(NUM_LOCO_JOINTS, dtype=np.float64)
        self._feet_air_time = np.zeros(2, dtype=np.float64)
        self._last_contacts = np.zeros(2, dtype=bool)
        return self._get_obs(), {"command": (self._command.vx, self._command.vy, self._command.vyaw)}

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict]:
        action = np.asarray(action, dtype=np.float64)
        self._apply_action(action)
        reward, reward_components = self._compute_rewards(action)
        self._prev_action = action.copy()
        self._step_count += 1
        terminated = self._terminated()
        truncated = self._step_count >= self.max_episode_steps

        if self._step_count % 500 == 0:
            self._command = self._sample_command(self.np_random)

        info = {
            "command": (self._command.vx, self._command.vy, self._command.vyaw),
            "rewards": reward_components,
            "height": float(self.data.xpos[self.ids.torso_body_id][2]),
        }
        return self._get_obs(), reward, terminated, truncated, info
