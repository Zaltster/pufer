"""Unitree G1 humanoid robot specification — derived from MuJoCo Menagerie model."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import numpy as np

WORLD_FRAME: Final[str] = "+x forward, +y left, +z up"
ROBOT_NAME: Final[str] = "Unitree G1"
DEFAULT_WORLD: Final[str] = "flat_floor"

# ---------------------------------------------------------------------------
# Joint specification
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class JointSpec:
    name: str               # Joint name in MJCF (e.g. "left_hip_pitch_joint")
    max_torque: float       # Peak torque from actuatorfrcrange (Nm)


# ---------------------------------------------------------------------------
# Physical dimensions (from G1 MJCF)
# ---------------------------------------------------------------------------

ROOT_STAND_HEIGHT: Final[float] = 0.793

# ---------------------------------------------------------------------------
# Joint definitions — G1 with hands: 29 body + 14 hand = 43 joints
# ---------------------------------------------------------------------------

# Legs — 6 per leg = 12
LEFT_LEG_JOINTS: Final[tuple[JointSpec, ...]] = (
    JointSpec("left_hip_pitch_joint", 88.0),
    JointSpec("left_hip_roll_joint", 139.0),
    JointSpec("left_hip_yaw_joint", 88.0),
    JointSpec("left_knee_joint", 139.0),
    JointSpec("left_ankle_pitch_joint", 50.0),
    JointSpec("left_ankle_roll_joint", 50.0),
)

RIGHT_LEG_JOINTS: Final[tuple[JointSpec, ...]] = (
    JointSpec("right_hip_pitch_joint", 88.0),
    JointSpec("right_hip_roll_joint", 139.0),
    JointSpec("right_hip_yaw_joint", 88.0),
    JointSpec("right_knee_joint", 139.0),
    JointSpec("right_ankle_pitch_joint", 50.0),
    JointSpec("right_ankle_roll_joint", 50.0),
)

# Waist — 3
WAIST_JOINTS: Final[tuple[JointSpec, ...]] = (
    JointSpec("waist_yaw_joint", 88.0),
    JointSpec("waist_roll_joint", 50.0),
    JointSpec("waist_pitch_joint", 50.0),
)

# Arms — 7 per arm = 14
LEFT_ARM_JOINTS: Final[tuple[JointSpec, ...]] = (
    JointSpec("left_shoulder_pitch_joint", 25.0),
    JointSpec("left_shoulder_roll_joint", 25.0),
    JointSpec("left_shoulder_yaw_joint", 25.0),
    JointSpec("left_elbow_joint", 25.0),
    JointSpec("left_wrist_roll_joint", 25.0),
    JointSpec("left_wrist_pitch_joint", 5.0),
    JointSpec("left_wrist_yaw_joint", 5.0),
)

RIGHT_ARM_JOINTS: Final[tuple[JointSpec, ...]] = (
    JointSpec("right_shoulder_pitch_joint", 25.0),
    JointSpec("right_shoulder_roll_joint", 25.0),
    JointSpec("right_shoulder_yaw_joint", 25.0),
    JointSpec("right_elbow_joint", 25.0),
    JointSpec("right_wrist_roll_joint", 25.0),
    JointSpec("right_wrist_pitch_joint", 5.0),
    JointSpec("right_wrist_yaw_joint", 5.0),
)

# Hands — 7 per hand = 14
LEFT_HAND_JOINTS: Final[tuple[JointSpec, ...]] = (
    JointSpec("left_hand_thumb_0_joint", 2.45),
    JointSpec("left_hand_thumb_1_joint", 1.4),
    JointSpec("left_hand_thumb_2_joint", 1.4),
    JointSpec("left_hand_middle_0_joint", 1.4),
    JointSpec("left_hand_middle_1_joint", 1.4),
    JointSpec("left_hand_index_0_joint", 1.4),
    JointSpec("left_hand_index_1_joint", 1.4),
)

RIGHT_HAND_JOINTS: Final[tuple[JointSpec, ...]] = (
    JointSpec("right_hand_thumb_0_joint", 2.45),
    JointSpec("right_hand_thumb_1_joint", 1.4),
    JointSpec("right_hand_thumb_2_joint", 1.4),
    JointSpec("right_hand_middle_0_joint", 1.4),
    JointSpec("right_hand_middle_1_joint", 1.4),
    JointSpec("right_hand_index_0_joint", 1.4),
    JointSpec("right_hand_index_1_joint", 1.4),
)

# ---------------------------------------------------------------------------
# Combined joint lists
# ---------------------------------------------------------------------------

ALL_LEG_JOINTS: Final[tuple[JointSpec, ...]] = LEFT_LEG_JOINTS + RIGHT_LEG_JOINTS
ALL_ARM_JOINTS: Final[tuple[JointSpec, ...]] = LEFT_ARM_JOINTS + RIGHT_ARM_JOINTS
ALL_HAND_JOINTS: Final[tuple[JointSpec, ...]] = LEFT_HAND_JOINTS + RIGHT_HAND_JOINTS

# All joints in actuator order (matches MJCF actuator ordering)
JOINT_SPECS: Final[tuple[JointSpec, ...]] = (
    LEFT_LEG_JOINTS + RIGHT_LEG_JOINTS
    + WAIST_JOINTS
    + LEFT_ARM_JOINTS + LEFT_HAND_JOINTS
    + RIGHT_ARM_JOINTS + RIGHT_HAND_JOINTS
)
JOINT_ORDER: Final[tuple[str, ...]] = tuple(spec.name for spec in JOINT_SPECS)
NUM_JOINTS: Final[int] = len(JOINT_SPECS)  # 43

# Locomotion joints = legs + waist + arms (no hands) = 29
LOCOMOTION_JOINTS: Final[tuple[JointSpec, ...]] = (
    LEFT_LEG_JOINTS + RIGHT_LEG_JOINTS
    + WAIST_JOINTS
    + LEFT_ARM_JOINTS + RIGHT_ARM_JOINTS
)
LOCOMOTION_JOINT_ORDER: Final[tuple[str, ...]] = tuple(spec.name for spec in LOCOMOTION_JOINTS)
NUM_LOCO_JOINTS: Final[int] = len(LOCOMOTION_JOINTS)  # 29

# ---------------------------------------------------------------------------
# Standing keyframe (from G1 MJCF keyframe "stand")
# ---------------------------------------------------------------------------

# Joint positions in JOINT_ORDER for standing pose
_STAND_QPOS_BY_NAME: Final[dict[str, float]] = {
    # Legs all zero
    **{j.name: 0.0 for j in ALL_LEG_JOINTS},
    # Waist all zero
    **{j.name: 0.0 for j in WAIST_JOINTS},
    # Arms from keyframe
    "left_shoulder_pitch_joint": 0.2,
    "left_shoulder_roll_joint": 0.2,
    "left_shoulder_yaw_joint": 0.0,
    "left_elbow_joint": 1.28,
    "left_wrist_roll_joint": 0.0,
    "left_wrist_pitch_joint": 0.0,
    "left_wrist_yaw_joint": 0.0,
    "right_shoulder_pitch_joint": 0.2,
    "right_shoulder_roll_joint": -0.2,
    "right_shoulder_yaw_joint": 0.0,
    "right_elbow_joint": 1.28,
    "right_wrist_roll_joint": 0.0,
    "right_wrist_pitch_joint": 0.0,
    "right_wrist_yaw_joint": 0.0,
    # Left hand from keyframe
    "left_hand_thumb_0_joint": 0.0,
    "left_hand_thumb_1_joint": 1.05,
    "left_hand_thumb_2_joint": 0.0,
    "left_hand_middle_0_joint": 0.0,
    "left_hand_middle_1_joint": 0.0,
    "left_hand_index_0_joint": 0.0,
    "left_hand_index_1_joint": 0.0,
    # Right hand from keyframe
    "right_hand_thumb_0_joint": 0.0,
    "right_hand_thumb_1_joint": -1.05,
    "right_hand_thumb_2_joint": 0.0,
    "right_hand_middle_0_joint": 0.0,
    "right_hand_middle_1_joint": 0.0,
    "right_hand_index_0_joint": 0.0,
    "right_hand_index_1_joint": 0.0,
}

NOMINAL_JOINT_POSITIONS: Final[np.ndarray] = np.array(
    [_STAND_QPOS_BY_NAME[name] for name in JOINT_ORDER], dtype=np.float64
)

# Full qpos including freejoint: [x,y,z, qw,qx,qy,qz, joint_positions...]
HOME_QPOS: Final[np.ndarray] = np.array(
    [0.0, 0.0, ROOT_STAND_HEIGHT, 1.0, 0.0, 0.0, 0.0, *NOMINAL_JOINT_POSITIONS.tolist()],
    dtype=np.float64,
)

# ---------------------------------------------------------------------------
# Sensor names (from G1 MJCF)
# ---------------------------------------------------------------------------

IMU_GYRO_TORSO: Final[str] = "imu-torso-angular-velocity"
IMU_ACCEL_TORSO: Final[str] = "imu-torso-linear-acceleration"
IMU_GYRO_PELVIS: Final[str] = "imu-pelvis-angular-velocity"
IMU_ACCEL_PELVIS: Final[str] = "imu-pelvis-linear-acceleration"

# ---------------------------------------------------------------------------
# Body names
# ---------------------------------------------------------------------------

PELVIS_BODY: Final[str] = "pelvis"
TORSO_BODY: Final[str] = "torso_link"
LEFT_FOOT_BODY: Final[str] = "left_ankle_roll_link"
RIGHT_FOOT_BODY: Final[str] = "right_ankle_roll_link"
LEFT_HAND_BODY: Final[str] = "left_wrist_yaw_link"
RIGHT_HAND_BODY: Final[str] = "right_wrist_yaw_link"

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def joint_index(name: str) -> int:
    return JOINT_ORDER.index(name)
