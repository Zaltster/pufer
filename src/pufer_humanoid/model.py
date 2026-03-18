from __future__ import annotations

from dataclasses import dataclass

import mujoco

from .mjcf import build_scene_xml
from .specs import (
    HOME_QPOS,
    JOINT_ORDER,
    LEFT_FOOT_BODY,
    LEFT_HAND_BODY,
    NOMINAL_JOINT_POSITIONS,
    PELVIS_BODY,
    RIGHT_FOOT_BODY,
    RIGHT_HAND_BODY,
    TORSO_BODY,
)


@dataclass(frozen=True)
class ModelIds:
    # Joint / actuator indices (in JOINT_ORDER)
    joint_ids: tuple[int, ...]
    actuator_ids: tuple[int, ...]
    dof_ids: tuple[int, ...]
    qpos_ids: tuple[int, ...]
    # Key body IDs
    pelvis_body_id: int
    torso_body_id: int
    left_foot_body_id: int
    right_foot_body_id: int
    left_hand_body_id: int
    right_hand_body_id: int


def _name_to_id(model: mujoco.MjModel, kind: mujoco.mjtObj, name: str) -> int:
    object_id = mujoco.mj_name2id(model, kind, name)
    if object_id < 0:
        raise KeyError(f"Missing {kind!s} named {name}")
    return object_id


def resolve_ids(model: mujoco.MjModel) -> ModelIds:
    joint_ids = tuple(_name_to_id(model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in JOINT_ORDER)
    # G1 actuator names match joint names
    actuator_ids = tuple(_name_to_id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name) for name in JOINT_ORDER)

    return ModelIds(
        joint_ids=joint_ids,
        actuator_ids=actuator_ids,
        dof_ids=tuple(int(model.jnt_dofadr[jid]) for jid in joint_ids),
        qpos_ids=tuple(int(model.jnt_qposadr[jid]) for jid in joint_ids),
        # Bodies
        pelvis_body_id=_name_to_id(model, mujoco.mjtObj.mjOBJ_BODY, PELVIS_BODY),
        torso_body_id=_name_to_id(model, mujoco.mjtObj.mjOBJ_BODY, TORSO_BODY),
        left_foot_body_id=_name_to_id(model, mujoco.mjtObj.mjOBJ_BODY, LEFT_FOOT_BODY),
        right_foot_body_id=_name_to_id(model, mujoco.mjtObj.mjOBJ_BODY, RIGHT_FOOT_BODY),
        left_hand_body_id=_name_to_id(model, mujoco.mjtObj.mjOBJ_BODY, LEFT_HAND_BODY),
        right_hand_body_id=_name_to_id(model, mujoco.mjtObj.mjOBJ_BODY, RIGHT_HAND_BODY),
    )


def reset_to_home(model: mujoco.MjModel, data: mujoco.MjData, ids: ModelIds) -> None:
    mujoco.mj_resetData(model, data)
    data.qpos[:7] = HOME_QPOS[:7]
    data.qpos[list(ids.qpos_ids)] = NOMINAL_JOINT_POSITIONS
    # Set ctrl to nominal positions (position-controlled actuators)
    data.ctrl[list(ids.actuator_ids)] = NOMINAL_JOINT_POSITIONS
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)


def create_model_and_data(world: str = "flat_floor") -> tuple[mujoco.MjModel, mujoco.MjData, ModelIds]:
    xml = build_scene_xml(world=world)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    ids = resolve_ids(model)
    reset_to_home(model, data, ids)
    return model, data, ids
