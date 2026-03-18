"""Comprehensive robot diagnostic: tests every joint, sensor, and camera."""
from __future__ import annotations

import sys

import mujoco
import numpy as np

from pufer_humanoid.controller import StandingController
from pufer_humanoid.model import create_model_and_data, reset_to_home
from pufer_humanoid.specs import (
    CAMERA_SPECS,
    CONTACT_SENSOR_NAMES,
    FINGERTIP_SENSOR_NAMES,
    FT_SENSOR_NAMES,
    JOINT_ORDER,
    JOINT_SPECS,
    NUM_JOINTS,
)


def _header(title: str) -> None:
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")


def diagnose() -> bool:
    ok = True

    _header("1. MODEL CREATION")
    model, data, ids = create_model_and_data()
    print(f"  nq={model.nq}  nv={model.nv}  nu={model.nu}")
    print(f"  nbody={model.nbody}  njnt={model.njnt}  nsensor={model.nsensor}  ncam={model.ncam}")
    print(f"  Joints: {NUM_JOINTS}  (expected 35)")
    if model.nu != NUM_JOINTS:
        print(f"  FAIL: nu={model.nu} != NUM_JOINTS={NUM_JOINTS}")
        ok = False
    else:
        print("  OK")

    # ---------------------------------------------------------------
    _header("2. JOINT RANGE & MOVEMENT TEST")
    for i, spec in enumerate(JOINT_SPECS):
        reset_to_home(model, data, ids)
        qpos_id = ids.qpos_ids[i]
        dof_id = ids.dof_ids[i]
        act_id = ids.actuator_ids[i]

        # Drive to lower limit
        low, high = spec.range_rad
        mid = spec.nominal_qpos
        target_low = low + 0.01
        target_high = high - 0.01

        # Apply torque to push toward low limit
        for _ in range(200):
            q = data.qpos[qpos_id]
            qd = data.qvel[dof_id]
            tau = spec.kp * (target_low - q) - spec.kd * qd
            tau = np.clip(tau, -spec.peak_torque_nm, spec.peak_torque_nm)
            data.ctrl[act_id] = tau
            mujoco.mj_step(model, data)

        q_low = data.qpos[qpos_id]

        # Reset and drive to upper limit
        reset_to_home(model, data, ids)
        for _ in range(200):
            q = data.qpos[qpos_id]
            qd = data.qvel[dof_id]
            tau = spec.kp * (target_high - q) - spec.kd * qd
            tau = np.clip(tau, -spec.peak_torque_nm, spec.peak_torque_nm)
            data.ctrl[act_id] = tau
            mujoco.mj_step(model, data)

        q_high = data.qpos[qpos_id]

        moved = abs(q_high - q_low) > 0.01
        status = "OK" if moved else "FAIL"
        if not moved:
            ok = False
        print(f"  {spec.name:30s}  range=[{low:+.2f}, {high:+.2f}]  reached=[{q_low:+.3f}, {q_high:+.3f}]  {status}")

    # ---------------------------------------------------------------
    _header("3. IMU SENSORS")
    reset_to_home(model, data, ids)
    controller = StandingController(model, ids)
    for _ in range(100):
        controller.apply(data)
        mujoco.mj_step(model, data)

    for name in ["imu_accel", "imu_gyro", "imu_magnetometer", "pelvis_accel", "pelvis_gyro"]:
        val = data.sensor(name).data.copy()
        nonzero = np.any(np.abs(val) > 1e-6)
        status = "OK" if nonzero else "WARN (zero)"
        print(f"  {name:25s}  val={val}  {status}")

    # ---------------------------------------------------------------
    _header("4. JOINT POSITION / VELOCITY / TORQUE SENSORS")
    # After standing for 100 steps, check we get readings
    n_qpos_ok = 0
    n_qvel_ok = 0
    n_torque_ok = 0
    for jname in JOINT_ORDER:
        qpos = data.sensor(f"{jname}_qpos").data[0]
        qvel = data.sensor(f"{jname}_qvel").data[0]
        torque = data.sensor(f"{jname}_actuator_torque").data[0]
        if not np.isnan(qpos):
            n_qpos_ok += 1
        if not np.isnan(qvel):
            n_qvel_ok += 1
        if not np.isnan(torque):
            n_torque_ok += 1

    print(f"  Joint position sensors: {n_qpos_ok}/{NUM_JOINTS} valid")
    print(f"  Joint velocity sensors: {n_qvel_ok}/{NUM_JOINTS} valid")
    print(f"  Joint torque sensors:   {n_torque_ok}/{NUM_JOINTS} valid")
    if n_qpos_ok != NUM_JOINTS or n_qvel_ok != NUM_JOINTS:
        ok = False

    # ---------------------------------------------------------------
    _header("5. FOOT CONTACT SENSORS")
    reset_to_home(model, data, ids)
    controller = StandingController(model, ids)
    for _ in range(200):
        controller.apply(data)
        mujoco.mj_step(model, data)

    for name in CONTACT_SENSOR_NAMES:
        val = data.sensor(name).data[0]
        has_contact = val > 0.1
        status = "OK" if has_contact else "WARN (no contact)"
        print(f"  {name:35s}  val={val:8.2f}  {status}")

    # ---------------------------------------------------------------
    _header("6. FORCE/TORQUE SENSORS (wrist & ankle)")
    for ft_name in FT_SENSOR_NAMES:
        force = data.sensor(f"{ft_name}_force").data.copy()
        torque = data.sensor(f"{ft_name}_torque").data.copy()
        f_mag = np.linalg.norm(force)
        t_mag = np.linalg.norm(torque)
        print(f"  {ft_name:25s}  force={force}  |f|={f_mag:.3f}")
        print(f"  {'':25s}  torque={torque}  |t|={t_mag:.3f}")

    # ---------------------------------------------------------------
    _header("7. FINGERTIP TOUCH SENSORS")
    # Fingers are in air while standing — should read ~0
    for name in FINGERTIP_SENSOR_NAMES:
        val = data.sensor(name).data[0]
        print(f"  {name:35s}  val={val:.4f}  (expected ~0 while standing)")

    # Test gripping: close fingers and press against each other
    reset_to_home(model, data, ids)
    for _ in range(200):
        controller.apply(data)
        # Close left fingers (drive toward 0.0 = closed)
        for fname in ["left_finger_a", "right_finger_a", "left_finger_b", "right_finger_b"]:
            act_id = ids.actuator_ids[JOINT_ORDER.index(fname)]
            spec = JOINT_SPECS[JOINT_ORDER.index(fname)]
            q = data.joint(fname).qpos[0]
            qd = data.joint(fname).qvel[0]
            data.ctrl[act_id] = spec.kp * (0.0 - q) - spec.kd * qd
        mujoco.mj_step(model, data)

    print("  After closing fingers:")
    for name in FINGERTIP_SENSOR_NAMES:
        val = data.sensor(name).data[0]
        print(f"    {name:35s}  val={val:.4f}")

    # ---------------------------------------------------------------
    _header("8. CAMERA RENDERING")
    reset_to_home(model, data, ids)
    for _ in range(50):
        controller.apply(data)
        mujoco.mj_step(model, data)

    renderer = mujoco.Renderer(model, width=320, height=240)
    for cam_spec in CAMERA_SPECS:
        cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam_spec.name)
        # RGB render
        renderer.update_scene(data, camera=cam_id)
        rgb = renderer.render()
        print(f"  {cam_spec.name:15s}  RGB shape={rgb.shape}  dtype={rgb.dtype}  "
              f"min={rgb.min()} max={rgb.max()}")

        # Depth render
        renderer.enable_depth_rendering()
        renderer.update_scene(data, camera=cam_id)
        depth = renderer.render()
        renderer.disable_depth_rendering()
        print(f"  {'':15s}  Depth shape={depth.shape}  dtype={depth.dtype}  "
              f"min={depth.min():.3f} max={depth.max():.3f}")

        if rgb.shape != (240, 320, 3):
            print(f"  FAIL: unexpected RGB shape")
            ok = False
    renderer.close()

    # ---------------------------------------------------------------
    _header("9. BODY POSITIONS & MASSES")
    reset_to_home(model, data, ids)
    mujoco.mj_forward(model, data)
    body_names = ["pelvis", "torso", "head",
                  "left_foot", "right_foot",
                  "left_hand", "right_hand",
                  "left_finger_a", "right_finger_a"]
    total_mass = 0.0
    for bname in body_names:
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bname)
        mass = model.body_mass[bid]
        pos = data.xpos[bid]
        total_mass += mass
        print(f"  {bname:20s}  mass={mass:.3f}kg  pos=({pos[0]:+.3f}, {pos[1]:+.3f}, {pos[2]:+.3f})")

    # Total mass from subtree
    full_mass = sum(model.body_mass[i] for i in range(model.nbody))
    print(f"  Total robot mass: {full_mass:.3f} kg")

    # ---------------------------------------------------------------
    _header("10. STANDING STABILITY (5000 steps)")
    reset_to_home(model, data, ids)
    controller = StandingController(model, ids)
    max_roll = 0.0
    max_pitch = 0.0
    for _ in range(5000):
        controller.apply(data)
        mujoco.mj_step(model, data)
        xmat = data.xmat[ids.torso_body_id].reshape(3, 3)
        import math
        pitch = math.asin(float(np.clip(-xmat[2, 0], -1.0, 1.0)))
        roll = math.atan2(float(xmat[2, 1]), float(xmat[2, 2]))
        max_roll = max(max_roll, abs(roll))
        max_pitch = max(max_pitch, abs(pitch))

    height = float(data.xpos[ids.torso_body_id][2])
    stable = max_roll < 0.85 and max_pitch < 0.75 and height > 0.56
    status = "OK" if stable else "FAIL"
    print(f"  max_roll={max_roll:.4f}  max_pitch={max_pitch:.4f}  height={height:.4f}  {status}")
    if not stable:
        ok = False

    # ---------------------------------------------------------------
    _header("11. GYMNASIUM ENVIRONMENT")
    from pufer_humanoid.env import HumanoidStandEnv
    env = HumanoidStandEnv()
    obs, info = env.reset()
    print(f"  Observation shape: {obs.shape}  (expected {env.observation_space.shape})")
    print(f"  Action shape: {env.action_space.shape}")
    if obs.shape != env.observation_space.shape:
        print("  FAIL: observation shape mismatch")
        ok = False
    else:
        print("  OK")

    # Take a few steps with zero action
    for _ in range(10):
        obs, reward, terminated, truncated, info = env.step(np.zeros(env.action_space.shape))
    print(f"  After 10 steps: reward={reward:.4f}  terminated={terminated}")

    # ---------------------------------------------------------------
    _header("SUMMARY")
    if ok:
        print("  ALL CHECKS PASSED")
    else:
        print("  SOME CHECKS FAILED — review above")
    return ok


if __name__ == "__main__":
    success = diagnose()
    sys.exit(0 if success else 1)
